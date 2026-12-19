// include/strata/prefill/gemm.hpp - plan v0.3 P5: the batched projections of prompt processing.
//
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W row-major (the GGUF / pack layout)
// and FP32 outputs.  Weights are BF16 on the device - either already (the pack's BF16 tensors) or dequantized from
// their native GGUF blocks into a reusable scratch (`dequant_bf16`) right before the product - and activations are
// rounded to BF16, which is also what llama.cpp's batched CUDA path does.  Tensor-core GEMM through cuBLAS.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::prefill {

/// Pure route planning: every choice below depends only on the inputs in GemmRouteInput (capability ints,
/// shape dims, env/config flags), never on CUDA/HIP calls or mutable runtime state.  plan_gemm_route lists
/// the applicable routes in their original attempt order; opaque adapters may still decline at run time.
enum class GemmOp : uint8_t { Bf16, F16, Native };

enum class GemmRoute : uint8_t {
    None = 0,
    // Gemm::f16_impl
    HipPfGemm,
    HipWmma,
    HipF16Inplace,
    HipHipBlasLt,
    Sm60MoeSplitK,
    Sm60Dense,
    DenseF32,
    Rdna2Sgemm,
    CublasF16,
    // Gemm::bf16
    HipWmmaBf16,
    HipF16IoBf16,
    HipHipBlasLtBf16,
    Bf16F16Copies,
    Bf16F32Copies,
    Bf16UnpadX,
    Mxfp8Bf16,
    CublasBf16,
    // Gemm::native
    NativeHipPadded,
    NativeHipPaddedStride,
    NativeUnpadX,
    NativeMmq,
    NativeSm61Mmq,
    NativeNvFp4,
    NativeMxfp8,
    NativeSliced,
    NativeSideDequant,
    NativeDequant,
};

struct GemmRouteInput {
    GemmOp op = GemmOp::F16;
    int64_t T = 0, N = 0, K = 0, ldy = 0, ldx = 0;
    float beta = 0.0f;
    bool hip = false;
    int cc = 0;                 // 10 * major + minor, 0 unknown
    bool pascal_path = false;   // CUDA build with STRATA_EXPERIMENTAL_SM60
    bool from_native = false;
    bool x_f16 = false;
    bool y_aligned16 = false;
    int bf16_tc_env = -1;       // STRATA_BF16_TC (-1 unset)
    int sm60_env = 0;           // STRATA_HGEMM_SM60
    bool dense_f32_env = false; // STRATA_DENSE_F32 nonzero
    int dense_f32_forced = -1;  // gemm_set_dense_f32 mode
    bool hip_wmma = false;      // STRATA_WMMA_GEMM
    bool hip_wmma_bf16 = true;  // STRATA_WMMA_BF16
    bool hip_pf = false;        // STRATA_PF_GEMM == 1
    int64_t hip_pf_min_t = 0;   // STRATA_PF_SWITCH_MIN_T
    bool hip_f16_io = false;    // Gemm::set_f16_io (and platform f16 io)
    bool hip_hipblaslt = false; // HIP + STRATA_HIPBLASLT_AVAILABLE
    int rdna2_mode = 0;         // STRATA_RDNA2_SGEMM: 0 off, 1 gfx103x, 2 all
    bool rdna2_gfx103x = false; // current device is gfx103x
    bool pad_env = false;       // STRATA_PF_PAD == 1
    bool hip_padded_available = false;
    bool mmq_ready = false;     // enabled && !failed && built && fits(type, N)
    bool sm61_mmq_ready = false; // CUDA sm_61 DP4A dense MMQ (STRATA_DENSE_MMQ=1)
    bool mxfp8_enabled = false;
    int ggml_type = -1;
    int64_t scratch_elems = 0;
    bool side_scratch = false;
};

struct GemmRoutePlan {
    uint32_t mask = 0;
    GemmRoute first = GemmRoute::None;
    int sm60_split_k = 0;
    bool has(GemmRoute r) const { return (mask & (uint32_t(1) << unsigned(r))) != 0; }
};

namespace gemm_plan_detail {
inline void add(GemmRoutePlan& p, GemmRoute r) {
    if (p.first == GemmRoute::None) p.first = r;
    p.mask |= uint32_t(1) << unsigned(r);
}
}  // namespace gemm_plan_detail

inline int gemm_bf16_path_for(int cc, int forced) {
    if (forced == 2 && cc > 0) return 1;   // test mode: FP16 path on any card
    if (cc <= 0 || cc >= 80) return 0;
    if (cc < 70) return 2;
    if (forced >= 0) return forced != 0 ? 1 : 0;
    return cc < 75 ? 1 : 0;
}

inline int gemm_sm60_effective_mode(int env, int cc) {
    return env <= 0 || cc != 60 ? 0 : env;
}

inline bool gemm_dense_f32_selected(int forced, bool env, int cc) {
    if (forced >= 0) return forced != 0;
    if (!env) return false;
    return cc >= 60 && cc < 70;
}

inline bool gemm_rdna2_selected(int mode, bool gfx103x, int64_t N) {
    if (mode == 0 || N < 64) return false;
    return mode == 2 || gfx103x;
}

inline bool gemm_sm60_dense_takes(int mode, int64_t T, int64_t N, int64_t K) {
    struct Rule { int min_mode; int64_t N, K, min_t; };
    static constexpr Rule kRules[] = {
        {1, 10240, 2560, 128}, {1, 12288, 2560, 128}, {1, 6144, 2560, 128},
        {1, 2560, 6144, 256},  {1, 2560, 4096, 256},
        {1, 8192, 2048, 128},  {1, 4096, 2048, 128},
        {1, 2048, 4096, 256},
        {3, 320, 10240, 256},  {3, 10240, 320, 256},
        {3, 256, 8192, 256},   {3, 8192, 256, 256},
    };
    for (const Rule& s : kRules)
        if (mode >= s.min_mode && N == s.N && K == s.K) return T >= s.min_t;
    return false;
}

inline int gemm_sm60_moe_splitk(int mode, int64_t T, int64_t N, int64_t K) {
    struct Rule { int64_t N, K; int64_t t_hi[2]; int s[3]; };
    static constexpr Rule kRules[] = {
        {1280, 2560, {256, 768}, {8, 4, 2}},
        {1024, 2048, {256, 768}, {8, 4, 2}},
        {2560, 640,  {224, 448}, {4, 2, 1}},
        {2048, 512,  {224, 448}, {4, 2, 1}},
    };
    if (mode < 2) return 0;
    for (const Rule& r : kRules) {
        if (N == r.N && K == r.K) {
            if (T < 48) return 0;
            if (T < r.t_hi[0]) return r.s[0];
            if (T < r.t_hi[1]) return r.s[1];
            return r.s[2];
        }
    }
    return 0;
}

inline int64_t gemm_dense_f32_min_t(int64_t N, int64_t K) {
    struct Rule { int64_t N, K, min_t; };
    static constexpr Rule kRules[] = {
        {10240, 2560, 256}, {12288, 2560, 256}, {6144, 2560, 512},
        {2560, 6144, 4096}, {2560, 4096, 4096},
    };
    for (const Rule& r : kRules)
        if (N == r.N && K == r.K) return r.min_t;
    return 0;
}

inline bool gemm_mmq_shape_ok(int64_t K, int64_t T, int64_t scratch_elems) {
    if (K <= 0 || K > 8192 || K % 256 != 0) return false;
    int64_t R = scratch_elems / (2 * K);
    if (R > 1024) R = 1024;
    if (R > T) R = T;
    return R >= 1;
}

inline GemmRoutePlan plan_gemm_route(const GemmRouteInput& in) {
    using gemm_plan_detail::add;
    GemmRoutePlan p;
    const bool aligned = in.ldx == 0 || in.ldx == in.K;
    if (in.op == GemmOp::F16) {
        if (in.hip) {
            if (in.hip_pf && in.T >= in.hip_pf_min_t) add(p, GemmRoute::HipPfGemm);
            if (in.hip_wmma && in.T >= 16 && (in.beta == 0.0f || in.beta == 1.0f))
                add(p, GemmRoute::HipWmma);
            if (in.hip_f16_io && in.beta == 0.0f) add(p, GemmRoute::HipF16Inplace);
            if (in.hip_hipblaslt) add(p, GemmRoute::HipHipBlasLt);
        } else {
            const int hm = in.beta == 0.0f ? gemm_sm60_effective_mode(in.sm60_env, in.cc) : 0;
            if (hm > 0 && in.N <= 16384 && (in.N & 7) == 0 && (in.ldy & 3) == 0 && in.y_aligned16) {
                if (!in.from_native) {
                    const int s = gemm_sm60_moe_splitk(hm, in.T, in.N, in.K);
                    if (s > 0) { add(p, GemmRoute::Sm60MoeSplitK); p.sm60_split_k = s; }
                } else if (gemm_sm60_dense_takes(hm, in.T, in.N, in.K)) {
                    add(p, GemmRoute::Sm60Dense);
                }
            }
            const int64_t min_t = in.beta == 0.0f ? gemm_dense_f32_min_t(in.N, in.K) : 0;
            if (min_t > 0 && in.T >= min_t &&
                gemm_dense_f32_selected(in.dense_f32_forced, in.dense_f32_env, in.cc))
                add(p, GemmRoute::DenseF32);
        }
        if (in.hip && in.K > 0 && gemm_rdna2_selected(in.rdna2_mode, in.rdna2_gfx103x, in.N))
            add(p, GemmRoute::Rdna2Sgemm);
        add(p, GemmRoute::CublasF16);
    } else if (in.op == GemmOp::Bf16) {
        if (in.hip) {
            if (in.hip_wmma && in.hip_wmma_bf16 && in.ldx == 0 && in.T >= 16 &&
                (in.beta == 0.0f || in.beta == 1.0f))
                add(p, GemmRoute::HipWmmaBf16);
            if (in.hip_f16_io) add(p, GemmRoute::HipF16IoBf16);
            if (in.hip_hipblaslt) add(p, GemmRoute::HipHipBlasLtBf16);
            if (in.ldx == 0 && in.K > 0 &&
                gemm_rdna2_selected(in.rdna2_mode, in.rdna2_gfx103x, in.N))
                add(p, GemmRoute::Rdna2Sgemm);
        } else {
            const int path = in.K > 0 ? gemm_bf16_path_for(in.cc, in.bf16_tc_env) : 0;
            if (path == 1 && in.N > 1 && in.beta == 0.0f) add(p, GemmRoute::Bf16F16Copies);
            if (path == 2 && in.pascal_path) add(p, GemmRoute::Bf16F32Copies);
            if (in.x_f16) add(p, GemmRoute::Bf16UnpadX);
            if (in.mxfp8_enabled && aligned && in.T >= 128 && in.N >= 128 && in.K >= 128 &&
                (in.N & 15) == 0 && (in.K & 31) == 0)
                add(p, GemmRoute::Mxfp8Bf16);
        }
        add(p, GemmRoute::CublasBf16);
    } else {
        if (in.hip && in.pad_env && in.hip_pf && in.T >= in.hip_pf_min_t && in.T >= 64 && in.N >= 512 &&
            in.K % 32 == 0 && in.N * (in.K + 64) <= in.scratch_elems && in.hip_padded_available)
            add(p, GemmRoute::NativeHipPadded);
        if (in.ldx > 0 && in.ldx != in.K) {
            if (in.hip && in.hip_padded_available && in.K > 0 && in.scratch_elems / in.K > 0)
                add(p, GemmRoute::NativeHipPaddedStride);
            add(p, GemmRoute::NativeUnpadX);
            return p;
        }
        if (in.hip && in.beta == 0.0f && aligned && in.mmq_ready &&
            gemm_mmq_shape_ok(in.K, in.T, in.scratch_elems))
            add(p, GemmRoute::NativeMmq);
        if (!in.hip && in.cc == 61 && aligned && in.sm61_mmq_ready &&
            (in.beta == 0.0f || in.beta == 1.0f) && in.T >= 32 && in.N >= 64 &&
            in.K >= 256 && (in.K & 255) == 0)
            add(p, GemmRoute::NativeSm61Mmq);
        if (!in.hip && in.ggml_type == 40 && aligned) add(p, GemmRoute::NativeNvFp4);
        if (!in.hip && in.mxfp8_enabled && aligned && in.T >= 128 && in.N >= 128 && in.K >= 128 &&
            (in.N & 15) == 0 && (in.K & 31) == 0 && in.N * in.K <= in.scratch_elems)
            add(p, GemmRoute::NativeMxfp8);
        if (in.N * in.K > in.scratch_elems) {
            add(p, GemmRoute::NativeSliced);
        } else if (in.side_scratch) {
            add(p, GemmRoute::NativeSideDequant);
        } else {
            add(p, GemmRoute::NativeDequant);
        }
    }
    return p;
}

/// STRATA_F16_RANGE: count what the gfx103x FP16 route converts on this device - the BF16 weights to FP16 (slot 0)
/// and the FP16 GEMM outputs widened to FP32 (slot 1): the largest |value| and how many were beyond 65504 or not
/// finite.  gemm_f16_range_read returns them (and resets when asked); false where the route does not exist (CUDA).
void gemm_set_f16_range(bool on);
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset);


/// SPEC 6.2: what one Gemm's dequant scratch holds as quantized activations (Xq/Xd/Xs) from the last sm_61 MMQ run.
struct XqCacheState {
    uint64_t epoch = 0;   // 0 = nothing reusable
    const void* X = nullptr;
    int64_t T = 0, K = 0;
    void* stream = nullptr;
    bool x_bf16 = false, has_min = false;
    const void* scratch = nullptr;
    int64_t scratch_elems = 0;
};

class Gemm {
public:
    Gemm() = default;
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    /// `scratch_elems`: BF16 elements of the dequantization scratch (the largest weight dequantized at once).
    bool init(void* stream, int64_t scratch_elems, std::string& err);
    /// The same with caller-owned device buffers (the prompt path borrowing expert-cache slots).
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                       std::string& err);

    /// Y[T, N] (fp32, row stride ldy) = X[T, K] (bf16, row-major) . W[N, K]^T (bf16, row-major).  `beta` = 1 adds.
    /// Below sm_80 (no BF16 tensor cores): Volta converts both to FP16 and runs the FP16 tensor-core GEMM (Turing with
    /// STRATA_BF16_TC=1), Pascal widens both to fp32 (cublasSgemm); see gemm.cu.
    /// `x_f16`: X holds, instead of BF16, the FP16 values the Turing tensor-core path would convert it to
    /// (prefill's xn16 with its f16img writers): that path skips the conversion; any other converts back.
    void bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
              float beta = 0.0f, int64_t ldx = 0, bool x_f16 = false);
    /// true when bf16() runs its products through FP16 tensor cores here (Turing, STRATA_BF16_TC): where X may be FP16
    bool bf16_converts_x() const;

    /// S (STRATA_HCD_EXACT): the HC down projection (N 320, K 10240) by the WMMA kernel that reproduces hipBLASLt's
    /// solution 1176 / 1177 bit for bit; false (nothing launched) unless hipBLASLt would take one of those for this
    /// shape (so the caller falls back to bf16(), with the same ldx).
    bool bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K);

    /// Y = X . W^T with both in FP16 (bits).
    void f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
             float beta = 0.0f);

    /// W given as native GGUF blocks of `ggml_type`, dequantized to FP16 in the scratch, X in FP16.  `ldx` (> K) is
    /// X's padded row stride, taken only by STRATA_PF_PAD's path (0 = K).
    /// On an MMQ build a beta = 0 product whose type is covered, whose K is a multiple of 256 values and whose matrix fits
    /// the card's shared memory runs through llama.cpp's int8 MMQ instead (opt-in: STRATA_DENSE_MMQ=1).
    void native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy = 0, float beta = 0.0f, int64_t ldx = 0);

    /// Direct sm_61 Q8_0 DP4A GEMM for Hyper-Connection Down/Up (STRATA_HC_PREFILL_Q8_MMQ=1): reads BF16 (or FP16
    /// when x_f16=true) activations X[T, K] and Q8_0 weight blocks W_q8[N, K] without BF16/FP32 expansion.
    bool hc_q8_mmq(const uint16_t* X, const void* W_q8, float* Y, int64_t T, int64_t N, int64_t K,
                   int64_t ldy = 0, bool x_f16 = false);

    /// HIP gfx103x (prompt_f16()): bf16() takes X as the FP16 image the prompt path's kernels write (set_act_f16),
    /// and bf16() / f16() / native() run the GEMM with FP16 out (rocBLAS's tuned kernels there), widened in place in
    /// Y's own rows.  Off (default): every call is what it was.  Set by Prefill::init, together with set_act_f16.
    void set_f16_io(bool on) { f16_io_ = on; }

    /// Caller-owned buffers only: the scratch and workspace moved (the prompt path laid its buffers out again).
    void rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes);

    /// STRATA_DEQUANT_SIDE=1 (gemm_dequant_side): a second dequant scratch of scratch_elems() elements, caller-owned
    /// like the first.  native() then dequantizes on a side stream into the two in turn, so a weight's dequant runs
    /// while the kernels queued ahead of its GEMM do; events order every write and read of each scratch, so the
    /// products are the serial form's, bit for bit.  nullptr: the serial form.  Called after init_external and
    /// after every rebind (the "scratch free" events are re-armed on the compute stream).  CUDA only.
    bool set_dequant_side(uint16_t* scratch2, std::string& err);

    /// SPEC 6.2: the activation buffer(s) the MMQ projections read were (or may have been) written: the next MMQ
    /// run must quantize X again.  Call after every write of any buffer passed to native() / hc_q8_mmq().
    void xq_invalidate() { ++xq_epoch_; }

    uint16_t* scratch() const { return scratch_; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }

private:
    void* handle_ = nullptr;
    void* handle_nows_ = nullptr;
    void* stream_ = nullptr;
    void* ensure_handle_nows();
    void f16_impl(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                  float beta, bool from_native);
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    uint64_t xq_epoch_ = 1;
    XqCacheState xq_cache_;   // per instance; dropped whenever anything else may write scratch_
    void* workspace_ = nullptr;
    bool external_ = false;
    // STRATA_DEQUANT_SIDE (set_dequant_side): the second scratch, the side stream and, per scratch, "the dequant
    // landed" (recorded on the side stream) and "the GEMM read it" (recorded on the compute stream); side_cur_ is
    // the scratch the next native() dequantizes into (0: scratch_, 1: side_scratch_)
    uint16_t* side_scratch_ = nullptr;
    void* side_stream_ = nullptr;
    void* side_ready_[2] = {};
    void* side_free_[2] = {};
    int side_cur_ = 0;
    // STRATA_PF_W16_CACHE_MIB=N (CUDA, opt-in): native() keeps the FP16 dequantization of up to N MiB of weights, so a
    // repeat product skips the dequant kernel; the FP16 values and the product are the uncached form's, bit for bit.
    // A weight is keyed by its device pointer and shape (the engine's dense weights never move).
    struct W16Entry { const void* p; int type; int64_t n, k; uint16_t* d; };
    std::vector<W16Entry> w16_;
    int64_t w16_budget_ = -1;   // bytes; -1: env not read yet, 0: off
    int64_t w16_used_ = 0;
    int64_t w16_reserve_ = 2ll << 30;   // VRAM kept free after a cached weight
    bool w16_logged_ = false;
    static constexpr int64_t kW16AutoReserve = 3ll << 30;
public:
    /// The engine's own default for the FP16 weight cache when STRATA_PF_W16_CACHE_MIB is not set: true -> sized by the card (weights are cached while
    /// kW16AutoReserve stays free).  generate.cpp sets it on Linux CUDA when the engine runs batch slots (round0212 item 7).  =0 in the environment wins.
    static void set_w16_auto_default(bool on) { w16_auto_default_().store(on); }
private:
    static std::atomic<bool>& w16_auto_default_() { static std::atomic<bool> v{false}; return v; }
    void* hipblaslt_state_ = nullptr;
    void* rocblas_state_ = nullptr;   // HIP: the rocBLAS solution table of f16_inplace (STRATA_ROCBLAS_TUNING)
    void* mxfp8_state_ = nullptr;     // CUDA 12.8+ sm_120+: cuBLASLt MXFP8 (VEC32_UE8M0) dense prefill state
    size_t ws_bytes_ = 0;
    bool f16_io_ = false;
    /// cuBLAS 12 answers the default FP16 algorithm of a few (N, K) shapes with CUBLAS_STATUS_INTERNAL_ERROR once
    /// another CUDA device in the process has initialized its context (issue #1650, Turing + Pascal).  A fixed
    /// algorithm (ALGO2) survives that state, but is markedly slower for the wide shapes, so only the shapes that
    /// fail move, and they are remembered here ((K << 32) | N, up to kF16AlgoSlots).  CUDA only.
    static constexpr int kF16AlgoSlots = 32;
    int64_t f16_algo_shape_[kF16AlgoSlots] = {};
    int f16_algo_n_ = 0;
    // RDNA2 (gfx103x, HIP): the product as an SGEMM on FP32 copies (tc_w_, tc_x_); false: the native call runs (gemm.cu)
    bool rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                     float beta, bool bf16);
    // below sm_80: FP16 (Pascal: fp32) copies of a BF16 product's weight and activation slice (Gemm::bf16);
    // RDNA2: FP32 copies of the weight and an activation slice (Gemm::rdna2_sgemm)
    uint16_t* tc_w_ = nullptr;
    int64_t tc_w_elems_ = 0;
    uint16_t* tc_x_ = nullptr;
    int64_t tc_x_elems_ = 0;
    bool native_mmq(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                    int64_t ldy);
    /// A padded X (ldx > K) that no kernel above took: its T rows copied to a contiguous FP16 buffer of stride K, grown
    /// as needed; nullptr when the allocation or the copy failed (then the caller reports it).  The padded product is
    /// the gfx11 matrix cores' (STRATA_PF_PAD), so this is the path of another card whose activations arrived padded.
    const uint16_t* unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx);
    uint16_t* unpadded_x_ = nullptr;
    int64_t unpadded_x_elems_ = 0;
    void* mmq_ctx_ = nullptr;
    void* mmq_buf_ = nullptr;
    bool mmq_failed_ = false;
    /// Y = X . W^T with FP16 out, written into Y's own rows and widened there (no buffer): prompt_f16() only.
    void f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy);
};

/// Pascal, opt-in: Gemm::f16's large dense shapes as cublasSgemm on FP32 copies (gemm.cu; bitwise the FP16 call's
/// result at the sizes it takes with the cuBLAS it was measured on).  0 off, 1 on (any card), -1 the default
/// (STRATA_DENSE_F32=1 on compute capability 6.x, else off).  For gemm_f32_parity; a no-op outside the experimental
/// CUDA 12 build.
void gemm_set_dense_f32(int mode);

/// HIP on gfx103x (RDNA2), for the current device: rocBLAS's tuned GEMMs there are FP16 in -> FP16 out only (FP16 or
/// BF16 in -> FP32 out runs ~6x slower), so the prompt path's 16-bit GEMMs run in FP16 (Gemm::set_f16_io,
/// set_act_f16).  Cached per device (a layer split can mix cards).  STRATA_HIP_PROMPT_F16=0/1 overrides.
bool prompt_f16();

/// STRATA_DEQUANT_SIDE=1: the prompt path's dense-weight dequant on a side stream with a second GEMM scratch
/// (Gemm::set_dequant_side; the prompt path takes the scratch from its borrowed region when this is on).  Off by
/// default; always off on HIP (its padded / MMQ paths use the scratch on the compute stream without the events).
bool gemm_dequant_side();



}  // namespace strata::prefill
