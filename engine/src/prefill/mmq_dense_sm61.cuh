// src/prefill/mmq_dense_sm61.cuh - Pascal GP102 (sm_61) native INT8 DP4A dense prefill GEMM.
//
// Targets dense quantized prefill projections (GDN qkv/gate/out, QSA q/k/v/o, shared expert) on sm_61
// (GTX 1080 Ti: 45 TOPS INT8 IDP.4A.S8.S8 vs 11.3 TFLOPS FP32). Opt-in via STRATA_DENSE_MMQ=1.
//
// Design (BM=64, BN=128, BK=32, 256 threads, double-buffered ~15.5 KB smem, 2 CTAs/SM under 96 KB/SM):
// - Step 1: Quantize FP16 X[T_slice, K] into Gemm::scratch_ as int8_t Xq + float Xd (+ float Xs for Q4_K).
// - Step 2: Cooperative decode-on-load of quantized weights (IQ4_XS=23, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_NL=20, Q8_0=8) into
//   padded, double-buffered int8x4 shared memory (0 bank conflicts). For IQ4_XS/IQ4_NL, iq4nl_raw + 2x prmt
//   (0x6420/0x7531) de-interleaves nibbles to contiguous int8x4 during load so the inner loop is pure
//   LDS.128 + __dp4a, flushing int32 -> float once per BK=32 sub-block.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::mmq_sm61 {

namespace detail {

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

// Pure-register 16-entry kvalues_iq4nl LUT lookup -> interleaved int8x4 (t0, t1), then de-interleave
// to contiguous low-half [w0..w3] and high-half [w16..w19] matching block_q8_1 / contiguous Xq.
__device__ __forceinline__ void iq4nl_decode_pair(uint32_t q4, int& lo4, int& hi4) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t qx = q4 ^ 0x88888888u;
    const uint32_t a0 = prmt(prmt(t0, t1, q4), prmt(t2, t3, qx), sel);
    const uint32_t a1 = prmt(prmt(t0, t1, q4 >> 16), prmt(t2, t3, qx >> 16), sel >> 16);
    lo4 = (int) prmt(a0, a1, 0x6420u);
    hi4 = (int) prmt(a0, a1, 0x7531u);
}

__device__ __forceinline__ uint32_t load_u32_a2(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// Issue phase for NW consecutive u32 words at a 2-byte-aligned p inside the weight buffer [wb, we).
// Writes raw words w[0..NW] and returns the mode: 0 = p 4B-aligned (w[0..NW-1] final),
// 1 = unaligned, aligned 32-bit loads from p-2 (resolve with __funnelshift_r, reads [p-2, p+4*NW+2)),
// 2 = near a buffer edge: 16-bit fallback (w[0..NW-1] final). Never reads outside [wb, we).
template <int NW>
__device__ __forceinline__ int a2_issue(const uint8_t* p, const uint8_t* wb, const uint8_t* we, uint32_t* w) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) {
#pragma unroll
        for (int i = 0; i < NW; ++i) w[i] = __ldg(reinterpret_cast<const uint32_t*>(p + 4 * i));
        w[NW] = 0;
        return 0;
    }
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 2u && p - 2 >= wb && p + 4 * NW + 2 <= we) {
        const uint8_t* b = p - 2;
#pragma unroll
        for (int i = 0; i <= NW; ++i) w[i] = __ldg(reinterpret_cast<const uint32_t*>(b + 4 * i));
        return 1;
    }
#pragma unroll
    for (int i = 0; i < NW; ++i) w[i] = load_u32_a2(p + 4 * i);
    w[NW] = 0;
    return 2;
}

__device__ __forceinline__ uint32_t a2_resolve(int mode, const uint32_t* w, int i) {
    return mode == 1 ? __funnelshift_r(w[i], w[i + 1], 16) : w[i];
}

template <int MI>
__device__ __forceinline__ void lds_vec(const int* p, int (&a)[MI]) {
    if constexpr (MI == 4) {
        const int4 v = *reinterpret_cast<const int4*>(p);
        a[0] = v.x; a[1] = v.y; a[2] = v.z; a[3] = v.w;
    } else {
        const int2 v = *reinterpret_cast<const int2*>(p);
        a[0] = v.x; a[1] = v.y;
    }
}

template <int MI>
__device__ __forceinline__ void lds_vecf(const float* p, float (&a)[MI]) {
    if constexpr (MI == 4) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        a[0] = v.x; a[1] = v.y; a[2] = v.z; a[3] = v.w;
    } else {
        const float2 v = *reinterpret_cast<const float2*>(p);
        a[0] = v.x; a[1] = v.y;
    }
}

__device__ __forceinline__ uint32_t q4k_byte(const uint32_t (&w)[3], int i) {
    return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu;
}

__device__ __forceinline__ void q4k_scale_min(const uint32_t (&q)[3], int j, int& d, int& m) {
    if (j < 4) {
        d = int(q4k_byte(q, j) & 63u);
        m = int(q4k_byte(q, j + 4) & 63u);
    } else {
        d = int((q4k_byte(q, j + 4) & 0xFu) | ((q4k_byte(q, j - 4) >> 6) << 4));
        m = int((q4k_byte(q, j + 4) >> 4) | ((q4k_byte(q, j) >> 6) << 4));
    }
}

// 4 elements/thread, 8 lanes per 32-element block (32 blocks per 256-thread CTA, grid.x = ceil(nb32/32)).
// All lanes stay resident (no early return) so full-mask shuffles are legal; out-of-range groups use zeros.
// 64-bit X loads only when X is 8-byte aligned and K % 4 == 0 (uniform branch); otherwise scalar 16-bit loads.
template <bool COMPUTE_SUM, bool INPUT_BF16 = false>
__global__ void __launch_bounds__(256) quant_f16_to_q8_kernel(const uint16_t* __restrict__ X,
                                                              int8_t* __restrict__ Xq,
                                                              float* __restrict__ Xd,
                                                              float* __restrict__ Xs,
                                                              int64_t T, int64_t K) {
    const int64_t nb32 = K >> 5;
    const int64_t b32 = (int64_t) blockIdx.x * 32 + (threadIdx.x >> 3);
    const int64_t row = blockIdx.y;
    const int sub = threadIdx.x & 7;
    const bool valid = row < T && b32 < nb32;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        const uint16_t* src = X + row * K + b32 * 32 + sub * 4;
        uint16_t r[4];
        if (((reinterpret_cast<uintptr_t>(X) & 7u) == 0) && ((K & 3) == 0)) {
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(src));
            r[0] = uint16_t(u.x & 0xFFFFu); r[1] = uint16_t(u.x >> 16);
            r[2] = uint16_t(u.y & 0xFFFFu); r[3] = uint16_t(u.y >> 16);
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) r[e] = src[e];
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
            v[e] = INPUT_BF16 ? __uint_as_float(uint32_t(r[e]) << 16) : __half2float(__ushort_as_half(r[e]));
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, off, 8);
        amax = other > amax ? other : amax;
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q[4];
    uint32_t packed = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        int qe = __float2int_rn(v[e] * inv_d);
        qe = qe > 127 ? 127 : (qe < -127 ? -127 : qe);
        q[e] = qe;
        packed |= (uint32_t(qe) & 0xFFu) << (8 * e);
    }
    if (valid) *reinterpret_cast<uint32_t*>(Xq + row * K + b32 * 32 + sub * 4) = packed;

    int qsum = 0;
    if constexpr (COMPUTE_SUM) {
        qsum = q[0] + q[1] + q[2] + q[3];
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off, 8);
    }
    if (valid && sub == 0) {
        Xd[row * nb32 + b32] = d;
        if constexpr (COMPUTE_SUM) Xs[row * nb32 + b32] = d * float(qsum);
    }
}

template <int TY> struct TypeInfo;
template <> struct TypeInfo<23> { static constexpr bool HAS_MIN = false, DUAL_SC = false; static constexpr size_t QK = 256, BYTES = 136; };
template <> struct TypeInfo<12> { static constexpr bool HAS_MIN = true,  DUAL_SC = false; static constexpr size_t QK = 256, BYTES = 144; };
template <> struct TypeInfo<13> { static constexpr bool HAS_MIN = true,  DUAL_SC = false; static constexpr size_t QK = 256, BYTES = 176; };
template <> struct TypeInfo<14> { static constexpr bool HAS_MIN = false, DUAL_SC = true;  static constexpr size_t QK = 256, BYTES = 210; };
template <> struct TypeInfo<20> { static constexpr bool HAS_MIN = false, DUAL_SC = false; static constexpr size_t QK = 32,  BYTES = 18;  };
template <> struct TypeInfo<8>  { static constexpr bool HAS_MIN = false, DUAL_SC = false; static constexpr size_t QK = 32,  BYTES = 34;  };

// Raw prefetch registers per type (global-load staging only; decode happens in commit).
template <int TY> struct PfInfo {
    static constexpr int NR = (TY == 23) ? 4 : (TY == 12) ? 8 : (TY == 13) ? 12 : (TY == 14) ? 11 : (TY == 20) ? 4 : 6;
};

// BM in {64, 32}, BN=128, BK=32 (8 x int8x4), 256 threads (16x16 grid, (BM/16)x8 outputs/thread).
// Double-buffered smem: ~15.5 KB/CTA (BM=64) -> 2 CTAs/SM on GP102 (96 KB smem/SM, 64K regs/SM).
// Split-phase pipeline: issue(t+1) fires only LDGs into compact regs before the dp4a loop on t,
// commit(t+1) does decode + STS after it, directly before __syncthreads().
template <int TY, bool SWPIPE = false, int BM = 64>
__global__ void __launch_bounds__(256, 2) gemm_dp4a_sm61_kernel(const int8_t* __restrict__ Xq,
                                                                const float* __restrict__ Xd,
                                                                const float* __restrict__ Xs,
                                                                const uint8_t* __restrict__ W,
                                                                float* __restrict__ Y,
                                                                int64_t T, int64_t N, int64_t K,
                                                                int64_t ldy, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    static_assert(BM == 64 || BM == 32, "BM must be 64 or 32");
    constexpr int BN = 128;
    constexpr int MI = BM / 16;         // output rows per thread
    constexpr int AS_STRIDE = BM + 4;   // (4 mod 32 banks -> 0 bank conflicts)
    constexpr int BS_STRIDE = BN + 4;
    constexpr bool HAS_MIN = TypeInfo<TY>::HAS_MIN;
    constexpr bool DUAL_SC = TypeInfo<TY>::DUAL_SC;
    constexpr bool HAS_W2  = HAS_MIN || DUAL_SC;
    constexpr int NR = PfInfo<TY>::NR;
    constexpr int NK = DUAL_SC ? 4 : 8;

    __shared__ __align__(16) int As[2][8][AS_STRIDE];
    __shared__ __align__(16) int Bs[2][8][BS_STRIDE];
    __shared__ __align__(16) float Ad_s[2][BM];
    __shared__ __align__(16) float As_s[2][HAS_MIN ? BM : 4];
    __shared__ __align__(16) float Wd_s[2][BN];
    __shared__ __align__(16) float Wm_s[2][HAS_W2 ? BN : 4];

    const int64_t m0 = (int64_t) blockIdx.y * BM;
    const int64_t n0 = (int64_t) blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int nb32 = (int) (K >> 5);
    const size_t row_bytes = ((size_t) K / TypeInfo<TY>::QK) * TypeInfo<TY>::BYTES;
    const uint8_t* const w_end = W + (size_t) N * row_bytes;

    float acc[MI][8];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    uint32_t pf[NR];
    int2 pa = make_int2(0, 0);
    float pad = 0.0f, pas = 0.0f;
    int pm0 = 0, pm1 = 0;

    // ---- Phase 1: global loads only (raw values into registers)
    auto issue = [&](int b32) {
        pa = make_int2(0, 0);
        pad = 0.0f;
        pas = 0.0f;
        pm0 = 0;
        pm1 = 0;
#pragma unroll
        for (int i = 0; i < NR; ++i) pf[i] = 0u;
        if (tid < 4 * BM) {
            const int m = tid >> 2;
            const int k8 = tid & 3;
            if (m0 + m < T) {
                const int8_t* ap = Xq + (m0 + m) * K + (int64_t) b32 * 32 + k8 * 8;
                if constexpr (TY == 23) {
                    // asm volatile: ptxas must keep this LDG at its program position (before the dp4a loop), not sink it below
                    int2 v;
                    asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ap));
                    pa = v;
                } else {
                    pa = *reinterpret_cast<const int2*>(ap);
                }
            }
        }
        if (tid < BM && (m0 + tid) < T) {
            if constexpr (TY == 23) {
                asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(pad) : "l"(Xd + (m0 + tid) * nb32 + b32));
            } else {
                pad = Xd[(m0 + tid) * nb32 + b32];
            }
            if constexpr (HAS_MIN) pas = Xs[(m0 + tid) * nb32 + b32];
        }
        const int n = tid >> 1;
        const int half = tid & 1;
        if (n0 + n < N) {
            const uint8_t* row = W + (size_t) (n0 + n) * row_bytes;
            if constexpr (TY == 23) {
                const int s = b32 & 7;
                const uint8_t* blk = row + (size_t) (b32 >> 3) * 136u;
                if (half == 0) {
                    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(pf[0]), "=r"(pf[1]) : "l"(blk));
                }
                asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
                             : "=r"(pf[2]), "=r"(pf[3]) : "l"(blk + 8 + s * 16 + half * 8));
            } else if constexpr (TY == 12 || TY == 13) {
                const int s = b32 & 7;
                const int q = s >> 1;
                const uint8_t* blk = row + (size_t) (b32 >> 3) * (TY == 12 ? 144u : 176u);
                if (half == 0) {
                    pf[0] = __ldg(reinterpret_cast<const uint32_t*>(blk));
                    pf[1] = __ldg(reinterpret_cast<const uint32_t*>(blk + 4));
                    pf[2] = __ldg(reinterpret_cast<const uint32_t*>(blk + 8));
                    pf[3] = __ldg(reinterpret_cast<const uint32_t*>(blk + 12));
                }
                if constexpr (TY == 12) {
                    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + q * 32 + half * 16));
                    pf[4] = w4.x; pf[5] = w4.y; pf[6] = w4.z; pf[7] = w4.w;
                } else {
                    const uint4 qh4 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + half * 16));
                    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(blk + 48 + q * 32 + half * 16));
                    pf[4] = qh4.x; pf[5] = qh4.y; pf[6] = qh4.z; pf[7] = qh4.w;
                    pf[8] = qs4.x; pf[9] = qs4.y; pf[10] = qs4.z; pf[11] = qs4.w;
                }
            } else if constexpr (TY == 14) {
                const int s = b32 & 7;
                const int h = s >> 2;
                const int p = s & 1;
                const uint8_t* blk = row + (size_t) (b32 >> 3) * 210u;
                if (half == 0) {
                    const uint32_t d16 = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
                    const uint32_t sc0 = (uint8_t) __ldg(reinterpret_cast<const int8_t*>(blk + 192 + 2 * s + 0));
                    const uint32_t sc1 = (uint8_t) __ldg(reinterpret_cast<const int8_t*>(blk + 192 + 2 * s + 1));
                    pf[0] = d16 | (sc0 << 16) | (sc1 << 24);
                }
                pm0 = a2_issue<4>(blk + 64 * h + 32 * p + half * 16, W, w_end, pf + 1);
                pm1 = a2_issue<4>(blk + 128 + 32 * h + half * 16, W, w_end, pf + 6);
            } else if constexpr (TY == 20) {
                const uint8_t* blk = row + (size_t) b32 * 18u;
                if (half == 0) pf[0] = __ldg(reinterpret_cast<const uint16_t*>(blk));
                pm0 = a2_issue<2>(blk + 2 + half * 8, W, w_end, pf + 1);
            } else if constexpr (TY == 8) {
                const uint8_t* blk = row + (size_t) b32 * 34u;
                if (half == 0) pf[0] = __ldg(reinterpret_cast<const uint16_t*>(blk));
                pm0 = a2_issue<4>(blk + 2 + half * 16, W, w_end, pf + 1);
            }
        }
    };

    // ---- Phase 2: decode + shared-memory stores from the prefetched registers
    auto commit = [&](int b32, int buf) {
        if (tid < 4 * BM) {
            const int m = tid >> 2;
            const int k8 = tid & 3;
            As[buf][k8 * 2 + 0][m] = pa.x;
            As[buf][k8 * 2 + 1][m] = pa.y;
        }
        if (tid < BM) {
            Ad_s[buf][tid] = pad;
            if constexpr (HAS_MIN) As_s[buf][tid] = pas;
        }
        const int n = tid >> 1;
        const int half = tid & 1;
        if (n0 + n < N) {
            if constexpr (TY == 23) {
                const int s = b32 & 7;
                if (half == 0) {
                    const float d = __half2float(__ushort_as_half(uint16_t(pf[0] & 0xFFFFu)));
                    const uint32_t sh = pf[0] >> 16;
                    const int ls = int(((pf[1] >> (8 * (s >> 1) + 4 * (s & 1))) & 0xFu) |
                                       (((sh >> (2 * s)) & 3u) << 4)) - 32;
                    Wd_s[buf][n] = d * float(ls);
                }
                int lo0, hi0, lo1, hi1;
                iq4nl_decode_pair(pf[2], lo0, hi0);
                iq4nl_decode_pair(pf[3], lo1, hi1);
                Bs[buf][half * 2 + 0][n] = lo0;
                Bs[buf][half * 2 + 1][n] = lo1;
                Bs[buf][4 + half * 2 + 0][n] = hi0;
                Bs[buf][4 + half * 2 + 1][n] = hi1;
            } else if constexpr (TY == 12 || TY == 13) {
                const int s = b32 & 7;
                if (half == 0) {
                    const float d = __half2float(__ushort_as_half(uint16_t(pf[0] & 0xFFFFu)));
                    const float dmin = __half2float(__ushort_as_half(uint16_t(pf[0] >> 16)));
                    const uint32_t scq[3] = {pf[1], pf[2], pf[3]};
                    int sc_i, mn_i;
                    q4k_scale_min(scq, s, sc_i, mn_i);
                    Wd_s[buf][n] = d * float(sc_i);
                    Wm_s[buf][n] = -dmin * float(mn_i);
                }
                const uint32_t sh = (uint32_t) (4 * (s & 1));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t v = (pf[(TY == 12 ? 4 : 8) + i] >> sh) & 0x0F0F0F0Fu;
                    if constexpr (TY == 13) v |= ((pf[4 + i] >> s) & 0x01010101u) << 4;
                    Bs[buf][half * 4 + i][n] = (int) v;
                }
            } else if constexpr (TY == 14) {
                const int s = b32 & 7;
                const int p = s & 1;
                const int hi_nib = (s & 3) >> 1;
                if (half == 0) {
                    const float d = __half2float(__ushort_as_half(uint16_t(pf[0] & 0xFFFFu)));
                    Wd_s[buf][n] = d * float(int8_t((pf[0] >> 16) & 0xFFu));
                    Wm_s[buf][n] = d * float(int8_t(pf[0] >> 24));
                }
                const uint32_t ql_sh = (uint32_t) (4 * hi_nib);
                const uint32_t qh_sh = (uint32_t) (2 * p + 4 * hi_nib);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t wl = a2_resolve(pm0, pf + 1, i);
                    const uint32_t wh = a2_resolve(pm1, pf + 6, i);
                    const uint32_t q6 = ((wl >> ql_sh) & 0x0F0F0F0Fu) | (((wh >> qh_sh) & 0x03030303u) << 4);
                    const uint32_t neg = (~q6) & 0x20202020u;
                    Bs[buf][half * 4 + i][n] = (int) ((q6 & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
                }
            } else if constexpr (TY == 20) {
                if (half == 0) Wd_s[buf][n] = __half2float(__ushort_as_half(uint16_t(pf[0])));
                const uint32_t qx = a2_resolve(pm0, pf + 1, 0);
                const uint32_t qy = a2_resolve(pm0, pf + 1, 1);
                int lo0, hi0, lo1, hi1;
                iq4nl_decode_pair(qx, lo0, hi0);
                iq4nl_decode_pair(qy, lo1, hi1);
                Bs[buf][half * 2 + 0][n] = lo0;
                Bs[buf][half * 2 + 1][n] = lo1;
                Bs[buf][4 + half * 2 + 0][n] = hi0;
                Bs[buf][4 + half * 2 + 1][n] = hi1;
            } else if constexpr (TY == 8) {
                if (half == 0) Wd_s[buf][n] = __half2float(__ushort_as_half(uint16_t(pf[0])));
#pragma unroll
                for (int i = 0; i < 4; ++i) Bs[buf][half * 4 + i][n] = (int) a2_resolve(pm0, pf + 1, i);
            }
        } else {
            if (half == 0) {
                Wd_s[buf][n] = 0.0f;
                if constexpr (HAS_W2) Wm_s[buf][n] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) Bs[buf][half * 4 + i][n] = 0;
        }
    };

    // dp4a over NK k4-steps starting at k4_base (BK=32 sub-block or half of it for Q6_K).
    auto run_k4 = [&](int cur, int k4_base, int (&iacc)[MI][8]) {
        if constexpr (SWPIPE) {
            int ar[2][MI], br[2][8];
            lds_vec<MI>(&As[cur][k4_base][ty * MI], ar[0]);
            {
                const int4 b0 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base][tx * 4]);
                const int4 b1 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base][64 + tx * 4]);
                br[0][0] = b0.x; br[0][1] = b0.y; br[0][2] = b0.z; br[0][3] = b0.w;
                br[0][4] = b1.x; br[0][5] = b1.y; br[0][6] = b1.z; br[0][7] = b1.w;
            }
#pragma unroll
            for (int s4 = 0; s4 < NK; ++s4) {
                const int p = s4 & 1, np = p ^ 1;
                if (s4 + 1 < NK) {
                    lds_vec<MI>(&As[cur][k4_base + s4 + 1][ty * MI], ar[np]);
                    const int4 b0 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base + s4 + 1][tx * 4]);
                    const int4 b1 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base + s4 + 1][64 + tx * 4]);
                    br[np][0] = b0.x; br[np][1] = b0.y; br[np][2] = b0.z; br[np][3] = b0.w;
                    br[np][4] = b1.x; br[np][5] = b1.y; br[np][6] = b1.z; br[np][7] = b1.w;
                }
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) iacc[i][j] = dp4a_s8(ar[p][i], br[p][j], iacc[i][j]);
            }
        } else {
#pragma unroll
            for (int s4 = 0; s4 < NK; ++s4) {
                int ar[MI];
                lds_vec<MI>(&As[cur][k4_base + s4][ty * MI], ar);
                const int4 b0 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base + s4][tx * 4]);
                const int4 b1 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base + s4][64 + tx * 4]);
                const int br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) iacc[i][j] = dp4a_s8(ar[i], br[j], iacc[i][j]);
            }
        }
    };

    issue(0);
    commit(0, 0);
    __syncthreads();

#pragma unroll 1
    for (int b32 = 0; b32 < nb32; ++b32) {
        const int cur = b32 & 1;
        const int nxt = cur ^ 1;
        const bool more = (b32 + 1) < nb32;
        if (more) issue(b32 + 1);   // LDGs for tile t+1 in flight during compute on tile t

        int iacc[MI][8];
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) iacc[i][j] = 0;

        if constexpr (DUAL_SC) {
            // Q6_K: k4=0..3 uses Wd_s (sc0), k4=4..7 uses Wm_s (sc1)
            run_k4(cur, 0, iacc);
            {
                float ad[MI];
                lds_vecf<MI>(&Ad_s[cur][ty * MI], ad);
                const float4 wd0 = *reinterpret_cast<const float4*>(&Wd_s[cur][tx * 4]);
                const float4 wd1 = *reinterpret_cast<const float4*>(&Wd_s[cur][64 + tx * 4]);
                const float wd[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[i][j] = fmaf(ad[i] * wd[j], float(iacc[i][j]), acc[i][j]);
                        iacc[i][j] = 0;
                    }
            }
            run_k4(cur, 4, iacc);
            {
                float ad[MI];
                lds_vecf<MI>(&Ad_s[cur][ty * MI], ad);
                const float4 wd2_0 = *reinterpret_cast<const float4*>(&Wm_s[cur][tx * 4]);
                const float4 wd2_1 = *reinterpret_cast<const float4*>(&Wm_s[cur][64 + tx * 4]);
                const float wd2[8] = {wd2_0.x, wd2_0.y, wd2_0.z, wd2_0.w, wd2_1.x, wd2_1.y, wd2_1.z, wd2_1.w};
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(ad[i] * wd2[j], float(iacc[i][j]), acc[i][j]);
            }
        } else {
            run_k4(cur, 0, iacc);
            float ad[MI];
            lds_vecf<MI>(&Ad_s[cur][ty * MI], ad);
            const float4 wd0 = *reinterpret_cast<const float4*>(&Wd_s[cur][tx * 4]);
            const float4 wd1 = *reinterpret_cast<const float4*>(&Wd_s[cur][64 + tx * 4]);
            const float wd[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};
            if constexpr (HAS_MIN) {
                float as[MI];
                lds_vecf<MI>(&As_s[cur][ty * MI], as);
                const float4 wm0 = *reinterpret_cast<const float4*>(&Wm_s[cur][tx * 4]);
                const float4 wm1 = *reinterpret_cast<const float4*>(&Wm_s[cur][64 + tx * 4]);
                const float wm[8] = {wm0.x, wm0.y, wm0.z, wm0.w, wm1.x, wm1.y, wm1.z, wm1.w};
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = fmaf(ad[i] * wd[j], float(iacc[i][j]), fmaf(as[i], wm[j], acc[i][j]));
            } else {
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(ad[i] * wd[j], float(iacc[i][j]), acc[i][j]);
            }
        }
        if (more) commit(b32 + 1, nxt);
        __syncthreads();
    }

    // ---- Epilog: float4 stores when Y is 16B-aligned and ldy % 4 == 0; scalar fallback for tails/unaligned.
    const bool y_vec = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0) && ((ldy & 3) == 0);
#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int64_t m = m0 + ty * MI + i;
        if (m >= T) continue;
        float* yrow = Y + m * ldy;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int64_t nn = n0 + g * 64 + tx * 4;
            if (y_vec && nn + 3 < N) {
                float4 o = make_float4(acc[i][g * 4 + 0], acc[i][g * 4 + 1], acc[i][g * 4 + 2], acc[i][g * 4 + 3]);
                if (beta != 0.0f) {
                    const float4 y0 = *reinterpret_cast<const float4*>(yrow + nn);
                    o.x = fmaf(beta, y0.x, o.x); o.y = fmaf(beta, y0.y, o.y);
                    o.z = fmaf(beta, y0.z, o.z); o.w = fmaf(beta, y0.w, o.w);
                }
                *reinterpret_cast<float4*>(yrow + nn) = o;
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int64_t n = nn + e;
                    if (n >= N) continue;
                    yrow[n] = (beta == 0.0f) ? acc[i][g * 4 + e] : fmaf(beta, yrow[n], acc[i][g * 4 + e]);
                }
            }
        }
    }
#else
    (void) Xq; (void) Xd; (void) Xs; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

}  // namespace detail

inline bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DENSE_MMQ");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline bool hc_q8_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_HC_PREFILL_Q8_MMQ");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline bool swpipe_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_MMQ_SWPIPE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// IQ4_XS (23) / IQ4_NL (20) run the LDS register double-buffer by default; STRATA_MMQ_SWPIPE=0 disables it.
inline bool swpipe_default_off() {
    static const bool off = [] {
        const char* e = std::getenv("STRATA_MMQ_SWPIPE");
        return e != nullptr && e[0] == '0';
    }();
    return off;
}

inline bool type_supported(int ggml_type) {
    return ggml_type == 23 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 || ggml_type == 8;
}

inline bool shape_ok(int ggml_type, const void* W_blocks, int64_t T, int64_t N, int64_t K,
                     int64_t scratch_elems) {
    if (!type_supported(ggml_type)) return false;
    if (T < 32 || N < 64 || K < 256 || (K & 255) != 0) return false;
    if (ggml_type == 23 && ((uintptr_t) W_blocks & 7u) != 0) return false;
    if ((ggml_type == 12 || ggml_type == 13) && ((uintptr_t) W_blocks & 15u) != 0) return false;
    if ((ggml_type == 14 || ggml_type == 20 || ggml_type == 8) && ((uintptr_t) W_blocks & 1u) != 0) return false;
    // Scratch needs at least 64 rows of quantized X (Xq + Xd + optional Xs).
    const bool has_min = (ggml_type == 12 || ggml_type == 13);
    const int64_t nb32 = K >> 5;
    const int64_t row_b = K + nb32 * (has_min ? 8 : 4);
    const int64_t scratch_b = scratch_elems * 2;
    return scratch_b >= 64 * row_b + 512;
}

// SPEC 6.2: `cache` (strata::prefill::XqCacheState, owned per Gemm instance) records what the scratch's Xq/Xd/Xs
// currently hold; epoch 0 or a null cache = no reuse.
template <class XqCacheT>
inline bool run(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y,
                int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                uint16_t* scratch, int64_t scratch_elems, cudaStream_t stream,
                bool x_bf16, XqCacheT* cache, uint64_t epoch) {
    if (!shape_ok(ggml_type, W_blocks, T, N, K, scratch_elems)) return false;
    if (ldy <= 0) ldy = N;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        std::fprintf(stderr, "prefill gemm: Pascal sm_61 DP4A dense MMQ active (STRATA_DENSE_MMQ=1)\n");
    }

    const bool has_min = (ggml_type == 12 || ggml_type == 13);
    const int64_t nb32 = K >> 5;
    const int64_t scratch_b = scratch_elems * 2;
    const int64_t row_b = K + nb32 * (has_min ? 8 : 4);
    int64_t max_rows = (scratch_b - 512) / row_b;
    if (max_rows > 65472) max_rows = 65472;   // keep qgrid.y <= maxGridSize[1] (65535) & multiple of BM=64
    if (max_rows > T) max_rows = T;
    if (max_rows < T && max_rows >= 64) max_rows &= ~63ll;   // keep slices multiple of BM=64
    if (max_rows < 1) return false;

    auto align16 = [](uintptr_t p) -> uintptr_t { return (p + 15u) & ~uintptr_t(15u); };

    const uint8_t* W_bytes = reinterpret_cast<const uint8_t*>(W_blocks);
    // Xq is reusable only when one slice covers all of T (a multi-slice run leaves just the last slice in the scratch).
    const bool cacheable = cache != nullptr && epoch != 0 && max_rows >= T;
    const bool xq_hit = cacheable && cache->epoch == epoch && cache->X == X && cache->T == T && cache->K == K &&
                        cache->stream == (void*) stream && cache->x_bf16 == x_bf16 && cache->has_min == has_min &&
                        cache->scratch == scratch && cache->scratch_elems == scratch_elems;
    if (cache != nullptr && !xq_hit) cache->epoch = 0;   // stale until the quantization below succeeds
    for (int64_t t0 = 0; t0 < T; t0 += max_rows) {
        const int64_t ts = std::min<int64_t>(max_rows, T - t0);
        const uintptr_t base = align16(reinterpret_cast<uintptr_t>(scratch));
        int8_t* Xq = reinterpret_cast<int8_t*>(base);
        float* Xd = reinterpret_cast<float*>(align16(base + (size_t) ts * (size_t) K));
        float* Xs = has_min ? reinterpret_cast<float*>(align16(reinterpret_cast<uintptr_t>(Xd) +
                                                               (size_t) ts * (size_t) nb32 * sizeof(float)))
                            : nullptr;

        const dim3 qgrid((unsigned) ((nb32 + 31) / 32), (unsigned) ts);
        if (xq_hit) {
            // Xq/Xd/Xs from the previous projection on the same X in the same epoch are still in the scratch
        } else if (has_min) {
            if (x_bf16) detail::quant_f16_to_q8_kernel<true, true><<<qgrid, 256, 0, stream>>>(X + t0 * K, Xq, Xd, Xs, ts, K);
            else detail::quant_f16_to_q8_kernel<true, false><<<qgrid, 256, 0, stream>>>(X + t0 * K, Xq, Xd, Xs, ts, K);
        } else {
            if (x_bf16) detail::quant_f16_to_q8_kernel<false, true><<<qgrid, 256, 0, stream>>>(X + t0 * K, Xq, Xd, nullptr, ts, K);
            else detail::quant_f16_to_q8_kernel<false, false><<<qgrid, 256, 0, stream>>>(X + t0 * K, Xq, Xd, nullptr, ts, K);
        }
        if (!xq_hit && cacheable) {
            if (cudaPeekAtLastError() == cudaSuccess) {
                cache->epoch = epoch; cache->X = X; cache->T = T; cache->K = K; cache->stream = (void*) stream;
                cache->x_bf16 = x_bf16; cache->has_min = has_min; cache->scratch = scratch;
                cache->scratch_elems = scratch_elems;
            } else {
                cache->epoch = 0;
            }
        }

        // BM=32 tile for short slices (16 <= ts < 32), BM=64 otherwise.
        const bool bm32 = ts <= 32;
        const dim3 ggrid((unsigned) ((N + 127) / 128), (unsigned) ((ts + (bm32 ? 31 : 63)) / (bm32 ? 32 : 64)));
        float* Y_sl = Y + t0 * ldy;
        const bool swp_env = swpipe_enabled();
        const bool swp_iq = !swpipe_default_off();   // IQ4_XS / IQ4_NL: SWPIPE on by default
        if (swp_env || swp_iq) {
            static std::atomic<bool> logged_swp{false};
            if (!logged_swp.exchange(true))
                std::fprintf(stderr, "prefill gemm: Pascal sm_61 DP4A MMQ register software pipeline active (IQ4: default, others: STRATA_MMQ_SWPIPE=1)\n");
        }
#define STRATA_MMQ_LAUNCH(TYV, SWP, XS_PTR)                                                                          \
    do {                                                                                                             \
        if (bm32) detail::gemm_dp4a_sm61_kernel<TYV, SWP, 32><<<ggrid, 256, 0, stream>>>(Xq, Xd, XS_PTR, W_bytes, Y_sl, ts, N, K, ldy, beta); \
        else detail::gemm_dp4a_sm61_kernel<TYV, SWP, 64><<<ggrid, 256, 0, stream>>>(Xq, Xd, XS_PTR, W_bytes, Y_sl, ts, N, K, ldy, beta);    \
    } while (0)
        switch (ggml_type) {
            case 23:
                if (swp_iq) STRATA_MMQ_LAUNCH(23, true, nullptr); else STRATA_MMQ_LAUNCH(23, false, nullptr);
                break;
            case 12:
                if (swp_env) STRATA_MMQ_LAUNCH(12, true, Xs); else STRATA_MMQ_LAUNCH(12, false, Xs);
                break;
            case 13:
                if (swp_env) STRATA_MMQ_LAUNCH(13, true, Xs); else STRATA_MMQ_LAUNCH(13, false, Xs);
                break;
            case 14:
                if (swp_env) STRATA_MMQ_LAUNCH(14, true, nullptr); else STRATA_MMQ_LAUNCH(14, false, nullptr);
                break;
            case 20:
                if (swp_iq) STRATA_MMQ_LAUNCH(20, true, nullptr); else STRATA_MMQ_LAUNCH(20, false, nullptr);
                break;
            case 8:
                if (swp_env) STRATA_MMQ_LAUNCH(8, true, nullptr); else STRATA_MMQ_LAUNCH(8, false, nullptr);
                break;
            default:
                return false;
        }
#undef STRATA_MMQ_LAUNCH
    }
    return true;
}

}  // namespace strata::prefill::mmq_sm61
