// include/strata/kernels/qsa_select.hpp - plan v0.3 P5/P7: the QSA indexer's block scores and top-k selection,
// for many queries at once and at long context.
//
// The per-token path scores every pooled block with one FP64 block per row (qsa_index_kernel) and selects with a
// single-block kernel that makes 32 bit-serial passes over every CELL (topk_kernel): ~0.1-0.2 ms per query at 32K,
// once per QSA layer and token - 1-2 ms of a decode token and most of a 32K prompt's time.  Here:
//
//   qsa_block_scores : one warp per (query, block), FP32; relu per indexer head, summed; block n_bid (the
//                      incomplete tail) scores the `dead` key and gets +1e9 when it has cells - which is exactly
//                      what the per-token path reads there, because pooled[n_bid] holds `dead` at that time (in
//                      a chunk it may already hold a block completed later, so it is not read).
//   qsa_block_topk   : one block per query; a 4-pass radix select over the query's n_bid + 1 blocks, each
//                      weighted by its cell count, then the cells emitted in ascending order with ties to the
//                      lowest index - the same selection as topk_kernel, over a quarter of the elements.  On sm_90+
//                      a call of up to 16 queries runs it on a cluster of 8 CTAs per query: the same ids.
//
// Queries carry their own step record (pos, n_kv, n_bid, width) as everywhere else in QSA.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_two_pass.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

/// Prompt block-scorer variant resolved for a device and its environment (qsa_block_scores_tc).  kWarp means no
/// prompt scorer variant is enabled/supported here (the call returns false and the caller keeps the warp path).
enum class QsaScorerVariant : uint8_t {
    kWarp = 0,
    kSimt1,        ///< block_scores_simt_kernel (32x64x32x4; gfx103x: 32x128x16x8)
    kSimt2,        ///< block_scores_simt2_kernel<32, 128>
    kSimt2Tile64,  ///< block_scores_simt2_kernel<64, 64> (STRATA_SIMT2_TILE=2)
    kSimt3Hfma2,   ///< block_scores_simt2_hfma2_kernel (Pascal GP100)
    kSimt4Dp4a,    ///< block_scores_simt4_dp4a_kernel (Pascal GP102 sm_61+, per-32-dim INT8 DP4A)
    kTc,           ///< block_scores_tc_kernel (3xTF32, sm_80+)
    kWmma,         ///< block_scores_wmma_kernel (HIP gfx12 / gfx11 WMMA series)
};

/// Top-k family forced by the environment; kAuto follows the per-call geometry rules.
enum class QsaTopkFamily : uint8_t { kAuto = 0, kRef, kSplit, kSample, kCluster, kMulti };

/// Resolved top-k gates and thresholds.  All fields are pure functions of QsaSelectDevice/QsaSelectEnv.
struct QsaTopkPlan {
    QsaTopkFamily family = QsaTopkFamily::kAuto;  ///< kRef when STRATA_TOPK_OLD is present
    bool old = false;               ///< STRATA_TOPK_OLD present (any value)
    bool cluster = false;           ///< STRATA_QSA_CLUSTER unset or non-zero
    bool split = false;             ///< STRATA_TOPK_SPLIT / Turing split kernels
    bool sample = false;            ///< STRATA_TOPK_SAMPLE / Turing one-read sample
    bool capacity_guard = false;    ///< STRATA_TOPK_CAPACITY_GUARD present
    bool active_any = false;        ///< STRATA_TOPK_ACTIVE_ANY starts with '1'
    bool active_turing = false;     ///< sm_75 prop or Volta/P100 default
    bool turing_wide = true;        ///< STRATA_TOPK_STREAM unset or not starting with '0'
    int multi_mode = 0;             ///< STRATA_TOPK_MULTI: 0 off, 1 on any card, 2 cc 6.x default
    int multi_n = 0;                ///< STRATA_TOPK_MULTI_N (> 0: fixed CTAs per query)
    int64_t reg_min_blocks = 7168;  ///< HIP STRATA_TOPK_REG_MIN_BLOCKS (default 7168)
    int64_t split_min_blocks = 16384;
    int64_t wide_min_blocks = 4608;
    int64_t band_min_blocks = 22528;
    int64_t sample_min_blocks = 28672;
};

/// Raw environment strings gathered once by the adapter; resolve() parses them without touching getenv.
struct QsaSelectEnv {
    const char* scores_multi = nullptr;
    const char* qsa_early_exit = nullptr;
    const char* qsa_rows = nullptr;
    const char* sm70_perf = nullptr;
    const char* defaults = nullptr;
    const char* scores_thread = nullptr;
    const char* scores_halve = nullptr;
    const char* scores_thread_trace = nullptr;
    const char* qsa_warp = nullptr;
    const char* select_simt = nullptr;
    const char* simt2_tile = nullptr;
    const char* select_alt_min_tokens = nullptr;
    const char* select_wmma = nullptr;
    const char* topk_old = nullptr;
    const char* qsa_cluster = nullptr;
    const char* topk_split = nullptr;
    const char* topk_capacity_guard = nullptr;
    const char* topk_active_any = nullptr;
    const char* topk_stream = nullptr;
    const char* topk_sample = nullptr;
    const char* topk_reg_min_blocks = nullptr;
    const char* scores_dx = nullptr;
    const char* scores_dx_hfma2 = nullptr;
    const char* topk_multi = nullptr;
    const char* topk_multi_n = nullptr;
    const char* select_two_pass = nullptr;
    const char* select_two_pass_check = nullptr;
    const char* select_two_pass_min = nullptr;
    const char* sm75_perf = nullptr;
    const char* emulate_cc = nullptr;
    const char* amd_community = nullptr;
};

/// Device properties relevant to the plan (no CUDA types); adapter fills once per device.
struct QsaSelectDevice {
    int major = 0;
    int minor = 0;
    int sms = 0;
    bool valid = true;        ///< cudaGetDevice + properties succeeded
    bool hip = false;         ///< HIP build/device
    bool hip_rdna3 = false;   ///< gfx1100-1102 (scores_thread_arch == 1)
    bool hip_gfx12 = false;   ///< gfx1200/1201 (scores_thread_arch == 2)
    bool hip_wmma = false;    ///< gfx12 or gfx11 WMMA series (sel_gfx12_device)
    bool hip_gfx103 = false;  ///< gfx103x prefix (sel_gfx103_device)
    bool volta_forever = false;  ///< strata::volta_forever_active()
};

/// Resolved host selection plan for one device; carries no CUDA calls and is unit-testable from inputs alone.
struct QsaSelectPlan {
    int cc = 0;             ///< effective compute capability (STRATA_EMULATE_CC / remap applied)
    int cc_major = 0;       ///< effective major (strata::cc_major_of)
    bool valid = true;
    bool hip = false;
    bool sm75_series = false;
    bool sm75_default = false;  ///< is_sm75 && sm75_series
    bool sm70_perf = false;     ///< STRATA_SM70_PERF / STRATA_DEFAULTS
    bool sm70_default = false;  ///< cc == 70 && sm70_perf
    bool warp_forced = false;   ///< STRATA_QSA_WARP=1|select

    bool scores_multi = false;
    bool scores_early_exit = false;
    bool rows_env = false;
    bool scores_thread_trace = false;

    QsaScorerVariant prompt_scorer = QsaScorerVariant::kWarp;  ///< qsa_block_scores_tc
    int simt_mode = 0;          ///< resolved STRATA_SELECT_SIMT (HIP default included)
    bool simt2_tile_64 = false; ///< STRATA_SIMT2_TILE=2
    bool simt_rdna2_tiles = false;  ///< gfx103x 32x128x16x8 SIMT tiling
    int64_t alt_min_tokens = 0;     ///< STRATA_SELECT_ALT_MIN_TOKENS / gfx12 simt2 default
    bool scores_thread = false;     ///< thread-per-head scorer enabled
    bool scores_halve = false;      ///< halve reduction scorer enabled
    bool dx_on = false;             ///< STRATA_SCORES_DX path enabled
    bool dx_hfma2 = false;          ///< STRATA_SCORES_DX_HFMA2 / GP100 default
    int dx_sms = 0;                 ///< multiprocessors for the dx grid

    QsaTopkPlan topk;

    bool two_pass_requested = false;  ///< STRATA_SELECT_TWO_PASS=1
    bool two_pass_check = false;      ///< STRATA_SELECT_TWO_PASS_CHECK=1
    bool two_pass_device_ok = false;  ///< sm_80+ and not STRATA_QSA_WARP
    int64_t two_pass_min_blocks = two_pass::kMinBlocksDefault;
};

/// Pure resolver: defaults, env precedence and per-architecture thresholds are all functions of these inputs.
inline QsaSelectPlan resolve(const QsaSelectDevice& dev, const QsaSelectEnv& env) {
    QsaSelectPlan p;
    auto atoi_def = [](const char* v, int d) { return v ? std::atoi(v) : d; };
    auto flag01 = [](const char* v) { return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; };
    auto on_default = [](const char* v) { return v == nullptr || std::atoi(v) != 0; };
    auto exact1 = [](const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; };
    auto nonzero_text = [](const char* v) { return v != nullptr && v[0] != '\0'; };
    auto first_is = [](const char* v, char c) { return v != nullptr && v[0] == c; };

    const int emulated = [&] {
        const int v = env.emulate_cc ? std::atoi(env.emulate_cc) : 0;
        return v >= 75 && v < 120 ? v : 0;
    }();
    p.cc = emulated ? emulated : (dev.volta_forever && dev.major == 7 && dev.minor == 5 ? 70 : 10 * dev.major + dev.minor);
    p.cc_major = emulated ? emulated / 10 : dev.major;
    p.valid = dev.valid;
    p.hip = dev.hip;
    p.sm75_series = env.sm75_perf == nullptr || std::atoi(env.sm75_perf) != 0;
    p.sm75_default = p.cc == 75 && p.sm75_series;
    p.sm70_perf = (env.sm70_perf == nullptr || env.sm70_perf[0] != '0') &&
                  !(env.defaults != nullptr && std::strcmp(env.defaults, "026") == 0);
    p.sm70_default = p.cc == 70 && p.sm70_perf;
    p.warp_forced = env.qsa_warp != nullptr &&
                    (std::strcmp(env.qsa_warp, "1") == 0 || std::strcmp(env.qsa_warp, "select") == 0);

    p.scores_multi = on_default(env.scores_multi);
    p.scores_early_exit = on_default(env.qsa_early_exit);
    p.rows_env = exact1(env.qsa_rows);

    const int thread_env_hip = env.scores_thread == nullptr ? -1 : (std::atoi(env.scores_thread) == 1 ? 1 : 0);
    p.scores_thread_trace = thread_env_hip == -1 || env.scores_thread_trace != nullptr;

    if (dev.hip) {
        const int simt_env = env.select_simt == nullptr
                                 ? -1
                                 : (env.select_simt[0] == '1' ? 1 : env.select_simt[0] == '2' ? 2 : 0);
        const char* tun = env.amd_community;
        const bool community = tun == nullptr || tun[0] == '\0' ||
                               !(std::strcmp(tun, "0") == 0 || std::strcmp(tun, "off") == 0 ||
                                 std::strcmp(tun, "false") == 0 || std::strcmp(tun, "no") == 0);
        const int simt_v = simt_env >= 0 ? simt_env : (community && dev.hip_gfx103 ? 2 : 0);
        const bool wmma_on = env.select_wmma != nullptr && env.select_wmma[0] != '\0' && env.select_wmma[0] != '0';
        const int64_t alt_min_env =
            nonzero_text(env.select_alt_min_tokens) ? (int64_t) std::atoll(env.select_alt_min_tokens) : (int64_t) -1;
        const int64_t min_tok = alt_min_env >= 0 ? alt_min_env : (simt_env < 0 && simt_v == 2 ? 28672 : 0);
        p.simt_mode = simt_v;
        p.simt_rdna2_tiles = dev.hip_gfx103;
        p.alt_min_tokens = (simt_v != 0 || wmma_on) ? min_tok : 0;
        if (!dev.valid)
            p.prompt_scorer = QsaScorerVariant::kWarp;
        else if (simt_v != 0 && !(wmma_on && dev.hip_wmma))
            p.prompt_scorer = simt_v == 2 ? QsaScorerVariant::kSimt2 : QsaScorerVariant::kSimt1;
        else if (wmma_on && dev.hip_wmma)
            p.prompt_scorer = QsaScorerVariant::kWmma;
        else
            p.prompt_scorer = QsaScorerVariant::kWarp;
        const int arch = dev.hip_gfx12 ? 2 : dev.hip_rdna3 ? 1 : 0;
        p.scores_thread = dev.valid && thread_env_hip != 0 &&
                          (arch == 2 || (thread_env_hip == 1 && arch == 1));
    } else {
        const int simt = env.select_simt == nullptr
                             ? 0
                             : (env.select_simt[0] == '1' ? 1
                                : env.select_simt[0] == '2' ? 2
                                : env.select_simt[0] == '3' ? 3
                                : env.select_simt[0] == '4' ? 4 : 0);
        const bool tile64 = atoi_def(env.simt2_tile, 1) == 2;
        p.simt_mode = simt;
        p.simt2_tile_64 = tile64;
        const int routed_major = p.warp_forced ? 7 : p.cc_major;
        if (!dev.valid) {
            p.prompt_scorer = QsaScorerVariant::kWarp;
        } else if (routed_major < 8) {
            if (simt == 1) {
                p.prompt_scorer = QsaScorerVariant::kSimt1;
            } else if (simt == 2 || simt == 3 || simt == 4) {
                if (simt == 3 && routed_major == 6 && dev.minor == 0)
                    p.prompt_scorer = QsaScorerVariant::kSimt3Hfma2;
                else if (simt == 4 && (routed_major > 6 || (routed_major == 6 && dev.minor >= 1)))
                    p.prompt_scorer = QsaScorerVariant::kSimt4Dp4a;
                else
                    p.prompt_scorer = tile64 ? QsaScorerVariant::kSimt2Tile64 : QsaScorerVariant::kSimt2;
            } else {
                p.prompt_scorer = QsaScorerVariant::kWarp;
            }
        } else {
            p.prompt_scorer = QsaScorerVariant::kTc;
        }
        const int thread_env = flag01(env.scores_thread);
        p.scores_thread = thread_env >= 0 ? thread_env != 0 : (dev.valid && (p.sm75_default || p.sm70_default));
    }
    const int halve_env = flag01(env.scores_halve);
    p.scores_halve = halve_env >= 0 ? halve_env != 0 : (dev.valid && (p.sm75_default || p.sm70_default));

    const char* dx_v = env.scores_dx;
    const int dx_env = (dx_v != nullptr && dx_v[0] != '\0') ? std::atoi(dx_v) : -1;
    const bool pascal = dev.valid && (p.cc_major == 6 || p.sm70_default);
    p.dx_on = dev.valid && dx_env != 0 && dev.sms > 0 && (dx_env > 0 || pascal);
    p.dx_sms = dev.sms;
    const int hfma_raw = nonzero_text(env.scores_dx_hfma2)
                             ? std::atoi(env.scores_dx_hfma2)
                             : (dev.valid && dev.major == 6 && dev.minor == 0 ? 1 : 0);
    p.dx_hfma2 = hfma_raw > 0;

    QsaTopkPlan& t = p.topk;
    t.old = env.topk_old != nullptr;
    t.family = t.old ? QsaTopkFamily::kRef : QsaTopkFamily::kAuto;
    t.cluster = on_default(env.qsa_cluster);
    const int split_env = flag01(env.topk_split);
    t.split = split_env != 0 && dev.valid && (split_env == 1 || p.sm75_default);
    const int sample_env = flag01(env.topk_sample);
    t.sample = sample_env >= 0 ? sample_env != 0 : (dev.valid && (p.sm75_default || p.sm70_default));
    t.capacity_guard = env.topk_capacity_guard != nullptr;
    t.active_any = first_is(env.topk_active_any, '1');
    t.active_turing = dev.valid && ((dev.major == 7 && dev.minor == 5) || p.sm70_default);
    t.turing_wide = env.topk_stream == nullptr || env.topk_stream[0] != '0';
    t.reg_min_blocks = env.topk_reg_min_blocks != nullptr ? (int64_t) std::atoll(env.topk_reg_min_blocks) : (int64_t) 7168;
    const int multi_env =
        (env.topk_multi != nullptr && env.topk_multi[0] != '\0') ? std::atoi(env.topk_multi) : -1;
    t.multi_mode = multi_env >= 0 ? (multi_env != 0 ? 1 : 0)
                                  : (dev.valid && (p.cc_major == 6 || p.sm70_default) ? 2 : 0);
    t.multi_n = atoi_def(env.topk_multi_n, 0);

    p.two_pass_requested = exact1(env.select_two_pass);
    p.two_pass_check = exact1(env.select_two_pass_check);
    const int64_t min_blocks = env.select_two_pass_min
                                   ? (int64_t) std::atoll(env.select_two_pass_min)
                                   : two_pass::kMinBlocksDefault;
    p.two_pass_min_blocks = min_blocks < 0 ? 0 : min_blocks;
    p.two_pass_device_ok = dev.valid && (p.warp_forced ? 7 : p.cc_major) >= 8;
    return p;
}

/// scores [nq, max_blocks]; q_idx [nq, idx_n_head, idx_dim] (normed and rotated); steps [nq, kStepCount].
/// Batch windows: query q's own indexer keys - pooled[q], dead[q] (q < n <= 8).
struct QsaScoreRows {
    const float* pooled[8] = {};
    const float* dead[8] = {};
    int n = 0;
};
/// qsa_block_scores for up to 8 queries of DIFFERENT sequences in one launch (the multi kernel, per query its own
/// keys; the same arithmetic in the same order: bit-identical scores).
void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1);   ///< perf-review C-1: > 0 launches only this many blocks (the
                                                     ///< batch's largest n_bid + 1; not for a captured graph)

/// qsa_block_scores for `nq` queries of different slots, query i scoring its own slot's keys (pooled[i], dead[i]; host
/// arrays of device pointers): one launch whose blocks each compute exactly what the single-query call computes.
/// False (nothing launched) where that call would run another kernel (nq > 8, STRATA_SCORES_MULTI=0): loop instead.
bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream);

/// Slot-grouped block scores: contiguous queries of the same slot share one read of that slot's
/// `pooled`/`dead` keys across all `ntok[g]` rows in a single launch (`grid = (256, ng)`), bitwise identical to
/// per-query `qsa_block_scores`. Sized well under Ampere sm_86's 4 KB pass-by-value kernel parameter limit.
inline constexpr int kScoreMaxGroups = 8;
struct QsaScoreGroups {
    const float* pooled[kScoreMaxGroups] = {};
    const float* dead[kScoreMaxGroups] = {};
    int first[kScoreMaxGroups] = {};
    int ntok[kScoreMaxGroups] = {};
    int ng = 0;
};
static_assert(sizeof(QsaScoreGroups) <= 2048, "sm_86 4KB kernel param limit");

bool qsa_block_scores_slot_groups(const QsaScoreGroups& groups, const float* q_idx, const int32_t* steps,
                                  int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
/// QSAROWS (docs/QSAROWS.md): block_scores_multi_kernel's scores for a call of up to 4 queries, bit for bit, with the
/// queries in registers and the four heads reduce-scattered (six shuffles instead of twenty a block and query).
/// qsa_block_scores takes it with STRATA_QSA_ROWS=1; false (nothing launched) above 4 queries or on another geometry.
/// For qsa_rows_bench's parity and timing it is callable on its own.
bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);

/// The same scores on tensor cores (3xTF32, FP32-level accuracy but another summation order: not bitwise; the tail
/// block n_bid is the warp kernel's arithmetic). For the prompt path; false (nothing launched) on another geometry.
/// On AMD it is the gfx12 (RDNA4) WMMA kernel (a three-way bf16 split, six products); false on any other AMD target.
/// On CUDA below sm_80 (no TF32 tensor cores) it is an FP32 tiled kernel, also not bitwise, and only with STRATA_SELECT_SIMT=1 (otherwise false).
/// SPEC 6.1: drop the incremental INT8 key index of `pooled` (nullptr: all pools) - call when the pool's blocks may have
/// been rewritten below the previous reach (first chunk of every prefill call, KV clear, rollback).  The first call
/// also arms index reuse for STRATA_SELECT_SIMT=4; STRATA_SELECT_SIMT4_INCR=0 disables reuse, _INCR_MB caps its VRAM.
/// `first_block`: the first pool block that may have been rewritten; cached rows below (first_block - 1) stay valid
/// (0: everything is dropped).
void qsa_select_invalidate_idx_cache(const float* pooled = nullptr, int64_t first_block = 0);

/// Free the cached INT8 index of `pooled` (call before its device memory is freed or reused); nullptr: no-op.
void qsa_select_release_idx_cache(const float* pooled);

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks);

/// ids [nq, cap] (cells, ascending); `cap` >= the largest selection width.
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream,
                    int64_t active_blocks = -1);   ///< > 0: no query of the call has more than this many blocks (n_bid + 1;
                                                   ///< the same contract as qsa_block_scores's). The register kernel is
                                                   ///< chosen by this, not by the capacity max_blocks (a long
                                                   ///< --max-context otherwise sends every short prompt to the slow one).
                                                   ///< CUDA uses the bound only on sm_75; HIP keeps its existing policy.
                                                   ///< Omit it for captured graphs whose context can grow after capture.
/// The same ids on a thread-block cluster of 8 CTAs per query (sm_90+, CUDA; S19). qsa_block_topk takes it for calls
/// of up to 16 queries unless STRATA_QSA_CLUSTER=0. False (nothing launched) where it cannot run: HIP, a card or a
/// build below sm_90, or a capacity whose keys do not fit one cluster's shared memory. Capturable.
bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream);
/// The original kernel (256 threads, one shared histogram, keys read from memory on every radix pass), for tests and
/// STRATA_TOPK_OLD=1: the same ids.
void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);

/// The long-context decode select (the verifier's STRATA_SELECT_LONG=1 windows; CUDA builds with
/// STRATA_EXPERIMENTAL_SM60, elsewhere the plain calls).  qsa_block_topk_long: qsa_block_topk's ids; a call with
/// `multi_scratch` (qsa_topk_multi_scratch_ints(nq) device ints, one call at a time per scratch, no initial value), no
/// active count and <= 16 queries runs several CTAs per query (block_topk_multi_*: STRATA_TOPK_MULTI=0 off, =1 on any
/// card, default compute capability 6.x past the register kernel's reach); otherwise it is qsa_block_topk.
/// qsa_block_scores_long: qsa_block_scores's bits; a call of <= 8 queries with no active count runs
/// block_scores_dx_kernel (STRATA_SCORES_DX=0 off, =1 on any card, default compute capability 6.x); otherwise it is
/// qsa_block_scores.
void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch);
void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks);
/// Device ints a qsa_block_topk_long call of `nq` queries may use as multi_scratch (0 on a build without the multi-CTA
/// path: pass null).
int64_t qsa_topk_multi_scratch_ints(int64_t nq);

/// STRATA_SELECT_TWO_PASS=1 (the prompt path, CUDA sm_80+; the bound and the rule: qsa_two_pass.hpp).  A scores row
/// that qsa_block_topk turns into exactly the ids of qsa_block_scores_tc's row: every block is scored once in
/// single-pass TF32, the blocks whose error bound reaches the query's top-k cut-off are scored again with
/// qsa_block_scores_tc's own 3xTF32 arithmetic (bit for bit), and a query whose bound cannot be settled has its
/// 16-query tile scored again in full.  The kept blocks hold their single-pass score, so the row is NOT
/// qsa_block_scores_tc's: it is for qsa_block_topk only.  `scratch` (qsa_two_pass_scratch_bytes(nq_cap, max_blocks),
/// 16-byte aligned) holds the key norms qsa_two_pass_keys wrote for this layer and chunk.  False (nothing launched):
/// the switch is off, HIP, a card or STRATA_QSA_WARP where qsa_block_scores_tc would not run its tensor-core kernel,
/// another geometry, nq > nq_cap, too little scratch.
bool qsa_two_pass_on();             ///< STRATA_SELECT_TWO_PASS=1, read once (HIP: false; prints once where unused)
bool qsa_two_pass_check_on();       ///< STRATA_SELECT_TWO_PASS_CHECK=1, read once (a diagnostic, see qsa_two_pass_check)
int64_t qsa_two_pass_min_blocks();  ///< STRATA_SELECT_TWO_PASS_MIN (blocks), read once; default two_pass::kMinBlocksDefault
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks);
/// Once per layer and chunk, after the indexer appends and before the calls: the norms of the pooled keys [0, n_blocks).
bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream);
bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks);
/// STRATA_SELECT_TWO_PASS_CHECK: right after a two-pass call and its qsa_block_topk, against today's row and ids for
/// the same queries (ref_scores from qsa_block_scores_tc, ref_ids from qsa_block_topk on them): counts the queries
/// whose ids differ, the scored-again blocks whose score is not today's bit for bit, and the kept blocks whose
/// single-pass score lies outside the bound (two_pass::Stat).
void qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream);
/// The counters (two_pass::kStatCount of them, this device), read on `stream` (synchronized); reset: zeroed after.
bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream);

}  // namespace strata::kernels
