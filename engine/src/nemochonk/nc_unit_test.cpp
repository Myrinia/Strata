// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_kernels.cuh"
#include "nc_mmproj.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"

#include <cfloat>
#include <algorithm>
#include <cmath>
#include <limits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <vector>

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > 0.99999;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return max_diff < 1e-2;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, ((size_t)N * K + (size_t)M * (K + N)) * 4);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path (both FP32 and BF16 output)
    const size_t deq_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0, nullptr, nullptr, deq_elems);
    __nv_bfloat16* dc_bf16 = nullptr;
    cudaMalloc(&dc_bf16, M * N * 2);
    nc_linear(handle, da, W, dc_bf16, M, ddeq, 0, nullptr, nullptr, deq_elems);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    std::vector<uint16_t> g8b(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g8b.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0, dotb = 0, nab = 0;
    for (int i = 0; i < M * N; ++i) {
        dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i];
        float bv = bf16_to_f32(g8b[i]);
        dotb += bv*ref[i]; nab += bv*bv;
    }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);
    double cos8b = dotb / (std::sqrt(nab * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) f32=%.7f bf16=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8, cos8b);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc); cudaFree(dc_bf16);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999) && (cos8b > 0.9999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[10] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, ((size_t)N * K + 16 * (K + N)) * 4);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    // Multi-token T=3 fused Q8_1 parity (MTP verify batching)
    {
        const int Tm = 3;
        std::vector<float> h_st3((size_t)Tm * R * H), h_f3((size_t)Tm * H);
        std::vector<uint16_t> h_bf3((size_t)Tm * H);
        for (auto& x : h_st3) x = dist(rng);
        for (auto& x : h_bf3) x = f32_to_bf16(dist(rng));
        float *dst3 = nullptr, *df3 = nullptr;
        __nv_bfloat16 *din3 = nullptr, *dout3 = nullptr;
        uint8_t *dqf3 = nullptr, *dqr3 = nullptr;
        cudaMalloc(&dst3, h_st3.size() * 4); cudaMalloc(&df3, h_f3.size() * 4);
        cudaMalloc(&din3, h_bf3.size() * 2); cudaMalloc(&dout3, h_bf3.size() * 2);
        cudaMalloc(&dqf3, Tm * q8_bytes);    cudaMalloc(&dqr3, Tm * q8_bytes);
        cudaMemcpy(dst3, h_st3.data(), h_st3.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(din3, h_bf3.data(), h_bf3.size() * 2, cudaMemcpyHostToDevice);
        auto cmp3 = [&](const char* label) -> bool {
            cudaDeviceSynchronize();
            std::vector<uint8_t> a(Tm * q8_bytes), b(Tm * q8_bytes);
            cudaMemcpy(a.data(), dqf3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dqr3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            int bad = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) bad++;
            if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s (T=3): byte_diff=%d\n", label, bad);
            return bad == 0;
        };
        nc_wide_read_rmsnorm(dst3, d_rp, d_nw, dout3, Tm, H, R, 1e-5f, nullptr, true, dqf3);
        nc_quant_bf16_to_act_img(dout3, dqr3, Tm, H, nullptr);
        ok &= cmp3("wide_read_rmsnorm_T3");
        nc_bf16_to_f32(din3, df3, (int64_t)Tm * H, nullptr, dqf3, H);
        nc_quant_bf16_to_act_img(din3, dqr3, Tm, H, nullptr);
        ok &= cmp3("bf16_to_f32_T3");
        cudaFree(dst3); cudaFree(df3); cudaFree(din3); cudaFree(dout3); cudaFree(dqf3); cudaFree(dqr3);
    }

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (7 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (256K DSA path!)
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq(IH * ID), hw(IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr;
    int32_t *dtop = nullptr;
    uint32_t *dscr = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)KV * 4); cudaMalloc(&dtop, (size_t)TOPK * 4);
    cudaMalloc(&dscr, ((size_t)2052 + KV) * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, KV - 1, 1, IH, ID, TOPK, nullptr, dscr);
    cudaDeviceSynchronize();

    std::vector<float> scores(KV);
    std::vector<int32_t> gtop(TOPK);
    cudaMemcpy(scores.data(), dsc, (size_t)KV * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gtop.data(), dtop, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);

    std::vector<float> sorted_sc = scores;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (TOPK - 1), sorted_sc.end(), std::greater<float>());
    float kth = sorted_sc[TOPK - 1];
    std::vector<uint8_t> seen(KV, 0);
    int bad = 0;
    for (int i = 0; i < TOPK; ++i) {
        int j = gtop[i];
        if (j < 0 || j >= KV || seen[j] || scores[j] < kth) bad++;
        else seen[j] = 1;
    }
    std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 over 65536 tokens: bad=%d\n", bad);
    if (bad != 0) ok = false;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    bool ok = true;

    // 1) Bounded timeout + abort flag verification on GPU 0 (never hangs!)
    {
        cudaSetDevice(0);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_abort = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag,  sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_abort, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to,    sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t *d_flag = nullptr, *d_abort = nullptr, *d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag,  (void*)h_flag,  0);
        cudaHostGetDevicePointer(&d_abort, (void*)h_abort, 0);
        cudaHostGetDevicePointer(&d_to,    (void*)h_to,    0);

        // Timeout test (5 ms) with unsignaled flag -> must exit with *h_to == 1
        *h_flag = 0; *h_abort = 0; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t to_res = *h_to;

        // Immediate abort test -> must exit with *h_to == 2
        *h_flag = 0; *h_abort = 1; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t ab_res = *h_to;

        std::printf("[PASS/CHECK] Peer Direct Wait Timeout/Abort: timeout_flag=%u abort_flag=%u\n",
                    (unsigned)to_res, (unsigned)ab_res);
        if (to_res != 1u || ab_res != 2u) ok = false;

        cudaStreamDestroy(s);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_abort);
        cudaFreeHost((void*)h_to);
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 GPU1->GPU0 test requires >= 2 CUDA devices (found %d)\n", dev_count);
        return ok;
    }

    // 2) Test BOTH single-block L=768 (blocks=1) AND multi-block L=4096 (blocks=4 > 1)!
    for (int L : {768, 4096}) {
        std::mt19937 rng(424242u + (unsigned)L);
        const int I = (L == 768) ? 4096 : 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

        std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127);
        for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_x_bf16(L);
        std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
        for (int i = 0; i < L; ++i) {
            h_x_bf16[i] = f32_to_bf16(fdist(rng));
            h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
        }
        CpuExpertGroup cg{};
        cg.fmt = ExpertFmt::MXFP4;
        cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
        cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
        cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

        float* h_mapped_out = nullptr;
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
        *h_flag = 0;
        *h_to = 0;

        cudaSetDevice(1);
        cudaStream_t peer_stream = nullptr, main_stream = nullptr;
        cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

        __nv_bfloat16 *p_x, *p_inter;
        uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
        const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
        int32_t* p_tok; float *p_wt, *p_accum;
        int* p_blk_fin;
        cudaMalloc(&p_x, (size_t)L * 2); cudaMalloc(&p_inter, (size_t)I * 2);
        cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
        cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
        cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
        cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, (size_t)L * 4);
        cudaMalloc(&p_blk_fin, sizeof(int));
        cudaMemset(p_blk_fin, 0, sizeof(int));
        cudaMemset(p_accum, 0, (size_t)L * 4);

        cudaMemcpy(p_x, h_x_bf16.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
        const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
        int32_t tok0 = 0; float wt0 = 1.5f;
        cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

        float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
        cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

        cudaSetDevice(0);
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
        float* d_main_accum = nullptr;
        cudaMalloc(&d_main_accum, (size_t)L * 4);
        cudaMemset(d_main_accum, 0, (size_t)L * 4);
        float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr; uint32_t* d_to_main = nullptr;
        cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to_main, (void*)h_to, 0);

        nc_wait_flag_ge(d_flag_main, 1u, main_stream, nullptr, 5000000000ULL, d_to_main);
        nc_add_f32(d_main_accum, d_out_main, L, main_stream);

        cudaSetDevice(1);
        nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
        nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

        cudaSetDevice(0);
        cudaStreamSynchronize(main_stream);
        std::vector<float> main_out(L);
        cudaMemcpy(main_out.data(), d_main_accum, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_diff = 0;
        for (int i = 0; i < L; ++i) {
            double a = cpu_out[i], b = main_out[i];
            dot += a * b; na += a * a; nb += b * b;
            max_diff = std::max(max_diff, std::abs(a - b));
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const uint32_t final_flag = *h_flag;
        const uint32_t to_flag = *h_to;
        const int blocks = std::max(1, ((L >> 2) + 255) / 256);
        std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0, L=%d, blocks=%d): cos=%.7f max_abs=%.6f flag=%u timeout=%u\n",
                    L, blocks, cos_sim, max_diff, (unsigned)final_flag, (unsigned)to_flag);
        if (!(cos_sim > 0.99999 && final_flag == 1u && to_flag == 0u)) ok = false;

        cudaFree(d_main_accum);
        cudaStreamDestroy(main_stream);
        cudaSetDevice(1);
        cudaStreamSynchronize(peer_stream);
        cudaStreamDestroy(peer_stream);
        cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
        cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
        cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
        cudaFreeHost(h_mapped_out);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaSetDevice(0);
    }
    return ok;
}

static bool test_q8_1_subnormal_zero() {
    bool ok = true;
    const int K = 256;
    const float sub = 1e-38f;
    const uint16_t sub_bf16 = f32_to_bf16(sub);

    // 1) K-quant Q8_1 activation image (nc_quant_bf16_to_act_img)
    {
        std::vector<uint16_t> h_in(K, sub_bf16);
        const size_t col_b = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        __nv_bfloat16* d_in = nullptr;
        uint8_t* d_img = nullptr;
        cudaMalloc(&d_in, (size_t)K * 2);
        cudaMalloc(&d_img, col_b);
        cudaMemcpy(d_in, h_in.data(), (size_t)K * 2, cudaMemcpyHostToDevice);
        nc_quant_bf16_to_act_img(d_in, d_img, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h_img(col_b);
        cudaMemcpy(h_img.data(), d_img, col_b, cudaMemcpyDeviceToHost);
        const int nb = K / 32;
        const float* ds = reinterpret_cast<const float*>(h_img.data() + K);
        const float* ss = reinterpret_cast<const float*>(h_img.data() + K + dsz);
        int bad = 0;
        for (int i = 0; i < K; ++i) if (h_img[(size_t)i] != 0) bad++;
        for (int b = 0; b < nb; ++b) {
            if (!std::isfinite(ds[b]) || ds[b] != 0.0f || !std::isfinite(ss[b]) || ss[b] != 0.0f) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1 ActImg Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_img);
    }

    // 2) Strata S_K FWHT64 + Q8_1_G64 (nc_fwht64_quant_q8_1_gpu)
    {
        std::vector<float> h_in(K, sub);
        float* d_in = nullptr;
        NcBlockQ8_1_G64* d_out = nullptr;
        cudaMalloc(&d_in, (size_t)K * sizeof(float));
        cudaMalloc(&d_out, (size_t)(K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_in, h_in.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nc_fwht64_quant_q8_1_gpu(d_in, d_out, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> h_out(K / 64);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bad = 0;
        for (const auto& blk : h_out) {
            if (!std::isfinite(blk.d) || blk.d != 0.0f || !std::isfinite(blk.s) || blk.s != 0.0f) bad++;
            for (int i = 0; i < 64; ++i) if (blk.qs[i] != 0) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1_G64 FWHT64 Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_out);
    }
    return ok;
}

static bool test_mxfp4_w1_grouped_non_mult16() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=100 (100 % 16 == 4 != 0) so partial tail CTA
    // must still reach __syncthreads() cleanly without deadlock and match scalar reference!
    std::mt19937 rng(777100);
    const int L = 64, I = 100, T = 4;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {2, 0, 3, 1};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped (inter_dim=%d, non-mult16): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_router_topk_nonfinite_logits() {
    const int T = 3, E = 256, K = 8;
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)T * E);
    for (int e = 0; e < E; ++e) h_logits[(size_t)0 * E + e] = ninf;
    for (int e = 0; e < E; ++e) h_logits[(size_t)1 * E + e] = qnan;
    for (int e = 0; e < E; ++e) h_logits[(size_t)2 * E + e] = (e & 1) ? qnan : ninf;
    h_logits[(size_t)2 * E + 17]  = 1.0f;
    h_logits[(size_t)2 * E + 42]  = 2.0f;
    h_logits[(size_t)2 * E + 200] = 3.0f;

    float *d_logits = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * K * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_moe_router_topk(d_logits, nullptr, d_ids, d_wts, T, E, K, 2.5f, false, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = (ce == cudaSuccess);
    int oob = 0, dup = 0, nonfin = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> seen;
        for (int k = 0; k < K; ++k) {
            int32_t id = h_ids[(size_t)t * K + k];
            float w = h_wts[(size_t)t * K + k];
            if (id < 0 || id >= E) oob++;
            if (!seen.insert(id).second) dup++;
            if (!std::isfinite(w)) nonfin++;
        }
    }
    bool order_ok = (h_ids[(size_t)2 * K + 0] == 200 &&
                     h_ids[(size_t)2 * K + 1] == 42 &&
                     h_ids[(size_t)2 * K + 2] == 17);
    if (oob != 0 || dup != 0 || nonfin != 0 || !order_ok) ok = false;
    std::printf("[PASS/CHECK] Router Top-K (-inf/NaN, E=%d): oob=%d dup=%d nonfin=%d finite_top3=(%d,%d,%d)\n",
                E, oob, dup, nonfin,
                (int)h_ids[(size_t)2 * K + 0], (int)h_ids[(size_t)2 * K + 1], (int)h_ids[(size_t)2 * K + 2]);
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_wts);
    return ok;
}

static bool test_prefix_kv_invalidation() {
    struct MockCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker tr;
    std::vector<MockCheckpoint> cps;
    bool ok = true;

    // 1) Conv A prefills [10, 20, 30, 40] + MTP [20, 30, 40] and saves CP_A (pos=4, mtp_pos=3)
    const int seqA[4] = {10, 20, 30, 40};
    tr.on_trunk_write(0, seqA, 4, cps);
    tr.on_mtp_write(0, seqA + 1, 3, false, cps);
    cps.push_back({4, 3, {10, 20, 30, 40}, tr.mtp_kv_tokens});

    // Conv B resets (cur_pos=0, physical KV NOT cleared!) and overwrites [99, 88, 77] -> CP_A MUST be invalidated!
    const int seqB[3] = {99, 88, 77};
    tr.on_trunk_write(0, seqB, 3, cps);
    const int seqA_next[5] = {10, 20, 30, 40, 50};
    int match_after_B = tr.find_best_checkpoint_idx(seqA_next, 4, true, cps);
    if (!cps.empty() || match_after_B != -1) ok = false;

    // 2) Shared prefix [1, 2] -> save CP_P (pos=2), extend A [3, 4] -> save CP_A2 (pos=4),
    //    branch B restores CP_P and writes [9] at pos=2 -> CP_A2 MUST be invalidated, CP_P MUST stay valid!
    tr.clear();
    cps.clear();
    const int pref[2] = {1, 2};
    const int extA[2] = {3, 4};
    tr.on_trunk_write(0, pref, 2, cps);
    cps.push_back({2, 0, {1, 2}, {}});
    tr.on_trunk_write(2, extA, 2, cps);
    cps.push_back({4, 0, {1, 2, 3, 4}, {}});
    const int extB[1] = {9};
    tr.on_trunk_write(2, extB, 1, cps);
    const int q_shared[3] = {1, 2, 7};
    const int q_oldA[5]   = {1, 2, 3, 4, 5};
    int m_shared = tr.find_best_checkpoint_idx(q_shared, 2, false, cps);
    int m_oldA   = tr.find_best_checkpoint_idx(q_oldA, 4, false, cps);
    if (cps.size() != 1 || m_shared != 0 || m_oldA != 0 || cps[0].pos != 2) ok = false;

    // 3) Single-token overwrite at pos=0 invalidates CP at pos=2
    const int diff0[1] = {777};
    tr.on_trunk_write(0, diff0, 1, cps);
    if (!cps.empty() || tr.find_best_checkpoint_idx(q_shared, 2, false, cps) != -1) ok = false;

    // 4) MTP speculative draft overwrite at mtp_pos=2 invalidates CP with mtp_pos=3 while keeping CP with mtp_pos=1
    tr.clear();
    cps.clear();
    const int s4[4] = {5, 6, 7, 8};
    tr.on_trunk_write(0, s4, 4, cps);
    tr.on_mtp_write(0, s4 + 1, 3, false, cps);
    cps.push_back({2, 1, {5, 6}, {6}});
    cps.push_back({4, 3, {5, 6, 7, 8}, {6, 7, 8}});
    const int draft1[1] = {8};
    tr.on_mtp_write(2, draft1, 1, true, cps);
    int m_mtp = tr.find_best_checkpoint_idx(s4, 3, true, cps);
    if (cps.size() != 1 || m_mtp != 0 || cps[0].pos != 2) ok = false;

    // 5) Non-token BF16 embedding write (nullptr) invalidates overlapping checkpoints
    tr.on_trunk_write(1, nullptr, 1, cps);
    if (!cps.empty()) ok = false;

    std::printf("[PASS/CHECK] Prefix Checkpoint DSA/MTP KV Invalidation: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t gran = nc_vmm_granularity(dev);
    if (gran == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow 2 chunks & return 1 OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}

static bool test_eprof_peer_interleave_placement() {
    const int E = 512;
    std::vector<int> ordered((size_t)E);
    // Non-identity hot order (reversed + shuffled) to catch any slot-index vs expert-id confusion
    for (int i = 0; i < E; ++i) ordered[(size_t)i] = (E - 1 - ((i * 73 + 19) % E));
    // Verify permutation is unique
    std::vector<int> rank((size_t)E, -1);
    for (int i = 0; i < E; ++i) rank[(size_t)ordered[(size_t)i]] = i;

    struct Case { int vram; int peer; bool interleave; };
    const Case cases[] = {
        {126, 253, true},
        {193, 231, true},
        {300, 100, true},
        {193, 231, false},
        {193, 0,   true},
    };
    for (const auto& tc : cases) {
        std::vector<int> e2s((size_t)E, -1), s2e((size_t)tc.vram, -1);
        std::vector<uint64_t> lru((size_t)tc.vram, 0);
        std::vector<int> pe2s((size_t)E, -1), ps2e((size_t)tc.peer, -1);
        std::vector<bool> in_v((size_t)E, false), in_p((size_t)E, false);
        nc_assign_vram_peer_slots(ordered, tc.vram, tc.peer, tc.interleave,
                                  e2s, s2e, lru, pe2s, ps2e, in_v, in_p);
        int v_cnt = 0, p_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (in_v[(size_t)e] && in_p[(size_t)e]) {
                std::printf("[FAIL] eprof placement overlap on expert %d\n", e);
                return false;
            }
            if (in_v[(size_t)e]) {
                v_cnt++;
                int s = e2s[(size_t)e];
                if (s < 0 || s >= tc.vram || s2e[(size_t)s] != e || lru[(size_t)s] != 1) {
                    std::printf("[FAIL] eprof VRAM bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
            if (in_p[(size_t)e]) {
                p_cnt++;
                int s = pe2s[(size_t)e];
                if (s < 0 || s >= tc.peer || ps2e[(size_t)s] != e) {
                    std::printf("[FAIL] eprof Peer bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
        }
        if (v_cnt != tc.vram || p_cnt != tc.peer) {
            std::printf("[FAIL] eprof placement counts %d/%d vs %d/%d\n", v_cnt, p_cnt, tc.vram, tc.peer);
            return false;
        }
        // Monotonic hotness order on each GPU (coldest at tail for --elastic eviction)
        for (int s = 1; s < tc.vram; ++s) {
            if (rank[(size_t)s2e[(size_t)s]] <= rank[(size_t)s2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof GPU0 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        for (int s = 1; s < tc.peer; ++s) {
            if (rank[(size_t)ps2e[(size_t)s]] <= rank[(size_t)ps2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof Peer GPU1 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        // Interleaved mode must split top 2*min(vram,peer) experts 50/50
        if (tc.interleave && tc.vram > 0 && tc.peer > 0) {
            const int top2 = 2 * std::min(tc.vram, tc.peer);
            int top_g = 0, top_p = 0;
            for (int i = 0; i < top2; ++i) {
                int e = ordered[(size_t)i];
                if (in_v[(size_t)e]) top_g++;
                if (in_p[(size_t)e]) top_p++;
            }
            if (top_g != top2 / 2 || top_p != top2 / 2) {
                std::printf("[FAIL] eprof peer balance %d vs %d (expected %d each)\n", top_g, top_p, top2 / 2);
                return false;
            }
        }
    }
    std::printf("[PASS/CHECK] eprof + Peer 1:1 balanced placement (5 cases, bijection + monotonic + 50/50 top split): OK\n");
    return true;
}

// Regression (fork PR #67): the top 24 SplitMix bits 0xFFFFFF + 0.5 round to 1.0 in float, -logf(-logf(1)) = +inf, and a token with
// logit -20 beat logit 0. With the draw clamped below 1 the logit-0 token must win for this seed.
static bool test_gumbel_top_draw_clamp() {
    float h[2] = {-20.0f, 0.0f};
    float* d_logits = nullptr;
    float* d_val = nullptr;
    int32_t* d_id = nullptr;
    cudaMalloc(&d_logits, sizeof(h));
    cudaMalloc(&d_val, 64 * sizeof(float));
    cudaMalloc(&d_id, 64 * sizeof(int32_t));
    cudaMemcpy(d_logits, h, sizeof(h), cudaMemcpyHostToDevice);
    nc_sample_gumbel_f32(d_logits, 2, 1.0f, 0.0f, 0x70c243c2e68f4879ULL, d_id, d_val, nullptr);
    int32_t id = -1;
    cudaMemcpy(&id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_logits); cudaFree(d_val); cudaFree(d_id);
    const bool ok = (id == 1);
    std::printf("[%s] Gumbel sampler top-draw clamp (seed 0x70c243c2e68f4879, logits [-20, 0]): picked %d\n", ok ? "PASS/CHECK" : "FAIL", (int)id);
    return ok;
}

static bool test_gpu_sampling() {
    const int V = 262144;
    std::vector<float> h_logits(V, -20.0f);
    h_logits[100] = 10.0f;
    h_logits[200] = 10.0f;
    h_logits[300] = 0.0f; // below min_p=0.05 cutoff (exp(-10) << 0.05)

    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_out_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_out_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    int c100 = 0, c200 = 0, bad = 0;
    for (uint64_t s = 1; s <= 100; ++s) {
        nc_sample_gumbel_f32(d_logits, V, 1.0f, 0.05f, s * 1337ULL, d_out_id, d_max_val, nullptr);
        int32_t id = -1;
        cudaMemcpy(&id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (id == 100) c100++;
        else if (id == 200) c200++;
        else bad++;
    }

    nc_filter_logits_f32(d_logits, V, 1.0f, 0.05f, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr);
    int32_t cnt = -1;
    cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_out_id);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);

    bool pass = (bad == 0 && c100 > 25 && c200 > 25 && cnt == 2);
    std::printf("[%s] GPU Sampling (V=%d): c100=%d c200=%d bad=%d filtered_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, c100, c200, bad, cnt);
    return pass;
}

// GPU min_p cut + nc_sampling_dist_from must give the distribution of the full-row path bit for bit (ties included),
// and nc_argmax_margin_f32 the argmax (lowest id) with the top1 - top2 gap.
static bool test_compact_sampling_parity() {
    const int V = 262144, CAP = 1024;
    std::mt19937_64 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float *d_logits = nullptr, *d_max_val = nullptr, *d_val = nullptr;
    int32_t *d_cnt = nullptr, *d_id = nullptr, *d_pkt = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_val, CAP * sizeof(float));
    cudaMalloc(&d_cnt, sizeof(int32_t));
    cudaMalloc(&d_id, (CAP + 64) * sizeof(int32_t));
    cudaMalloc(&d_pkt, 2 * sizeof(int32_t));

    const NcSamplingParams cfgs[3] = {{0.6f, 0.95f, 0.005f, 0}, {1.0f, 1.0f, 0.05f, 40}, {1.4f, 0.8f, 0.005f, 0}};
    std::vector<float> lg((size_t)V), val((size_t)CAP);
    std::vector<int32_t> ids((size_t)CAP);
    bool ok = true;
    int compared = 0;
    for (int trial = 0; trial < 6; ++trial) {
        for (auto& x : lg) x = nd(rng);
        // a few dozen candidates near the top, two of them tied with each other; the last trial ties the maximum
        for (int i = 0; i < 40; ++i) lg[(size_t)(rng() % (uint64_t)V)] = 12.0f + nd(rng);
        lg[1000] = lg[200000] = 13.0f;
        if (trial == 5) lg[50] = lg[60] = 40.0f;
        cudaMemcpy(d_logits, lg.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

        for (const auto& sp : cfgs) {
            nc_filter_logits_f32(d_logits, V, sp.temp, sp.min_p, d_max_val, d_cnt, d_val, d_id, CAP, nullptr);
            int32_t cnt = 0;
            cudaMemcpy(&cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (cnt <= 0 || cnt > CAP) continue;
            cudaMemcpy(val.data(), d_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ids.data(), d_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost);
            std::vector<std::pair<float, int>> cands;
            for (int c = 0; c < cnt; ++c) cands.push_back({val[(size_t)c], ids[(size_t)c]});
            NcSamplingDist a, b;
            nc_sampling_dist(lg.data(), V, sp, a);
            nc_sampling_dist_from(cands, sp, b);
            ok = ok && a.ids == b.ids && a.w == b.w && a.total == b.total && a.greedy == b.greedy;
            ++compared;
        }

        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[(size_t)i] > lg[(size_t)best]) best = i;
        float second = -FLT_MAX;
        for (int i = 0; i < V; ++i) if (i != best && lg[(size_t)i] > second) second = lg[(size_t)i];
        nc_argmax_margin_f32(d_logits, V, d_pkt, d_max_val, nullptr);
        int32_t pkt[2] = {};
        cudaMemcpy(pkt, d_pkt, sizeof(pkt), cudaMemcpyDeviceToHost);
        float margin = 0.0f;
        std::memcpy(&margin, &pkt[1], sizeof(float));
        ok = ok && pkt[0] == best && margin == lg[(size_t)best] - second;
    }
    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_val); cudaFree(d_cnt); cudaFree(d_id); cudaFree(d_pkt);
    ok = ok && compared >= 12;
    std::printf("[%s] Compact sampling packet parity (%d distributions) + draft argmax/margin (6 rows)\n",
                ok ? "PASS/CHECK" : "FAIL", compared);
    return ok;
}

static bool test_mxfp4_tc_grouped_parity() {
#if defined(STRATA_USE_HIP)
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on HIP (nvcuda::wmma kernels are CUDA-only)\n");
    return true;
#endif
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int T = 32, L = 768, I = 768;
    const float clamp_s = 16.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_w1p(I * L / 2), h_w1s(I * L / 32);
    std::vector<uint8_t> h_w2p(L * I / 2), h_w2s(L * I / 32);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(124 + (rng() % 5));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(124 + (rng() % 5));

    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (size_t i = 0; i < h_lat_f32.size(); ++i) {
        h_lat_bf16[i] = f32_to_bf16(dist(rng));
        uint32_t u = (uint32_t)h_lat_bf16[i] << 16;
        std::memcpy(&h_lat_f32[i], &u, 4);
    }
    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int t = 0; t < T; ++t) h_toks[t] = t;

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *d_lat, *d_inter;
    float *d_acc_ref, *d_acc_tc, *d_wts;
    int32_t *d_toks;
    GpuExpertGroup *d_grp;
    cudaMalloc(&dw1p, h_w1p.size()); cudaMalloc(&dw1s, h_w1s.size());
    cudaMalloc(&dw2p, h_w2p.size()); cudaMalloc(&dw2s, h_w2s.size());
    cudaMalloc(&d_lat, h_lat_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_toks, T * 4); cudaMalloc(&d_wts, T * 4);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(dw1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat_bf16.data(), h_lat_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T * 4, cudaMemcpyHostToDevice);
    GpuExpertGroup hgrp_tc{dw1p, dw1s, dw2p, dw2s, 0, T};
    std::vector<GpuExpertGroup> hgrp_ref;
    for (int off = 0; off < T; off += 8) {
        hgrp_ref.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T - off)});
    }
    GpuExpertGroup* d_grp_ref = nullptr;
    cudaMalloc(&d_grp_ref, hgrp_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_ref, hgrp_ref.data(), hgrp_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, &hgrp_tc, sizeof(hgrp_tc), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)hgrp_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_toks, d_wts, d_inter, d_acc_tc, L, I, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaFree(d_grp_ref);

    std::vector<float> ref((size_t)T * L), tc((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc_ref, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_acc_tc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (double)ref[i] * tc[i];
        na  += (double)ref[i] * ref[i];
        nb  += (double)tc[i] * tc[i];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    // Warmup + saturated benchmark (64 groups x 32 tokens, L=3072, I=1024)
    const int G_sat = 64, L_sat = 3072, I_sat = 1024;
    std::vector<uint8_t> hw1p_s(I_sat * L_sat / 2, 0x35), hw1s_s(I_sat * L_sat / 32, 127);
    std::vector<uint8_t> hw2p_s(L_sat * I_sat / 2, 0x35), hw2s_s(L_sat * I_sat / 32, 127);
    uint8_t *dw1p_s, *dw1s_s, *dw2p_s, *dw2s_s;
    __nv_bfloat16 *d_lat_s, *d_inter_s;
    float *d_acc_s, *d_wts_s;
    int32_t *d_toks_s;
    GpuExpertGroup *d_grp_tc_s, *d_grp_ref_s;
    cudaMalloc(&dw1p_s, hw1p_s.size()); cudaMalloc(&dw1s_s, hw1s_s.size());
    cudaMalloc(&dw2p_s, hw2p_s.size()); cudaMalloc(&dw2s_s, hw2s_s.size());
    cudaMalloc(&d_lat_s, (size_t)T * L_sat * 2);
    cudaMalloc(&d_inter_s, (size_t)G_sat * T * I_sat * 2);
    cudaMalloc(&d_acc_s, (size_t)T * L_sat * 4);
    cudaMalloc(&d_toks_s, (size_t)G_sat * T * 4);
    cudaMalloc(&d_wts_s, (size_t)G_sat * T * 4);
    std::vector<int32_t> h_toks_s(G_sat * T);
    for (int i = 0; i < G_sat * T; ++i) h_toks_s[i] = i % T;
    std::vector<float> h_wts_s(G_sat * T, 0.125f);
    cudaMemcpy(dw1p_s, hw1p_s.data(), hw1p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s_s, hw1s_s.data(), hw1s_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p_s, hw2p_s.data(), hw2p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s_s, hw2s_s.data(), hw2s_s.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_lat_s, 0x3C, (size_t)T * L_sat * 2);
    cudaMemcpy(d_toks_s, h_toks_s.data(), h_toks_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts_s, h_wts_s.data(), h_wts_s.size() * 4, cudaMemcpyHostToDevice);
    std::vector<GpuExpertGroup> v_tc_s, v_ref_s;
    for (int g = 0; g < G_sat; ++g) {
        v_tc_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T, T});
        for (int off = 0; off < T; off += 8)
            v_ref_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T + off, 8});
    }
    cudaMalloc(&d_grp_tc_s, v_tc_s.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref_s, v_ref_s.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_tc_s, v_tc_s.data(), v_tc_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref_s, v_ref_s.data(), v_ref_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    cudaEventRecord(ev1);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ref_ms = 0.0f, tc_ms = 0.0f;
    cudaEventElapsedTime(&ref_ms, ev0, ev1);
    cudaEventElapsedTime(&tc_ms, ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(dw1p_s); cudaFree(dw1s_s); cudaFree(dw2p_s); cudaFree(dw2s_s);
    cudaFree(d_lat_s); cudaFree(d_inter_s); cudaFree(d_acc_s); cudaFree(d_toks_s); cudaFree(d_wts_s);
    cudaFree(d_grp_tc_s); cudaFree(d_grp_ref_s);
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC (T=%d, L=%d, I=%d): cos=%.7f | 64x32-tok (L=3072,I=1024): ref=%.3fms tc=%.3fms (%.2fx)\n",
                T, L, I, cos_sim, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));

    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_ref); cudaFree(d_acc_tc);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grp);
    return cos_sim > 0.999;
}

static bool test_mmproj_gguf() {
    NcMmprojEncoder enc;
    std::vector<uint16_t> out;
    int toks = 0;
    std::string err;
    if (enc.encode_rgb(nullptr, 0, 0, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb should fail when unloaded\n");
        return false;
    }
    const char* mp = std::getenv("STRATA_TEST_MMPROJ");
    FILE* fp = (mp && mp[0]) ? std::fopen(mp, "rb") : nullptr;
    if (!fp) {
        std::printf("[PASS/CHECK] mmproj GGUF guard OK (STRATA_TEST_MMPROJ unset, skipped live encode)\n");
        return true;
    }
    std::fclose(fp);
    if (!enc.load(mp, 0, err)) {
        std::printf("[FAIL] mmproj load failed: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> rgb(56 * 56 * 3, 128);
    if (!enc.encode_rgb(rgb.data(), 56, 56, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb(56x56) failed: %s\n", err.c_str());
        return false;
    }
    bool pass = (toks == 5 && (int)out.size() == 5 * 3072);
    std::printf("[%s] mmproj GGUF Pixtral (56x56 -> %d vision tokens, dim=%d)\n",
                pass ? "PASS/CHECK" : "FAIL", toks, enc.config().projection_dim);
    return pass;
}

static bool test_dsa_indexer_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA TC: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }
    const int T = 256, kv_len = 32768, H = 4, D = 128, K = 2048;
    const int pos_start = kv_len - T;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq, *dw, *dk;
    float* d_sc;
    int32_t *d_top_ref, *d_top_tc;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
    cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (!sref.count(htc[(size_t)t * K + i])) mismatch++;
        }
    }

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    cudaEventRecord(e1);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ref_ms = 0, tc_ms = 0;
    cudaEventElapsedTime(&ref_ms, e0, e1);
    cudaEventElapsedTime(&tc_ms,  e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);

    bool pass = (mismatch <= T * 4);
    std::printf("[%s] DSA Indexer WMMA TC (T=%d, kv=%d, K=%d): mismatch=%d | ref=%.3fms tc=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", T, kv_len, K, mismatch, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));
    return pass;
}

static bool test_dense_bf16_prefill_cache() {
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] Dense BF16 Prefill Cache: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int M = 256, N = 3072, K = 3072;
    const size_t nsb = (size_t)N * (K / 256);
    std::vector<uint8_t> h_raw(nsb * 144, 0);
    for (size_t i = 0; i < nsb; ++i) {
        h_raw[i * 144 + 0] = 0x00; h_raw[i * 144 + 1] = 0x38; // d = 0.5
        h_raw[i * 144 + 4] = 0x11;
        h_raw[i * 144 + 16 + (i & 63)] = (uint8_t)(0x23 + (i & 15));
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_a((size_t)M * K);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));

    uint8_t* d_raw = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_deq = nullptr, *d_c_cache = nullptr, *d_scr = nullptr, *d_bf16 = nullptr;
    cudaMalloc(&d_raw, h_raw.size());
    cudaMalloc(&d_a, h_a.size() * 2);
    cudaMalloc(&d_c_deq, (size_t)M * N * 2);
    cudaMalloc(&d_c_cache, (size_t)M * N * 2);
    cudaMalloc(&d_scr, (size_t)N * K * 2);
    cudaMalloc(&d_bf16, (size_t)N * K * 2);
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight w;
    w.qtype = NcQuantType::Q4_K;
    w.raw = d_raw;
    w.N = N; w.K = K;

    nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    nc_cache_linear_bf16(w, d_bf16, nullptr);
    w.bf16 = d_bf16;
    nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_deq((size_t)M * N), h_cache((size_t)M * N);
    cudaMemcpy(h_deq.data(), d_c_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cache.data(), d_c_cache, h_cache.size() * 2, cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < h_deq.size(); ++i) if (h_deq[i] != h_cache[i]) diff++;

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    w.bf16 = nullptr;
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e1);
    w.bf16 = d_bf16;
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_deq = 0, ms_cache = 0;
    cudaEventElapsedTime(&ms_deq, e0, e1);
    cudaEventElapsedTime(&ms_cache, e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cublasDestroy(cublas);
    cudaFree(d_raw); cudaFree(d_a); cudaFree(d_c_deq); cudaFree(d_c_cache); cudaFree(d_scr); cudaFree(d_bf16);

    bool pass = (diff == 0);
    std::printf("[%s] Dense BF16 Prefill Cache (Q4_K M=%d N=%d K=%d): diff=%d | deq=%.3fms cached=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", M, N, K, diff, ms_deq / 20.0f, ms_cache / 20.0f, ms_deq / (ms_cache + 1e-6f));
    return pass;
}

// Default CPU expert pool size must come from the CPUs this process may use, not every online CPU (CPU only).
static bool test_auto_cpu_threads() {
    const int usable = nc_usable_cpu_count();
    const int auto_thr = nc_auto_cpu_threads();
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    bool ok = usable >= 1 && auto_thr >= 1 && auto_thr <= usable && (hc <= 0 || usable <= hc);
#if defined(__linux__)
    ok = ok && auto_thr <= std::max(1, usable - 3);
#endif
    CpuMxfp4Pool pool;   // num_threads = 0 -> auto
    ok = ok && pool.num_threads() == auto_thr;
    std::printf("[PASS/CHECK] Auto CPU threads: usable=%d of %d online -> pool=%d: %s\n",
                usable, hc, pool.num_threads(), ok ? "OK" : "FAIL");
    return ok;
}

// --peer-auto decision (no GPU needed): 2x RTX 3090, M.2 PCIe 4.0 x4 (~6.5 GB/s) vs Thunderbolt PCIe 3.0 x4 (~2.6 GB/s).
// MTP verify rollback (nc_rollback_copy): each descriptor gets exactly its history slot `accepted`, for aligned
// (uint4 path) and misaligned / odd-sized (byte path) buffers, every accepted index of a 6-slot history.
static bool test_rollback_copy() {
    const size_t sizes[4] = {4096, 1536, 1000, 786432};   // aligned, aligned, odd, the Nano SSM state
    const size_t offs[4]  = {0, 0, 3, 0};                  // the third one starts misaligned
    const int slots = 6;
    std::vector<uint8_t*> d_dst(4, nullptr), d_hist(4, nullptr);
    std::vector<NcRollbackDesc> descs(4);
    size_t max_b = 0;
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        ok = ok && cudaMalloc(&d_dst[i], sizes[i] + 16) == cudaSuccess && cudaMalloc(&d_hist[i], sizes[i] * slots + 16) == cudaSuccess;
        if (!ok) break;
        std::vector<uint8_t> h(sizes[i] * slots);
        for (size_t k = 0; k < h.size(); ++k) h[k] = (uint8_t)((k * 131u + (size_t)i * 17u) ^ (k >> 9));
        cudaMemcpy(d_hist[i] + offs[i], h.data(), h.size(), cudaMemcpyHostToDevice);
        cudaMemset(d_dst[i], 0xA5, sizes[i] + 16);
        descs[(size_t)i] = {d_dst[i] + offs[i], d_hist[i] + offs[i], (unsigned long long)sizes[i]};
        max_b = std::max(max_b, sizes[i]);
    }
    NcRollbackDesc* d_desc = nullptr;
    ok = ok && cudaMalloc(&d_desc, sizeof(NcRollbackDesc) * 4) == cudaSuccess &&
         cudaMemcpy(d_desc, descs.data(), sizeof(NcRollbackDesc) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    for (int acc = 0; ok && acc < slots; ++acc) {
        nc_rollback_copy(d_desc, 4, acc, max_b, 0);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        for (int i = 0; ok && i < 4; ++i) {
            std::vector<uint8_t> got(sizes[i] + 16), want(sizes[i]);
            cudaMemcpy(got.data(), d_dst[i], got.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(want.data(), d_hist[i] + offs[i] + (size_t)acc * sizes[i], sizes[i], cudaMemcpyDeviceToHost);
            ok = std::equal(want.begin(), want.end(), got.begin() + (ptrdiff_t)offs[i]);
            for (size_t k = 0; ok && k < offs[i]; ++k) ok = got[k] == 0xA5;                       // nothing before
            for (size_t k = offs[i] + sizes[i]; ok && k < got.size(); ++k) ok = got[k] == 0xA5;   // nothing after
        }
    }
    for (int i = 0; i < 4; ++i) { if (d_dst[i]) cudaFree(d_dst[i]); if (d_hist[i]) cudaFree(d_hist[i]); }
    if (d_desc) cudaFree(d_desc);
    std::printf("[PASS/CHECK] MTP rollback copy kernel (4 descriptors incl. misaligned/odd size, accepted 0..5): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

// MTP / --lookup drafts must fit one verify chunk (drafts + 1 <= max_chunk); --chunk 1 means plain decode.
static bool test_max_verify_drafts() {
    const int cases[][3] = {   // requested, max_chunk, expected
        {3, 1, 0}, {5, 1, 0}, {3, 2, 1}, {3, 3, 2}, {3, 4, 3}, {5, 4, 3},
        {2, 256, 2}, {5, 256, 5}, {0, 256, 0}, {-1, 4, 0}, {3, 0, 0}};
    bool ok = true;
    for (const auto& c : cases) ok = ok && nc_max_verify_drafts(c[0], c[1]) == c[2];
    std::printf("[PASS/CHECK] MTP / lookup drafts clamped to one verify chunk (11 cases incl. --chunk 1): %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_peer_link_decision() {
    auto link = [](double gbs, double us, size_t mem = 24ull << 30, int sm = 86) {
        NcHostLink l; l.ok = true; l.h2d_gbs = gbs; l.d2h_small_us = us; l.total_mem = mem; l.sm_version = sm; return l;
    };
    const NcHostLink m2 = link(6.5, 18.0), tb = link(2.6, 30.0);
    bool ok = true;
    ok = ok && nc_peer_link_better(tb, m2);                        // eGPU primary, M.2 peer: swap
    ok = ok && !nc_peer_link_better(m2, tb);                       // already right
    ok = ok && !nc_peer_link_better(m2, m2);                       // equal links: keep
    ok = ok && nc_peer_link_better(link(4.0, 20.0), link(5.6, 22.0));    // exactly 1.4x bandwidth, exactly 1.1x latency
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(5.59, 20.0));  // just under 1.4x
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(8.0, 22.1));   // faster but latency over 1.1x
    NcHostLink bad = m2; bad.ok = false;
    ok = ok && !nc_peer_link_better(tb, bad) && !nc_peer_link_better(bad, m2);
    ok = ok && !nc_peer_link_better(tb, link(0.0, 18.0)) && !nc_peer_link_better(tb, link(std::nan(""), 18.0));
    ok = ok && nc_peer_swap_safe(tb, m2);                          // same SM and VRAM
    ok = ok && nc_peer_swap_safe(link(2.6, 30.0, 24ull << 30), link(6.5, 18.0, 23ull << 30));   // within 5%
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30), link(6.5, 18.0, 24ull << 30));  // VRAM differs
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30, 120), link(6.5, 18.0, 16ull << 30, 89));   // SM differs
    std::printf("[PASS/CHECK] --peer-auto link decision (better / keep / thresholds / invalid / swap guard): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

static bool test_dsa_kv_quant_parity() {
    if (nc_kv_row_bytes(256, NcKvType::BF16) != 512 ||
        nc_kv_row_bytes(256, NcKvType::Q8_0) != 272 ||
        nc_kv_row_bytes(256, NcKvType::Q4_0) != 144) {
        std::printf("[FAIL] nc_kv_row_bytes mismatch\n");
        return false;
    }

    const int kv_len = 640;
    const int n_heads = 16;
    const int head_dim = 256;
    const int topk = 256;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };

    std::vector<uint16_t> h_k((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_v((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim);
    for (auto& x : h_k) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_q) x = f32_to_bf16_u16(dist(rng));
    // Give 16 keys (even indices, present in sparse_idx) realistic alignment with the 16 Q heads
    for (int h = 0; h < n_heads; ++h) {
        int t_sig = ((h * 19) % (kv_len / 2)) * 2;
        for (int d = 0; d < head_dim; ++d) {
            float kv = bf16_u16_to_f32(h_k[(size_t)t_sig * head_dim + d]) + 0.8f * bf16_u16_to_f32(h_q[(size_t)h * head_dim + d]);
            h_k[(size_t)t_sig * head_dim + d] = f32_to_bf16_u16(kv);
        }
    }

    std::vector<int32_t> h_sparse(topk);
    for (int i = 0; i < topk; ++i) h_sparse[i] = (i * 2) % kv_len;

    void *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_sp = nullptr;
    void *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    void *d_k_q8 = nullptr, *d_v_q8 = nullptr;
    void *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    void *d_o_bf16 = nullptr, *d_o_q8 = nullptr, *d_o_q4 = nullptr;
    void *d_split_o = nullptr, *d_split_ml = nullptr;

    cudaMalloc(&d_k_in, h_k.size() * 2);
    cudaMalloc(&d_v_in, h_v.size() * 2);
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t));
    cudaMalloc(&d_k_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_v_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_k_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_v_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_k_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_v_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_o_bf16, h_q.size() * 2);
    cudaMalloc(&d_o_q8, h_q.size() * 2);
    cudaMalloc(&d_o_q4, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)n_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)n_heads * 32 * 2 * sizeof(float));

    cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Append in two chunks (600 + 40) to exercise pos_start > 0
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_bf16, d_v_bf16, 0, 600, head_dim, 0, NcKvType::BF16);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_bf16, d_v_bf16, 600, 40, head_dim, 0, NcKvType::BF16);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q8, d_v_q8, 0, 600, head_dim, 0, NcKvType::Q8_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q8, d_v_q8, 600, 40, head_dim, 0, NcKvType::Q8_0);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q4, d_v_q4, 0, 600, head_dim, 0, NcKvType::Q4_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q4, d_v_q4, 600, 40, head_dim, 0, NcKvType::Q4_0);

    auto run_and_cos = [&](const int32_t* sp, double& cos_q8, double& cos_q4) {
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_bf16, d_v_bf16, sp, topk, (__nv_bfloat16*)d_o_bf16, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::BF16);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q8,   d_v_q8,   sp, topk, (__nv_bfloat16*)d_o_q8,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q8_0);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q4,   d_v_q4,   sp, topk, (__nv_bfloat16*)d_o_q4,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q4_0);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o_b(h_q.size()), o_8(h_q.size()), o_4(h_q.size());
        cudaMemcpy(o_b.data(), d_o_bf16, h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_8.data(), d_o_q8,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_4.data(), d_o_q4,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        auto calc_cos = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        };
        cos_q8 = calc_cos(o_b, o_8);
        cos_q4 = calc_cos(o_b, o_4);
    };

    double c8_dense = 0.0, c4_dense = 0.0, c8_sp = 0.0, c4_sp = 0.0;
    run_and_cos(nullptr, c8_dense, c4_dense);
    run_and_cos((const int32_t*)d_sp, c8_sp, c4_sp);

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_k_bf16); cudaFree(d_v_bf16);
    cudaFree(d_k_q8); cudaFree(d_v_q8);
    cudaFree(d_k_q4); cudaFree(d_v_q4);
    cudaFree(d_o_bf16); cudaFree(d_o_q8); cudaFree(d_o_q4);
    cudaFree(d_split_o); cudaFree(d_split_ml);

    bool pass = (c8_dense > 0.9995 && c4_dense > 0.985 && c8_sp > 0.9995 && c4_sp > 0.985);
    std::printf("[%s] DSA KV quant parity (dense: Q8_0 cos=%.6f, Q4_0 cos=%.6f | sparse: Q8_0 cos=%.6f, Q4_0 cos=%.6f)\n",
                pass ? "PASS/CHECK" : "FAIL", c8_dense, c4_dense, c8_sp, c4_sp);
    return pass;
}

// MTP speculative sampling (nc_sampling.hpp) must emit tokens distributed exactly as plain sampling with the same
// temperature / top_p / min_p / top_k. CPU only, fixed seeds.
static double ut_total_variation(const std::vector<double>& p, const std::vector<long>& cnt, long n) {
    double tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) tv += std::fabs((double)cnt[i] / (double)n - p[i]);
    return 0.5 * tv;
}

static bool test_mtp_spec_sampling_single_step() {
    const int V = 64;
    const long N = 400000;
    const NcSamplingParams cfgs[4] = {{1.0f, 1.0f, 0.005f, 0}, {0.7f, 0.9f, 0.0f, 20},
                                      {1.3f, 0.95f, 0.05f, 0}, {1.0f, 1.0f, 0.0f, 0}};
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    bool ok = true;
    int cases = 0;
    double worst_tv = 0.0, worst_tv_plain = 0.0, worst_acc_err = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> lg((size_t)V);
        for (auto& x : lg) x = nd(rng);
        for (const auto& sp : cfgs) {
            NcSamplingDist d;
            nc_sampling_dist(lg.data(), V, sp, d);
            std::vector<double> p((size_t)V, 0.0);
            for (size_t i = 0; i < d.ids.size(); ++i) p[(size_t)d.ids[i]] = d.w[i] / d.total;
            int outside = -1;   // a token the filters removed: must always be rejected
            for (int t = 0; t < V && outside < 0; ++t) if (p[(size_t)t] == 0.0) outside = t;
            const int drafts[3] = {d.ids[0], d.ids[d.ids.size() / 2], outside};
            for (int draft : drafts) {
                if (draft < 0) continue;
                std::vector<long> cnt((size_t)V, 0), cnt_plain((size_t)V, 0);
                long acc = 0;
                for (long n = 0; n < N; ++n) {
                    bool a = false;
                    cnt[(size_t)nc_spec_accept_or_resample(d, draft, rng, a)]++;
                    acc += a;
                    cnt_plain[(size_t)nc_sample_dist(d, rng)]++;
                }
                long leaked = 0;
                for (int t = 0; t < V; ++t) if (p[(size_t)t] == 0.0) leaked += cnt[(size_t)t];
                const double tv = ut_total_variation(p, cnt, N);
                const double tv_plain = ut_total_variation(p, cnt_plain, N);
                const double acc_err = std::fabs((double)acc / (double)N - p[(size_t)draft]);
                worst_tv = std::max(worst_tv, tv);
                worst_tv_plain = std::max(worst_tv_plain, tv_plain);
                worst_acc_err = std::max(worst_acc_err, acc_err);
                if (!(tv < 0.006) || leaked != 0 || !(acc_err < 0.004)) ok = false;
                ++cases;
            }
        }
    }
    std::printf("[PASS/CHECK] MTP speculative sampling, one step (%d cases x %ld draws): max TV %.5f (plain sampling %.5f), "
                "max |accept rate - p(draft)| %.5f: %s\n", cases, N, worst_tv, worst_tv_plain, worst_acc_err, ok ? "OK" : "FAIL");
    return ok;
}

// Whole draft chains through nc_spec_verify_drafts on a toy model: the joint distribution of the first three emitted
// tokens must equal the product of the target conditionals, whatever the draft depth.
static bool test_mtp_spec_sampling_chain() {
    const int V = 8, L = 3;
    const long N = 1000000;
    const NcSamplingParams sp{0.8f, 0.95f, 0.02f, 0};
    auto mix = [](uint64_t x) {   // splitmix64 finalizer
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    auto ctx_hash = [&](const std::vector<int>& ctx) {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (int t : ctx) h = mix(h ^ (uint64_t)(t + 1));
        return h;
    };
    auto toy_logits = [&](const std::vector<int>& ctx, std::vector<float>& out) {   // logits in [-3, 3)
        uint64_t h = ctx_hash(ctx);
        out.resize((size_t)V);
        for (auto& x : out) { h = mix(h); x = (float)((double)(h >> 11) * 0x1.0p-53 * 6.0 - 3.0); }
    };
    auto toy_draft = [&](const std::vector<int>& ctx) {   // deterministic drafter: usually the argmax, sometimes not
        std::vector<float> lg;
        toy_logits(ctx, lg);
        const uint64_t h = ctx_hash(ctx) >> 7;
        return (h % 3 == 0) ? (int)((h >> 3) % V) : nc_argmax_logits(lg.data(), V);
    };
    std::vector<double> p_ref((size_t)V * V * V, 0.0);
    {
        std::vector<float> lg;
        NcSamplingDist d0, d1, d2;
        toy_logits({}, lg);
        nc_sampling_dist(lg.data(), V, sp, d0);
        for (size_t a = 0; a < d0.ids.size(); ++a) {
            toy_logits({d0.ids[a]}, lg);
            nc_sampling_dist(lg.data(), V, sp, d1);
            for (size_t b = 0; b < d1.ids.size(); ++b) {
                toy_logits({d0.ids[a], d1.ids[b]}, lg);
                nc_sampling_dist(lg.data(), V, sp, d2);
                for (size_t c = 0; c < d2.ids.size(); ++c) {
                    p_ref[((size_t)d0.ids[a] * V + (size_t)d1.ids[b]) * V + (size_t)d2.ids[c]] =
                        (d0.w[a] / d0.total) * (d1.w[b] / d1.total) * (d2.w[c] / d2.total);
                }
            }
        }
    }
    bool ok = true;
    std::mt19937_64 rng(777);
    for (int depth = 0; depth <= 3; ++depth) {   // depth 0: no drafts, i.e. plain sampling (the control)
        std::vector<long> cnt(p_ref.size(), 0);
        long drafted = 0, accepted = 0;
        bool depth_ok = true;
        std::vector<int> out, drafts, step, ctx;
        std::vector<std::vector<float>> rows;
        for (long n = 0; n < N; ++n) {
            out.clear();
            while ((int)out.size() < L) {
                drafts.clear();
                ctx = out;
                for (int k = 0; k < depth; ++k) { drafts.push_back(toy_draft(ctx)); ctx.push_back(drafts.back()); }
                rows.assign((size_t)depth + 1, {});
                auto target = [&](int i) -> const float* {
                    std::vector<int> c = out;
                    c.insert(c.end(), drafts.begin(), drafts.begin() + i);
                    toy_logits(c, rows[(size_t)i]);
                    return rows[(size_t)i].data();
                };
                step.clear();
                const int acc = nc_spec_verify_drafts(drafts, V, sp, target, rng, step);
                if (acc < 0 || (int)step.size() != acc + 1) { depth_ok = false; break; }
                drafted += depth;
                accepted += acc;
                out.insert(out.end(), step.begin(), step.end());
            }
            if (!depth_ok) break;
            cnt[((size_t)out[0] * V + (size_t)out[1]) * V + (size_t)out[2]]++;
        }
        long leaked = 0;
        for (size_t i = 0; i < p_ref.size(); ++i) if (p_ref[i] == 0.0) leaked += cnt[i];
        const double tv = ut_total_variation(p_ref, cnt, N);
        depth_ok = depth_ok && tv < 0.01 && leaked == 0;
        ok &= depth_ok;
        std::printf("[PASS/CHECK] MTP speculative sampling, draft chains depth %d (%ld x %d tokens): TV %.5f over %zu "
                    "outcomes, accept %.1f%%: %s\n", depth, N, L, tv, p_ref.size(),
                    100.0 * (double)accepted / (double)std::max(1L, drafted), depth_ok ? "OK" : "FAIL");
    }
    return ok;
}

static bool test_tekken_consecutive_turns() {
    using Msg = TekkenTokenizer::ChatMessage;
    using TC  = TekkenTokenizer::ToolCall;
    std::vector<Msg> in = {
        {"system", "sys", "", {}},
        {"user", "x", "", {}},
        {"user", "y", "", {}},
        {"user", "", "", {}},
        {"assistant", "a", "think1", {}},
        {"assistant", "b", "", {TC{"f", "{}"}}},
        {"tool", "res1", "", {}},
        {"tool", "res2", "", {}},
    };
    auto out = TekkenTokenizer::normalize_v15_messages(in);
    bool pass = (out.size() == 4) &&
                (out[0].role == "user" && out[0].content == "x\n\ny") &&
                (out[1].role == "assistant" && out[1].content == "a\n\nb" &&
                 out[1].reasoning_content == "think1" && out[1].tool_calls.size() == 1 &&
                 out[1].tool_calls[0].name == "f") &&
                (out[2].role == "tool" && out[2].content == "res1") &&
                (out[3].role == "tool" && out[3].content == "res2");
    std::printf("[%s] Tekken v15 consecutive user/assistant normalization (8->4 turns)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_tekken_available_tools_placement() {
    using Msg = TekkenTokenizer::ChatMessage;
    TekkenTokenizer tok;
    const std::string tools_json = "[{\"type\":\"function\"}]";
    auto idx_of = [](const std::vector<int>& v, int id) -> ptrdiff_t {
        auto it = std::find(v.begin(), v.end(), id);
        return it == v.end() ? -1 : (it - v.begin());
    };

    // 1. System + tools: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]...
    std::vector<Msg> both = {
        {"system", "Be brief", "", {}},
        {"user", "Hi", "", {}},
    };
    auto ids_both = tok.encode_chat_v15_messages(both, "low", tools_json);
    const ptrdiff_t p_sys = idx_of(ids_both, TekkenTokenizer::ID_SYS);
    const ptrdiff_t p_sys_end = idx_of(ids_both, TekkenTokenizer::ID_SYS_END);
    const ptrdiff_t p_tools = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS);
    const ptrdiff_t p_tools_end = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS_END);
    const ptrdiff_t p_settings = idx_of(ids_both, TekkenTokenizer::ID_SETTINGS);
    bool pass = (p_sys == 1) && (p_sys_end > p_sys) &&
                (p_tools == p_sys_end + 1) && (p_tools_end > p_tools) &&
                (p_settings == p_tools_end + 1);

    // 2. Tools without system: no [SYSTEM_PROMPT] wrapper, [AVAILABLE_TOOLS] directly after BOS
    std::vector<Msg> tools_only = {{"user", "Hi", "", {}}};
    auto ids_only = tok.encode_chat_v15_messages(tools_only, "low", tools_json);
    pass &= (idx_of(ids_only, TekkenTokenizer::ID_SYS) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SYS_END) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS) == 1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SETTINGS) == idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS_END) + 1);

    std::printf("[%s] Tekken v15 [AVAILABLE_TOOLS] placed after [/SYSTEM_PROMPT] before [MODEL_SETTINGS]\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_f32_to_bf16_cpu() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    const size_t N = 1029; // non-multiple of 8 to test scalar tail too
    std::vector<float> src(N);
    for (size_t i = 0; i < N; ++i) src[i] = dist(rng);
    // Inject edge cases: 0, -0, ties, inf, -inf, NaN
    src[0] = 0.0f;
    src[1] = -0.0f;
    uint32_t tie_even = 0x3F808000u; std::memcpy(&src[2], &tie_even, 4);
    uint32_t tie_odd  = 0x3F818000u; std::memcpy(&src[3], &tie_odd, 4);
    src[4] = std::numeric_limits<float>::infinity();
    src[5] = -std::numeric_limits<float>::infinity();
    src[6] = std::numeric_limits<float>::quiet_NaN();

    std::vector<uint16_t> dst(N, 0);
    nc_f32_to_bf16_cpu(src.data(), dst.data(), N);
    int bad = 0;
    for (size_t i = 0; i < N; ++i) {
        uint32_t u = 0; std::memcpy(&u, &src[i], 4);
        uint16_t ref = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                       ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                       : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        if (dst[i] != ref) ++bad;
    }
    bool pass = (bad == 0);
    std::printf("[%s] AVX2 f32->bf16 CPU staging parity (N=%zu): bad=%d\n",
                pass ? "PASS/CHECK" : "FAIL", N, bad);
    return pass;
}

static bool test_prefill_bf16_f16_linear() {
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(202612);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K), h_w_bf16(N * K), h_w_f16(N * K);
    std::vector<float> ref_bf16(M * N, 0.0f), ref_f16(M * N, 0.0f);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));
    for (int i = 0; i < N * K; ++i) {
        float v = nd(rng);
        h_w_bf16[i] = f32_to_bf16(v);
        h_w_f16[i] = ut_f32_to_f16(v);
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double sb = 0.0, sf = 0.0;
            for (int k = 0; k < K; ++k) {
                double a = bf16_to_f32(h_a[m * K + k]);
                sb += a * bf16_to_f32(h_w_bf16[n * K + k]);
                sf += a * nc_dq::fp16_to_f32(h_w_f16[n * K + k]);
            }
            ref_bf16[m * N + n] = (float)sb;
            ref_f16[m * N + n]  = (float)sf;
        }
    }

    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    const size_t scr_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    __nv_bfloat16 *da = nullptr, *dw_bf16 = nullptr, *dc_bf16 = nullptr, *dscr = nullptr;
    uint8_t* dw_f16 = nullptr;
    float* dc_f32 = nullptr;
    cudaMalloc(&da, M * K * 2);
    cudaMalloc(&dw_bf16, N * K * 2);
    cudaMalloc(&dw_f16, N * K * 2);
    cudaMalloc(&dc_bf16, M * N * 2);
    cudaMalloc(&dc_f32, M * N * 4);
    cudaMalloc(&dscr, scr_elems * 2);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_bf16, h_w_bf16.data(), N * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_f16, h_w_f16.data(), N * K * 2, cudaMemcpyHostToDevice);

    auto cos_f32 = [&](const std::vector<float>& ref) -> double {
        std::vector<float> got(M * N);
        cudaMemcpy(got.data(), dc_f32, M * N * 4, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { d += got[i] * ref[i]; na += got[i] * got[i]; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };
    auto cos_bf16 = [&](const std::vector<float>& ref) -> double {
        std::vector<uint16_t> got(M * N);
        cudaMemcpy(got.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { float v = bf16_to_f32(got[i]); d += v * ref[i]; na += v * v; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };

    NcLinearWeight wb{}; wb.qtype = NcQuantType::BF16; wb.bf16 = dw_bf16; wb.N = N; wb.K = K;
    nc_linear(handle, da, wb, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wb, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cb_b = cos_bf16(ref_bf16), cb_f = cos_f32(ref_bf16);

    NcLinearWeight wf{}; wf.qtype = NcQuantType::F16; wf.raw = dw_f16; wf.N = N; wf.K = K;
    nc_linear(handle, da, wf, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wf, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cf_b = cos_bf16(ref_f16), cf_f = cos_f32(ref_f16);

    cudaFree(da); cudaFree(dw_bf16); cudaFree(dw_f16); cudaFree(dc_bf16); cudaFree(dc_f32); cudaFree(dscr);
    cublasDestroy(handle);
    bool pass = (cb_b > 0.9999) && (cb_f > 0.99999) && (cf_b > 0.9999) && (cf_f > 0.99999);
    std::printf("[%s] Prefill Linear BF16/F16 (M=%d): BF16(bf16=%.7f f32=%.7f) F16(bf16=%.7f f32=%.7f)\n",
                pass ? "PASS/CHECK" : "FAIL", M, cb_b, cb_f, cf_b, cf_f);
    return pass;
}

static bool test_http_json_escape_utf8() {
    // Valid ASCII, 2-byte (é), 3-byte (€), 4-byte (😀), plus invalid/truncated bytes (0x9c, 0xc5)
    std::string raw = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 ";
    raw.push_back((char)0x9C);
    raw.push_back((char)0xC5);
    std::string esc = http_detail::json_escape(raw);
    std::string expected = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \xEF\xBF\xBD\xEF\xBF\xBD";
    bool pass = (esc == expected);
    std::printf("[%s] HTTP json_escape UTF-8 sanitization (valid + 0x9c/0xc5)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_gdp_wy_prefill_parity() {
    const int H = 24, dk = 128, dv = 64, hh = 3;
    const float decay_lb = -0.35f;
    bool ok = true;

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    const size_t ws_bytes = nc_gdp_wy_workspace_bytes(128, H);
    void* d_ws = nullptr;
    cudaMalloc(&d_ws, ws_bytes);

    for (int mode = 0; mode < 2; ++mode) {
        const bool is_gguf = (mode == 1);
        const int T = (mode == 0) ? 96 : 77; // test both exact multiple of 32 and partial tail chunk
        std::mt19937 rng(77700 + mode);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        auto rand_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
            return v;
        };
        auto hq   = rand_bf16((size_t)T * H * dk);
        auto hk   = rand_bf16((size_t)T * H * hh * dk);
        auto hv   = rand_bf16((size_t)T * H * hh * dv);
        auto hdec = rand_bf16((size_t)T * H);
        auto hbet = rand_bf16((size_t)T * H * hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) {
            float alog = -0.6f + 0.08f * h;
            hA[h]  = is_gguf ? -std::exp(alog) : alog;
            hdt[h] = -0.8f + 0.04f * h;
        }
        for (auto& x : hssm0) x = nd(rng) * 0.25f;

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *do_ref, *do_wy;
        float *dA, *ddt, *ds_ref, *ds_wy;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2);
        cudaMalloc(&do_ref, (size_t)T * H * dv * 2); cudaMalloc(&do_wy, (size_t)T * H * dv * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds_ref, hssm0.size() * 4); cudaMalloc(&ds_wy, hssm0.size() * 4);

        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_ref, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_wy,  hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, ds_ref, do_ref,
                          T, H, dk, dv, hh, decay_lb, nullptr, nullptr, is_gguf, is_gguf);
        bool ran = nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, dq, dkp, dvp, ddec, dbet,
                                     dA, ddt, ds_wy, do_wy, T, H, decay_lb, nullptr, is_gguf, is_gguf);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref((size_t)T * H * dv), ho_wy((size_t)T * H * dv);
        std::vector<float> hs_ref(hssm0.size()), hs_wy(hssm0.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_wy.data(),  do_wy,  ho_wy.size() * 2,  cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_ref.data(), ds_ref, hs_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_wy.data(),  ds_wy,  hs_wy.size() * 4,  cudaMemcpyDeviceToHost);

        double o_dot = 0, o_na = 0, o_nb = 0, o_max = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_wy[i]);
            o_dot += a * b; o_na += a * a; o_nb += b * b;
            o_max = std::max(o_max, std::abs(a - b));
        }
        double o_cos = o_dot / (std::sqrt(o_na * o_nb) + 1e-12);

        double s_dot = 0, s_na = 0, s_nb = 0, s_max = 0;
        for (size_t i = 0; i < hs_ref.size(); ++i) {
            double a = hs_ref[i], b = hs_wy[i];
            s_dot += a * b; s_na += a * a; s_nb += b * b;
            s_max = std::max(s_max, std::abs(a - b));
        }
        double s_cos = s_dot / (std::sqrt(s_na * s_nb) + 1e-12);
        bool pass = ran && o_cos > 0.99999 && s_cos > 0.99999 && o_max < 2e-2 && s_max < 2e-3;
        std::printf("[%s] GDP WY Chunked Prefill (%s, T=%d): out_cos=%.7f max=%.5f | ssm_cos=%.7f max=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", is_gguf ? "GGUF" : "ST", T, o_cos, o_max, s_cos, s_max);
        ok &= pass;

        if (mode == 0) {
            // Timing check on T=256 (standard prefill chunk)
            const int Tb = 256;
            __nv_bfloat16 *bq, *bk, *bv, *bdec, *bbet, *bo;
            cudaMalloc(&bq, (size_t)Tb * H * dk * 2);
            cudaMalloc(&bk, (size_t)Tb * H * hh * dk * 2);
            cudaMalloc(&bv, (size_t)Tb * H * hh * dv * 2);
            cudaMalloc(&bdec, (size_t)Tb * H * 2);
            cudaMalloc(&bbet, (size_t)Tb * H * hh * 2);
            cudaMalloc(&bo, (size_t)Tb * H * dv * 2);
            cudaMemset(bq, 0x3C, (size_t)Tb * H * dk * 2);
            cudaMemset(bk, 0x3C, (size_t)Tb * H * hh * dk * 2);
            cudaMemset(bv, 0x3C, (size_t)Tb * H * hh * dv * 2);
            cudaMemset(bdec, 0, (size_t)Tb * H * 2);
            cudaMemset(bbet, 0, (size_t)Tb * H * hh * 2);
            nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaDeviceSynchronize();
            cudaEvent_t e0, e1, e2;
            cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
            cudaEventRecord(e0);
            for (int it = 0; it < 5; ++it)
                nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            cudaEventRecord(e1);
            for (int it = 0; it < 5; ++it)
                nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaEventRecord(e2);
            cudaEventSynchronize(e2);
            float ms_ref = 0.0f, ms_wy = 0.0f;
            cudaEventElapsedTime(&ms_ref, e0, e1);
            cudaEventElapsedTime(&ms_wy,  e1, e2);
            std::printf("[BENCH] GDP Prefill (T=%d, H=%d): seq=%.3fms wy=%.3fms (%.2fx)\n",
                        Tb, H, ms_ref * 0.2f, ms_wy * 0.2f, ms_ref / (ms_wy + 1e-6f));
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
            cudaFree(bq); cudaFree(bk); cudaFree(bv); cudaFree(bdec); cudaFree(bbet); cudaFree(bo);
        }

        cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet);
        cudaFree(do_ref); cudaFree(do_wy); cudaFree(dA); cudaFree(ddt); cudaFree(ds_ref); cudaFree(ds_wy);
    }

    cudaFree(d_ws);
    cublasDestroy(cublas);
    return ok;
}

static bool test_mqa_tiled_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] MQA Tiled MMA TC Prefill: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }

    bool ok = true;
    const int D = 256, topk = 2048;
    struct Case { int T; int pos_start; int H; bool sparse; const char* tag; };
    const Case cases[] = {
        {64,  2048, 16, false, "dense-H16"},
        {64,  1024, 32, false, "dense-H32"},
        {64,  4096, 16, true,  "sparse-H16"},
    };
    for (const auto& tc : cases) {
        const int kv_len = tc.pos_start + tc.T;
        std::mt19937 rng(88800 + tc.H + (tc.sparse ? 100 : 0));
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<uint16_t> hq((size_t)tc.T * tc.H * D);
        std::vector<uint16_t> hk((size_t)kv_len * D);
        std::vector<uint16_t> hv((size_t)kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> hsp;
        if (tc.sparse) {
            hsp.resize((size_t)tc.T * topk);
            for (int t = 0; t < tc.T; ++t) {
                const int max_p = tc.pos_start + t;
                for (int i = 0; i < topk; ++i) {
                    hsp[(size_t)t * topk + i] = (i * 2) % (max_p + 1);
                }
            }
        }

        __nv_bfloat16 *dq, *dk, *dv, *do_ref, *do_tc;
        int32_t* dsp = nullptr;
        float *dso, *dsml;
        cudaMalloc(&dq, hq.size() * 2);
        cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2);
        cudaMalloc(&do_ref, hq.size() * 2);
        cudaMalloc(&do_tc,  hq.size() * 2);
        cudaMalloc(&dso, (size_t)tc.H * 32 * D * 4);
        cudaMalloc(&dsml, (size_t)tc.H * 32 * 2 * 4);
        if (tc.sparse) {
            cudaMalloc(&dsp, hsp.size() * 4);
            cudaMemcpy(dsp, hsp.data(), hsp.size() * 4, cudaMemcpyHostToDevice);
        }
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref(hq.size()), ho_tc(hq.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_tc.data(),  do_tc,  ho_tc.size() * 2,  cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_d = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_tc[i]);
            dot += a * b; na += a * a; nb += b * b;
            max_d = std::max(max_d, std::abs(a - b));
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        cudaEventRecord(e1);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_tc = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_tc,  e1, e2);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);

        bool pass = (cos_s > 0.99999 && max_d < 2e-2);
        std::printf("[%s] MQA Tiled MMA TC (%s, T=%d, kv=%d): cos=%.7f max=%.5f | ref=%.3fms tc=%.3fms (%.2fx)\n",
                    pass ? "PASS/CHECK" : "FAIL", tc.tag, tc.T, kv_len, cos_s, max_d,
                    ms_ref * 0.2f, ms_tc * 0.2f, ms_ref / (ms_tc + 1e-6f));
        ok &= pass;

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_ref); cudaFree(do_tc);
        cudaFree(dso); cudaFree(dsml);
        if (dsp) cudaFree(dsp);
    }
    return ok;
}

static bool test_gdp_warp_fast_paths() {
    bool ok = true;
    /* 1. nc_gdp_recurrence with ssm_hist != nullptr (MTP rollback snapshots) + hh_outer + prebaked A */
    {
        const int T = 4, H = 24, dk = 128, dv = 64, n_hh = 3;
        const float decay_lb = -20.0f;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        auto mk_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(dist(rng));
            return v;
        };
        auto hq = mk_bf16((size_t)T * H * dk);
        auto hk = mk_bf16((size_t)T * H * n_hh * dk);
        auto hv = mk_bf16((size_t)T * H * n_hh * dv);
        auto hdec = mk_bf16((size_t)T * H);
        auto hbet = mk_bf16((size_t)T * H * n_hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { hA[h] = -std::exp(dist(rng)); hdt[h] = dist(rng); }
        for (auto& x : hssm0) x = dist(rng) * 0.25f;

        std::vector<float> ref_s = hssm0;
        std::vector<float> ref_hist((size_t)T * H * dv * dk, 0.0f);
        std::vector<float> ref_o((size_t)T * H * dv, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float d_in = bf16_to_f32(hdec[(size_t)t * H + h]) + hdt[h];
                float sp = (d_in <= 20.0f) ? std::log1p(std::exp(d_in)) : d_in;
                float dec_f = std::exp(std::max(hA[h] * sp, decay_lb));
                float* S = ref_s.data() + (size_t)h * dv * dk;
                for (int i = 0; i < dv * dk; ++i) S[i] *= dec_f;
                for (int hh = 0; hh < n_hh; ++hh) {
                    size_t kh = ((size_t)t * n_hh + hh) * H + h;
                    double ksq = 0.0;
                    std::vector<double> kf(dk);
                    for (int i = 0; i < dk; ++i) { kf[i] = bf16_to_f32(hk[kh * dk + i]); ksq += kf[i] * kf[i]; }
                    double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                    for (int i = 0; i < dk; ++i) kf[i] *= kinv;
                    double bet = 1.0 / (1.0 + std::exp(-(double)bf16_to_f32(hbet[kh])));
                    for (int r = 0; r < dv; ++r) {
                        double kv = 0.0;
                        for (int i = 0; i < dk; ++i) kv += (double)S[(size_t)r * dk + i] * kf[i];
                        double delta = ((double)bf16_to_f32(hv[kh * dv + r]) - kv) * bet;
                        for (int i = 0; i < dk; ++i) S[(size_t)r * dk + i] = (float)((double)S[(size_t)r * dk + i] + delta * kf[i]);
                    }
                }
                double qsq = 0.0;
                std::vector<double> qf(dk);
                for (int i = 0; i < dk; ++i) { qf[i] = bf16_to_f32(hq[((size_t)t * H + h) * dk + i]); qsq += qf[i] * qf[i]; }
                double qinv = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt((double)dk));
                for (int i = 0; i < dk; ++i) qf[i] *= qinv;
                for (int r = 0; r < dv; ++r) {
                    double acc = 0.0;
                    for (int i = 0; i < dk; ++i) acc += (double)S[(size_t)r * dk + i] * qf[i];
                    ref_o[((size_t)t * H + h) * dv + r] = (float)acc;
                }
                std::memcpy(ref_hist.data() + ((size_t)t * H + h) * dv * dk, S, (size_t)dv * dk * sizeof(float));
            }
        }

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
        float *dA, *ddt, *dssm, *dhist;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_o.size() * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&dssm, hssm0.size() * 4); cudaMalloc(&dhist, ref_hist.size() * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dssm, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout,
                          T, H, dk, dv, n_hh, decay_lb, nullptr, dhist, true, true);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(ref_o.size());
        std::vector<float> gs(ref_s.size()), gh(ref_hist.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(gs.data(), dssm, gs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gh.data(), dhist, gh.size() * 4, cudaMemcpyDeviceToHost);
        double max_o = 0.0, max_s = 0.0, max_h = 0.0;
        for (size_t i = 0; i < go.size(); ++i)
            max_o = std::max(max_o, (double)std::abs(bf16_to_f32(go[i]) - bf16_to_f32(f32_to_bf16(ref_o[i]))));
        for (size_t i = 0; i < gs.size(); ++i) max_s = std::max(max_s, (double)std::abs(gs[i] - ref_s[i]));
        for (size_t i = 0; i < gh.size(); ++i) max_h = std::max(max_h, (double)std::abs(gh[i] - ref_hist[i]));
        bool pass = (max_o <= 1e-2 && max_s < 1e-4 && max_h < 1e-4);
        std::printf("[%s] GDP warp128x8 MTP+ssm_hist+hh_outer (T=4, H=24): max_o=%.6f max_s=%.2e max_hist=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_o, max_s, max_h);
        ok &= pass;
        cudaFree(dhist); cudaFree(dssm); cudaFree(ddt); cudaFree(dA);
        cudaFree(dout); cudaFree(dbet); cudaFree(ddec); cudaFree(dvp); cudaFree(dkp); cudaFree(dq);
    }

    /* 2. nc_gdp_o_norm_gated prefill warp64 path (T=64, H=24, dv=64, out_act_q8=nullptr) */
    {
        const int T = 64, H = 24, dv = 64;
        const float eps = 1e-5f;
        std::mt19937 rng(5151);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> hx((size_t)T * H * dv), hz((size_t)T * H * dv), hw((size_t)H * dv);
        for (auto& x : hx) x = f32_to_bf16(dist(rng));
        for (auto& x : hz) x = f32_to_bf16(dist(rng));
        for (auto& x : hw) x = f32_to_bf16(dist(rng) + 1.0f);
        __nv_bfloat16 *dx, *dz, *dw, *dout;
        cudaMalloc(&dx, hx.size() * 2); cudaMalloc(&dz, hz.size() * 2);
        cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dout, hx.size() * 2);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dz, hz.data(), hz.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        nc_gdp_o_norm_gated(dx, dz, dw, dout, T, H, dv, eps, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(hx.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        double max_d = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                size_t base = ((size_t)t * H + h) * dv;
                double ss = 0.0;
                double g[64];
                for (int i = 0; i < dv; ++i) {
                    double zv = bf16_to_f32(hz[base + i]);
                    g[i] = bf16_to_f32(hx[base + i]) * (zv / (1.0 + std::exp(-zv)));
                    ss += g[i] * g[i];
                }
                double inv = 1.0 / std::sqrt(ss / (double)dv + (double)eps);
                for (int i = 0; i < dv; ++i) {
                    float ref = bf16_to_f32(f32_to_bf16((float)(g[i] * inv * (double)bf16_to_f32(hw[(size_t)h * dv + i]))));
                    max_d = std::max(max_d, (double)std::abs(bf16_to_f32(go[base + i]) - ref));
                }
            }
        }
        bool pass = (max_d <= 1e-2);
        std::printf("[%s] GDP o_norm_gated warp64 prefill (T=64, H=24, dv=64): max_abs=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", max_d);
        ok &= pass;
        cudaFree(dout); cudaFree(dw); cudaFree(dz); cudaFree(dx);
    }
    return ok;
}

static bool test_prefix_split_pos() {
    constexpr int EOS = 2, INST = 3, INST_END = 4, THINK = 34, THINK_END = 35;
    bool ok = true;
    // Turn 1 reasoning_effort=none: ends with [/INST][THINK][/THINK] -> split right after [/INST]
    const std::vector<int> t1_none = {1, INST, 100, 101, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t1_none.data(), (int)t1_none.size(), 0, EOS, INST_END) == 5);
    // Turn 2 reasoning_effort=none: prefers deeper Turn 2 [/INST] over Turn 1 EOS
    const std::vector<int> t2_none = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t2_none.data(), (int)t2_none.size(), 4, EOS, INST_END) == 9);
    // Turn 1 reasoning_effort=low: ends right on [/INST] -> 0 (end-of-prefill checkpoints it)
    const std::vector<int> t1_low = {1, INST, 100, 101, INST_END};
    ok &= (nc_prefix_split_pos(t1_low.data(), (int)t1_low.size(), 0, EOS, INST_END) == 0);
    // Turn 2 reasoning_effort=low: splits right after Turn 1 EOS
    const std::vector<int> t2_low = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END};
    ok &= (nc_prefix_split_pos(t2_low.data(), (int)t2_low.size(), 4, EOS, INST_END) == 6);
    // Boundary/empty cases
    ok &= (nc_prefix_split_pos(nullptr, 0, 0, EOS, INST_END) == 0);
    ok &= (nc_prefix_split_pos(t1_low.data(), 2, 0, EOS, INST_END) == 0);
    std::printf("[%s] Prefix split boundary (reasoning=none / low, turn 1-2): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_decode_serve_path() {
    bool ok = true;
    ok &= (nc_decode_serve_path("/tmp/a.png") == "/tmp/a.png");
    ok &= (nc_decode_serve_path("/tmp/my%20pic%251.png") == "/tmp/my pic%1.png");
    // Single-pass decode: `%2520` must become literal `%20`, never a space.
    ok &= (nc_decode_serve_path("a%2520b") == "a%20b");
    ok &= (nc_decode_serve_path("trail%") == "trail%");
    ok &= (nc_decode_serve_path("") == "");
    std::printf("[%s] Serve image path percent-decoding: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_mxfp4_simt_grouped_parity() {
    // STRATA_NC_EXPERT_SIMT=1 (FP32, 4 rows per thread) and =2 (fixed point, DP4A) against the default grouped kernels:
    // full and partial groups, -0 weights, scale bytes over a wide range, an all-zero token and activations of mixed size.
    // Every kernel rounds the intermediate activations to BF16, so a tiny difference before that rounding can flip a last bit.
    // Fixed point is therefore judged against a double-precision reference: it may not be less accurate than the default.
    int dev = 0; cudaGetDevice(&dev);
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, dev);
    if (prop.major * 10 + prop.minor < 61) { std::printf("[SKIP] MXFP4 SIMT grouped parity needs sm_61\n"); return true; }
    const int T = 21, L = 768, I = 4096;
    std::mt19937 rng(61);
    const size_t wb = (size_t)I * L / 2, sb = (size_t)I * L / 32;
    std::vector<uint8_t> w(2 * (wb + sb));
    for (auto& b : w) b = (uint8_t)rng();
    for (size_t i = 0; i < sb; ++i) { w[wb + i] = (uint8_t)(112 + rng() % 13); w[2 * wb + sb + i] = (uint8_t)(110 + rng() % 13); }
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<__nv_bfloat16> x((size_t)T * L);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < L; ++i) x[(size_t)t * L + i] = __float2bfloat16(t == 4 ? 0.0f : nd(rng) * std::ldexp(1.0f, -(int)(rng() % 12)));
    std::vector<int32_t> tok(T); std::vector<float> wt(T);
    for (int t = 0; t < T; ++t) { tok[t] = (t * 8) % T; wt[t] = 0.05f + 0.04f * (float)t; }
    uint8_t* dw; __nv_bfloat16 *dx, *di; int32_t* dt; float *dwt, *da; GpuExpertGroup* dg; void* ds;
    cudaMalloc(&dw, w.size()); cudaMalloc(&dx, x.size() * 2); cudaMalloc(&di, (size_t)T * I * 2); cudaMalloc(&dt, T * 4);
    cudaMalloc(&dwt, T * 4); cudaMalloc(&da, (size_t)T * L * 4); cudaMalloc(&dg, 3 * sizeof(GpuExpertGroup));
    cudaMalloc(&ds, nc_mxfp4_i16_scratch_bytes(T, T, L, I));
    GpuExpertGroup g[3];
    for (int k = 0; k < 3; ++k) g[k] = GpuExpertGroup{dw, dw + wb, dw + wb + sb, dw + 2 * wb + sb, 8 * k, k < 2 ? 8 : 5};
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice); cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dt, tok.data(), T * 4, cudaMemcpyHostToDevice); cudaMemcpy(dwt, wt.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dg, g, sizeof(g), cudaMemcpyHostToDevice);
    std::vector<float> out[3];
    for (int mode = 0; mode < 3; ++mode) {
        cudaMemset(da, 0, (size_t)T * L * 4);
        if (mode == 2) nc_mxfp4_experts_gpu_grouped_i16(dx, T, dg, 3, T, dt, dwt, di, da, ds, L, I, 16.0f, nullptr);
        else nc_mxfp4_experts_gpu_grouped(dx, dg, 3, dt, dwt, di, da, L, I, 16.0f, nullptr, false, mode == 1);
        out[mode].resize((size_t)T * L);
        cudaMemcpy(out[mode].data(), da, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    }
    bool ok = cudaGetLastError() == cudaSuccess;
    static const double kE2M1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    auto matvec = [&](const uint8_t* p, const uint8_t* s, int rows, int cols, const std::vector<double>& in, std::vector<double>& res) {
        res.assign((size_t)rows, 0.0);
        for (int r = 0; r < rows; ++r)
            for (int blk = 0; blk < cols / 32; ++blk) {
                double acc = 0.0;
                for (int i = 0; i < 32; ++i) {
                    const size_t c = (size_t)blk * 32 + i;
                    const uint8_t nib = (p[(size_t)r * (cols / 2) + c / 2] >> ((c & 1) * 4)) & 15u;
                    acc += ((nib & 8) ? -kE2M1[nib & 7] : kE2M1[nib & 7]) * in[c];
                }
                res[(size_t)r] += std::ldexp(acc, (int)s[(size_t)r * (cols / 32) + blk] - 127);
            }
    };
    double err_ref[3] = {};   // relative error against the exact result, worst token
    for (int t = 0; t < T; t += 3) {
        std::vector<double> in(L), mid, res;
        for (int i = 0; i < L; ++i) in[(size_t)i] = __bfloat162float(x[(size_t)tok[t] * L + i]);
        matvec(w.data(), w.data() + wb, I, L, in, mid);
        for (auto& v : mid) { const double c = v > 0.0 ? 16.0 * std::tanh(v / 16.0) : 0.0; v = c * c; }
        matvec(w.data() + wb + sb, w.data() + 2 * wb + sb, L, I, mid, res);
        for (int mode = 0; mode < 3; ++mode) {
            double e = 0, n = 0;
            for (int i = 0; i < L; ++i) {
                const double r = res[(size_t)i] * wt[t], o = out[mode][(size_t)tok[t] * L + i];
                e += (o - r) * (o - r); n += r * r;
            }
            if (n > 0) err_ref[mode] = std::max(err_ref[mode], std::sqrt(e / n));
        }
    }
    std::printf("[INFO] MXFP4 grouped SIMT, worst relative error against double precision: default %.3e, mode 1 %.3e, mode 2 %.3e\n",
                err_ref[0], err_ref[1], err_ref[2]);
    for (int mode = 1; mode < 3; ++mode) {
        double worst = 1.0, zero = 0.0;
        for (int t = 0; t < T; ++t) {
            double d = 0, a = 0, b = 0;
            for (int i = 0; i < L; ++i) {
                const double r = out[0][(size_t)t * L + i], o = out[mode][(size_t)t * L + i];
                d += r * o; a += r * r; b += o * o;
            }
            if (t == 4) zero = a + b; else worst = std::min(worst, d / (std::sqrt(a * b) + 1e-30));
        }
        const bool m_ok = worst > (mode == 1 ? 0.9999999 : 0.99999) && err_ref[mode] < 1.05 * err_ref[0] && zero == 0.0;
        ok &= m_ok;
        std::printf("[%s] MXFP4 grouped SIMT mode %d vs default: worst token cos=%.9f\n", m_ok ? "PASS/CHECK" : "FAIL", mode, worst);
    }
    cudaFree(dw); cudaFree(dx); cudaFree(di); cudaFree(dt); cudaFree(dwt); cudaFree(da); cudaFree(dg); cudaFree(ds);
    return ok;
}

static void nc_ut_setenv(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

static bool test_cpu_mxfp4_wave1_parity() {
    std::mt19937 rng(424242);
    const int L = 256, I = 512;
    const int n_pool_threads = 6;
    CpuMxfp4Pool pool(n_pool_threads);

    // Realistic UE8M0 scales (117..121 -> ~2^-10..2^-6) so output magnitudes are O(1..5) and 1 ULP << 1e-5f
    const int max_E = 20;
    const size_t w1p_b = (size_t)I * (L / 2), w1s_b = (size_t)I * (L / 32);
    const size_t w2p_b = (size_t)L * (I / 2), w2s_b = (size_t)L * (I / 32);
    std::vector<uint8_t> w1p((size_t)max_E * w1p_b), w1s((size_t)max_E * w1s_b);
    std::vector<uint8_t> w2p((size_t)max_E * w2p_b), w2s((size_t)max_E * w2s_b);
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(120 + (rng() % 4));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(117 + (rng() % 4));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    bool ok = true;
    const int T_cases[] = {1, 4, 6, 12};
    const int G_cases[] = {3, 20};

    for (int T : T_cases) {
        std::vector<float> lat((size_t)T * L);
        for (auto& x : lat) x = nd(rng);

        for (int n_grp : G_cases) {
            std::vector<CpuExpertGroup> grps((size_t)n_grp);
            uint32_t expected_mask = 0;
            for (int g = 0; g < n_grp; ++g) {
                grps[g].fmt = ExpertFmt::MXFP4;
                grps[g].w1_packed = w1p.data() + (size_t)g * w1p_b;
                grps[g].w1_scale  = w1s.data() + (size_t)g * w1s_b;
                grps[g].w2_packed = w2p.data() + (size_t)g * w2p_b;
                grps[g].w2_scale  = w2s.data() + (size_t)g * w2s_b;
                int cnt = (T == 1) ? 1 : (1 + (g % std::min(4, T)));
                if (T >= 4 && cnt == T) cnt = T - 1;
                grps[g].count = cnt;
                for (int m = 0; m < cnt; ++m) {
                    int tok = (T == 1) ? 0 : ((g * 2 + m) % T);
                    if (T >= 4 && tok == T - 1) tok = 0;
                    bool dup = false;
                    for (int k = 0; k < m; ++k) if (grps[g].token_idx[k] == tok) dup = true;
                    if (dup) {
                        grps[g].count = m;
                        break;
                    }
                    grps[g].token_idx[m] = tok;
                    grps[g].weight[m] = 0.3f + 0.15f * m;
                    expected_mask |= (1u << tok);
                }
            }

            std::vector<float> out_ref((size_t)T * L, 0.0f);
            nc_ut_setenv("STRATA_NC_CPU_FUSED", "0");
            pool.run_groups(grps.data(), n_grp, lat.data(), out_ref.data(), T, L, I, 16.0f, nullptr, true);

            const float sentinel = -777.0f;
            std::vector<float> out_fused_z((size_t)T * L, sentinel);
            nc_ut_setenv("STRATA_NC_CPU_FUSED", "1");
            pool.run_groups(grps.data(), n_grp, lat.data(), out_fused_z.data(), T, L, I, 16.0f, nullptr, true);
            const uint32_t mask_z = pool.last_dirty_tok_mask();

            double max_diff_z = 0.0;
            bool untouched_zero_ok = true;
            for (int t = 0; t < T; ++t) {
                const bool active = ((expected_mask >> t) & 1u) != 0;
                for (int r = 0; r < L; ++r) {
                    const float v = out_fused_z[(size_t)t * L + r];
                    if (active) max_diff_z = std::max(max_diff_z, (double)std::abs(v - out_ref[(size_t)t * L + r]));
                    else if (v != 0.0f) untouched_zero_ok = false;
                }
            }

            std::vector<float> out_fused_nz((size_t)T * L, sentinel);
            pool.start_groups_async(grps.data(), n_grp, lat.data(), out_fused_nz.data(), T, L, I, 16.0f, nullptr, false);
            pool.wait_groups_async();
            const uint32_t mask_nz = pool.last_dirty_tok_mask();

            double max_diff_nz = 0.0;
            bool untouched_kept_ok = true;
            for (int t = 0; t < T; ++t) {
                const bool active = ((expected_mask >> t) & 1u) != 0;
                for (int r = 0; r < L; ++r) {
                    const float v = out_fused_nz[(size_t)t * L + r];
                    if (active) max_diff_nz = std::max(max_diff_nz, (double)std::abs(v - out_ref[(size_t)t * L + r]));
                    else if (v != sentinel) untouched_kept_ok = false;
                }
            }

            const bool case_ok = (mask_z == expected_mask) && (mask_nz == expected_mask) &&
                                 (max_diff_z < 1e-5) && (max_diff_nz < 1e-5) &&
                                 untouched_zero_ok && untouched_kept_ok;
            ok &= case_ok;
            std::printf("[%s] Wave1 MXFP4 FUSED=1 vs 0 (T=%d n_grp=%d thr=%d): max_z=%.2e max_nz=%.2e mask=0x%x/0x%x\n",
                        case_ok ? "PASS/CHECK" : "FAIL", T, n_grp, n_pool_threads,
                        max_diff_z, max_diff_nz, mask_z, expected_mask);
        }
    }
    nc_ut_setenv("STRATA_NC_CPU_FUSED", nullptr);
    return ok;
}

static bool test_cpu_mxfp4_prequant_q8_parity() {
    std::mt19937 rng(98765);
    const int L = 256, I = 512, T = 4;
    // 1 thread gives deterministic accumulation order -> verifies exact 0.0f bit-identity;
    // 6 threads verifies parallel async execution + dirty_tok_mask parity.
    CpuMxfp4Pool pool1(1);
    CpuMxfp4Pool pool6(6);

    const NcQuantType qtypes[] = {NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q8_0};
    bool ok = true;
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> lat((size_t)T * L);
    for (auto& x : lat) x = nd(rng);

    const int nb_H = nc_cpu_q8_1_blocks_per_row(L);
    std::vector<NcCpuActQ8_1> prequant((size_t)T * nb_H);
    for (int t = 0; t < T; ++t) {
        nc_quant_f32_to_q8_1_cpu(lat.data() + (size_t)t * L, prequant.data() + (size_t)t * nb_H, L);
    }

    for (NcQuantType qt : qtypes) {
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        for (int n_grp : {3, 20}) {
            std::vector<uint8_t> w1((size_t)n_grp * w1b), w2((size_t)n_grp * w2b);
            for (int g = 0; g < n_grp; ++g) {
                fill_valid_kquant(qt, w1.data() + (size_t)g * w1b, I, L, rng);
                fill_valid_kquant(qt, w2.data() + (size_t)g * w2b, L, I, rng);
            }
            std::vector<CpuExpertGroup> grps((size_t)n_grp);
            for (int g = 0; g < n_grp; ++g) {
                grps[g].fmt = ExpertFmt::KQUANT;
                grps[g].w1_qtype = qt;
                grps[g].w2_qtype = qt;
                grps[g].w1_packed = w1.data() + (size_t)g * w1b;
                grps[g].w2_packed = w2.data() + (size_t)g * w2b;
                grps[g].count = 1 + (g % 3);
                for (int m = 0; m < grps[g].count; ++m) {
                    grps[g].token_idx[m] = (g + m) % 3; // leave token 3 untouched
                    grps[g].weight[m] = 0.5f + 0.2f * m;
                }
            }
            std::vector<float> out_f32((size_t)T * L, 0.0f);
            std::vector<float> out_q8((size_t)T * L, 0.0f);
            std::vector<float> out_q8_mt((size_t)T * L, 0.0f);
            pool1.run_groups(grps.data(), n_grp, lat.data(), out_f32.data(), T, L, I, 16.0f, nullptr, true);
            pool1.start_groups_async(grps.data(), n_grp, nullptr, out_q8.data(), T, L, I, 16.0f, prequant.data(), true);
            pool1.wait_groups_async();

            pool6.start_groups_async(grps.data(), n_grp, nullptr, out_q8_mt.data(), T, L, I, 16.0f, prequant.data(), true);
            pool6.wait_groups_async();

            double max_d = 0.0, mt_diff = 0.0, nrm = 0.0;
            for (int i = 0; i < T * L; ++i) {
                max_d = std::max(max_d, (double)std::abs(out_f32[i] - out_q8[i]));
                mt_diff = std::max(mt_diff, (double)std::abs(out_f32[i] - out_q8_mt[i]));
                nrm += (double)out_f32[i] * out_f32[i];
            }
            const double mt_rel = mt_diff / (std::sqrt(nrm) + 1e-12);
            const bool case_ok = (max_d == 0.0) && (mt_rel < 1e-6) &&
                                 (pool1.last_dirty_tok_mask() == 0x7u) && (pool6.last_dirty_tok_mask() == 0x7u);
            ok &= case_ok;
            std::printf("[%s] Pre-quant Q8_1 exact parity (qt=%d n_grp=%d): bit_diff=%.1e mt_rel=%.2e mask=0x%x\n",
                        case_ok ? "PASS/CHECK" : "FAIL", (int)qt, n_grp, max_d, mt_rel, pool6.last_dirty_tok_mask());
        }
    }
    return ok;
}

static bool test_cpu_mxfp4_cold_bench() {
    // Synthetic cold-expert micro-benchmark: 20 cold experts (L=768, I=4096, T=4)
    const int n_threads = 4; // low contention alongside live :8085 traffic
    const int L = 768, I = 4096, T = 4, n_grp = 20;
    const size_t w1p_b = (size_t)I * (L / 2), w1s_b = (size_t)I * (L / 32);
    const size_t w2p_b = (size_t)L * (I / 2), w2s_b = (size_t)L * (I / 32);
    const size_t total_w_bytes = (size_t)n_grp * (w1p_b + w1s_b + w2p_b + w2s_b);

    std::mt19937 rng(13579);
    std::vector<uint8_t> w1p((size_t)n_grp * w1p_b), w1s((size_t)n_grp * w1s_b);
    std::vector<uint8_t> w2p((size_t)n_grp * w2p_b), w2s((size_t)n_grp * w2s_b);
    for (size_t i = 0; i < w1p.size(); ++i) w1p[i] = (uint8_t)((i * 131u) & 0xFFu);
    for (size_t i = 0; i < w1s.size(); ++i) w1s[i] = (uint8_t)(123 + (i % 5));
    for (size_t i = 0; i < w2p.size(); ++i) w2p[i] = (uint8_t)((i * 73u) & 0xFFu);
    for (size_t i = 0; i < w2s.size(); ++i) w2s[i] = (uint8_t)(123 + (i % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat((size_t)T * L);
    for (auto& x : lat) x = nd(rng);

    std::vector<CpuExpertGroup> grps((size_t)n_grp);
    for (int g = 0; g < n_grp; ++g) {
        grps[g].fmt = ExpertFmt::MXFP4;
        grps[g].w1_packed = w1p.data() + (size_t)g * w1p_b;
        grps[g].w1_scale  = w1s.data() + (size_t)g * w1s_b;
        grps[g].w2_packed = w2p.data() + (size_t)g * w2p_b;
        grps[g].w2_scale  = w2s.data() + (size_t)g * w2s_b;
        grps[g].count = 1 + (g % T);
        for (int m = 0; m < grps[g].count; ++m) {
            grps[g].token_idx[m] = (g + m) % T;
            grps[g].weight[m] = 0.5f;
        }
    }

    CpuMxfp4Pool pool(n_threads);
    std::vector<float> out_old((size_t)T * L, 0.0f), out_new((size_t)T * L, 0.0f);
    const int iters = 8;

    auto bench_mode = [&](const char* fused_val, const char* legacy1_val, std::vector<float>& out, bool zero_untouched) {
        nc_ut_setenv("STRATA_NC_CPU_FUSED", fused_val);
        nc_ut_setenv("STRATA_NC_CPU_LEGACY_1ROW", legacy1_val);
        pool.run_groups(grps.data(), n_grp, lat.data(), out.data(), T, L, I, 16.0f, nullptr, zero_untouched);
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            pool.run_groups(grps.data(), n_grp, lat.data(), out.data(), T, L, I, 16.0f, nullptr, zero_untouched);
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count() / iters;
    };

    const double old_s = bench_mode("0", "1", out_old, true);
    const double new_s = bench_mode("1", "0", out_new, false);
    nc_ut_setenv("STRATA_NC_CPU_FUSED", nullptr);
    nc_ut_setenv("STRATA_NC_CPU_LEGACY_1ROW", nullptr);

    double max_d = 0.0, nrm = 0.0;
    for (int i = 0; i < T * L; ++i) {
        max_d = std::max(max_d, (double)std::abs(out_old[i] - out_new[i]));
        nrm += (double)out_old[i] * out_old[i];
    }
    const double rel = max_d / (std::sqrt(nrm) + 1e-12);
    const double old_gbs = (double)total_w_bytes / old_s / 1e9;
    const double new_gbs = (double)total_w_bytes / new_s / 1e9;
    const bool ok = (rel < 1e-5);
    std::printf("[%s] Cold MXFP4 bench (20 exp, L=%d, I=%d, T=%d, thr=%d, %.1f MB): old=%.2f ms (%.2f GB/s) vs new=%.2f ms (%.2f GB/s) speedup=%.2fx rel=%.2e\n",
                ok ? "PASS/CHECK" : "FAIL", L, I, T, n_threads, (double)total_w_bytes / (1024.0 * 1024.0),
                old_s * 1e3, old_gbs, new_s * 1e3, new_gbs, old_s / new_s, rel);
    return ok;
}


static bool test_wave2_split_dispatch() {
    std::mt19937 rng(20261223);
    const int L = 768, I = 1024, E = 24, n_slots = 8, K = 8, max_T = 12;
    const size_t w1p_b = (size_t)I * (L / 2), w1s_b = (size_t)I * (L / 32);
    const size_t w2p_b = (size_t)L * (I / 2), w2s_b = (size_t)L * (I / 32);
    const size_t exp_b = w1p_b + w1s_b + w2p_b + w2s_b;

    size_t free0 = 0, total0 = 0;
    cudaError_t mi_e = cudaMemGetInfo(&free0, &total0);
    if (mi_e != cudaSuccess) {
        std::printf("[FAIL] Wave 2 cudaMemGetInfo failed: %d (%s)\n", (int)mi_e, cudaGetErrorString(mi_e));
        return false;
    }

    // Host expert weights for all E experts
    std::vector<std::vector<uint8_t>> h_w1p(E), h_w1s(E), h_w2p(E), h_w2s(E);
    for (int e = 0; e < E; ++e) {
        h_w1p[e].resize(w1p_b); h_w1s[e].resize(w1s_b);
        h_w2p[e].resize(w2p_b); h_w2s[e].resize(w2s_b);
        for (auto& b : h_w1p[e]) b = (uint8_t)(rng() & 0xFF);
        for (auto& b : h_w1s[e]) b = (uint8_t)(121 + (rng() % 7));
        for (auto& b : h_w2p[e]) b = (uint8_t)(rng() & 0xFF);
        for (auto& b : h_w2s[e]) b = (uint8_t)(121 + (rng() % 7));
    }

    // Map experts 0..n_slots-1 to VRAM slots 0..n_slots-1
    std::vector<int16_t> h_e2s(E, -1);
    for (int s = 0; s < n_slots; ++s) h_e2s[s] = (int16_t)s;

    // Allocate <= 16 MiB VRAM
    uint8_t* d_pool = nullptr;
    int16_t* d_e2s = nullptr;
    __nv_bfloat16* d_lat_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_lat_accum = nullptr;
    float* d_lat_leg = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_wts = nullptr;
    GpuExpertGroup* d_hot_groups = nullptr;
    int32_t* d_hot_tok_ids = nullptr;
    float* d_hot_wts = nullptr;
    int32_t* d_n_hot_groups = nullptr;
    uint8_t* d_cold_pkt = nullptr;
    uint8_t* d_cold_ret = nullptr;
    float* d_leg_cpu_in = nullptr;
    GpuExpertGroup* d_leg_groups = nullptr;
    int32_t* d_leg_toks = nullptr;
    float* d_leg_wts = nullptr;

    const size_t hdr_stride = (sizeof(ColdDispatchPacketHeader) + 15u) & ~size_t(15);
    const size_t pkt_bytes = hdr_stride + (size_t)max_T * L * sizeof(__nv_bfloat16);
    const size_t ret_bytes = 16u + (size_t)max_T * L * sizeof(float);

    auto ck = [](cudaError_t ce, const char* what) -> bool {
        if (ce != cudaSuccess) {
            std::printf("[FAIL] Wave 2 CUDA error (%s): %s\n", what, cudaGetErrorString(ce));
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= ck(cudaMalloc(&d_pool, (size_t)n_slots * exp_b), "d_pool");
    ok &= ck(cudaMalloc(&d_e2s, (size_t)E * sizeof(int16_t)), "d_e2s");
    ok &= ck(cudaMalloc(&d_lat_in, (size_t)max_T * L * sizeof(__nv_bfloat16)), "d_lat_in");
    ok &= ck(cudaMalloc(&d_moe_inter, (size_t)max_T * K * I * sizeof(__nv_bfloat16)), "d_moe_inter");
    ok &= ck(cudaMalloc(&d_lat_accum, (size_t)max_T * L * sizeof(float)), "d_lat_accum");
    ok &= ck(cudaMalloc(&d_lat_leg, (size_t)max_T * L * sizeof(float)), "d_lat_leg");
    ok &= ck(cudaMalloc(&d_topk_ids, (size_t)max_T * K * sizeof(int32_t)), "d_topk_ids");
    ok &= ck(cudaMalloc(&d_topk_wts, (size_t)max_T * K * sizeof(float)), "d_topk_wts");
    ok &= ck(cudaMalloc(&d_hot_groups, (size_t)max_T * K * sizeof(GpuExpertGroup)), "d_hot_groups");
    ok &= ck(cudaMalloc(&d_hot_tok_ids, (size_t)max_T * K * sizeof(int32_t)), "d_hot_tok_ids");
    ok &= ck(cudaMalloc(&d_hot_wts, (size_t)max_T * K * sizeof(float)), "d_hot_wts");
    ok &= ck(cudaMalloc(&d_n_hot_groups, sizeof(int32_t)), "d_n_hot_groups");
    ok &= ck(cudaMalloc(&d_cold_pkt, pkt_bytes), "d_cold_pkt");
    ok &= ck(cudaMalloc(&d_cold_ret, ret_bytes), "d_cold_ret");
    ok &= ck(cudaMalloc(&d_leg_cpu_in, (size_t)max_T * L * sizeof(float)), "d_leg_cpu_in");
    ok &= ck(cudaMalloc(&d_leg_groups, (size_t)max_T * K * sizeof(GpuExpertGroup)), "d_leg_groups");
    ok &= ck(cudaMalloc(&d_leg_toks, (size_t)max_T * K * sizeof(int32_t)), "d_leg_toks");
    ok &= ck(cudaMalloc(&d_leg_wts, (size_t)max_T * K * sizeof(float)), "d_leg_wts");

    size_t free1 = 0, total1 = 0;
    cudaMemGetInfo(&free1, &total1);
    const double alloc_mib = (free0 >= free1) ? (double)(free0 - free1) / (1024.0 * 1024.0) : 0.0;
    std::printf("[INFO] Wave 2 test VRAM allocated: %.2f MiB (free before=%.1f MiB, after=%.1f MiB)\n",
                alloc_mib, (double)free0 / (1024.0 * 1024.0), (double)free1 / (1024.0 * 1024.0));
    if (!ok || alloc_mib > 16.0) {
        std::printf("[FAIL] Wave 2 VRAM budget exceeded 16 MiB (%.2f MiB)\n", alloc_mib);
        return false;
    }

    // Upload hot slots
    for (int s = 0; s < n_slots; ++s) {
        uint8_t* base = d_pool + (size_t)s * exp_b;
        cudaMemcpy(base, h_w1p[s].data(), w1p_b, cudaMemcpyHostToDevice);
        cudaMemcpy(base + w1p_b, h_w1s[s].data(), w1s_b, cudaMemcpyHostToDevice);
        cudaMemcpy(base + w1p_b + w1s_b, h_w2p[s].data(), w2p_b, cudaMemcpyHostToDevice);
        cudaMemcpy(base + w1p_b + w1s_b + w2p_b, h_w2s[s].data(), w2s_b, cudaMemcpyHostToDevice);
    }
    cudaMemcpy(d_e2s, h_e2s.data(), (size_t)E * sizeof(int16_t), cudaMemcpyHostToDevice);

    NcMoePoolDesc pool_desc{};
    pool_desc.d_pool_base = d_pool;
    pool_desc.slot_stride = exp_b;
    pool_desc.off_w1_s    = w1p_b;
    pool_desc.off_w2_p    = w1p_b + w1s_b;
    pool_desc.off_w2_s    = w1p_b + w1s_b + w2p_b;
    pool_desc.n_slots     = n_slots;
    pool_desc.n_experts   = E;

    uint8_t *h_cold_pkt = nullptr, *h_cold_ret = nullptr;
    float *h_cold_lat_f32 = nullptr, *h_cold_out_f32 = nullptr;
    cudaMallocHost(&h_cold_pkt, pkt_bytes);
    cudaMallocHost(&h_cold_ret, ret_bytes);
    cudaMallocHost(&h_cold_lat_f32, (size_t)max_T * L * sizeof(float));
    cudaMallocHost(&h_cold_out_f32, (size_t)max_T * L * sizeof(float));

    cudaStream_t g_stream = nullptr, d2h_stream = nullptr;
    cudaEvent_t ev_cls = nullptr, ev_d2h = nullptr;
    cudaStreamCreate(&g_stream);
    cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&ev_cls, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ev_d2h, cudaEventDisableTiming);

    CpuMxfp4Pool cpu_pool(4);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_lat_bf16((size_t)max_T * L);
    std::vector<float> h_lat_f32((size_t)max_T * L);
    for (int i = 0; i < max_T * L; ++i) {
        h_lat_bf16[i] = f32_to_bf16(nd(rng));
        h_lat_f32[i]  = bf16_to_f32(h_lat_bf16[i]);
    }
    cudaMemcpy(d_lat_in, h_lat_bf16.data(), (size_t)max_T * L * sizeof(uint16_t), cudaMemcpyHostToDevice);

    enum class Mode { ALL_HOT, MIXED, ALL_COLD };
    auto run_case = [&](int T, Mode mode, bool fp32_ret) -> bool {
        std::vector<int32_t> tids((size_t)T * K);
        std::vector<float> twts((size_t)T * K);
        for (int t = 0; t < T; ++t) {
            if (mode == Mode::ALL_HOT) {
                for (int k = 0; k < K; ++k) tids[t * K + k] = k % n_slots;
            } else if (mode == Mode::ALL_COLD) {
                for (int k = 0; k < K; ++k) tids[t * K + k] = n_slots + (t + k) % (E - n_slots);
            } else {
                // MIXED: even tokens (and for T==1 token 0 gets half hot/half cold) have cold misses, odd tokens 100% hot!
                bool has_cold = (T == 1) ? true : ((t % 2) == 0);
                for (int k = 0; k < K; ++k) {
                    if (has_cold && k >= K / 2) tids[t * K + k] = n_slots + (t + k) % (E - n_slots);
                    else tids[t * K + k] = k % n_slots;
                }
            }
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                twts[t * K + k] = 0.05f + 0.25f * (float)((K - k) % K + 1) / (float)K;
                sum += twts[t * K + k];
            }
            for (int k = 0; k < K; ++k) twts[t * K + k] /= sum;
        }
        cudaMemcpy(d_topk_ids, tids.data(), (size_t)T * K * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_topk_wts, twts.data(), (size_t)T * K * sizeof(float), cudaMemcpyHostToDevice);

        // ---- 1. Legacy Full Dispatch Reference ----
        std::vector<GpuExpertGroup> leg_gpu_grps;
        std::vector<int32_t> leg_gpu_toks;
        std::vector<float> leg_gpu_wts;
        std::vector<CpuExpertGroup> leg_cpu_grps;
        for (int e = 0; e < E; ++e) {
            std::vector<std::pair<int, float>> hits;
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    if (tids[t * K + k] == e) hits.push_back({t, twts[t * K + k]});
                }
            }
            if (hits.empty()) continue;
            if (h_e2s[e] >= 0) {
                const int sl = h_e2s[e];
                const uint8_t* base = d_pool + (size_t)sl * exp_b;
                for (size_t i = 0; i < hits.size(); i += 8) {
                    int c = (int)std::min<size_t>(8, hits.size() - i);
                    GpuExpertGroup g{};
                    g.w1_packed = base;
                    g.w1_scale  = base + w1p_b;
                    g.w2_packed = base + w1p_b + w1s_b;
                    g.w2_scale  = base + w1p_b + w1s_b + w2p_b;
                    g.tok_offset = (int32_t)leg_gpu_toks.size();
                    g.count = c;
                    leg_gpu_grps.push_back(g);
                    for (int j = 0; j < c; ++j) {
                        leg_gpu_toks.push_back(hits[i + j].first);
                        leg_gpu_wts.push_back(hits[i + j].second);
                    }
                }
            } else {
                for (size_t i = 0; i < hits.size(); i += 8) {
                    int c = (int)std::min<size_t>(8, hits.size() - i);
                    CpuExpertGroup cg{};
                    cg.fmt = ExpertFmt::MXFP4;
                    cg.w1_packed = h_w1p[e].data(); cg.w1_scale = h_w1s[e].data();
                    cg.w2_packed = h_w2p[e].data(); cg.w2_scale = h_w2s[e].data();
                    cg.count = c;
                    for (int j = 0; j < c; ++j) {
                        cg.token_idx[j] = hits[i + j].first;
                        cg.weight[j]    = hits[i + j].second;
                    }
                    leg_cpu_grps.push_back(cg);
                }
            }
        }
        cudaMemsetAsync(d_lat_leg, 0, (size_t)T * L * sizeof(float), g_stream);
        if (!leg_gpu_grps.empty()) {
            cudaMemcpyAsync(d_leg_groups, leg_gpu_grps.data(), leg_gpu_grps.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g_stream);
            cudaMemcpyAsync(d_leg_toks, leg_gpu_toks.data(), leg_gpu_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice, g_stream);
            cudaMemcpyAsync(d_leg_wts, leg_gpu_wts.data(), leg_gpu_wts.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream);
            nc_mxfp4_experts_gpu_grouped(d_lat_in, d_leg_groups, (int)leg_gpu_grps.size(),
                                         d_leg_toks, d_leg_wts, d_moe_inter, d_lat_leg,
                                         L, I, 16.0f, g_stream, false, false);
        }
        if (!leg_cpu_grps.empty()) {
            std::vector<float> leg_cpu_out((size_t)T * L, 0.0f);
            cpu_pool.run_groups(leg_cpu_grps.data(), (int)leg_cpu_grps.size(), h_lat_f32.data(), leg_cpu_out.data(), T, L, I, 16.0f);
            cudaMemcpyAsync(d_leg_cpu_in, leg_cpu_out.data(), (size_t)T * L * sizeof(float), cudaMemcpyHostToDevice, g_stream);
            nc_add_f32(d_lat_leg, d_leg_cpu_in, (int64_t)T * L, g_stream);
        }
        cudaStreamSynchronize(g_stream);

        // ---- 2. Wave 2 On-GPU Split-Dispatch ----
        auto* d_hdr = reinterpret_cast<ColdDispatchPacketHeader*>(d_cold_pkt);
        auto* d_clat = reinterpret_cast<__nv_bfloat16*>(d_cold_pkt + hdr_stride);
        cudaMemsetAsync(d_lat_accum, 0, (size_t)T * L * sizeof(float), g_stream);
        nc_moe_classify_pack(d_topk_ids, d_topk_wts, d_lat_in, d_e2s, pool_desc,
                             T, E, K, L, 0.0f, K, 8,
                             d_hot_groups, d_hot_tok_ids, d_hot_wts, d_n_hot_groups,
                             d_hdr, d_clat, g_stream);
        cudaEventRecord(ev_cls, g_stream);
        nc_mxfp4_experts_gpu_grouped_indirect(d_lat_in, d_hot_groups, d_n_hot_groups, T * K,
                                              d_hot_tok_ids, d_hot_wts, d_moe_inter, d_lat_accum,
                                              L, I, 16.0f, g_stream, false, false);

        cudaStreamWaitEvent(d2h_stream, ev_cls, 0);
        const size_t d2h_b = (T == 1) ? (hdr_stride + (size_t)L * sizeof(__nv_bfloat16)) : sizeof(ColdDispatchPacketHeader);
        cudaMemcpyAsync(h_cold_pkt, d_cold_pkt, d2h_b, cudaMemcpyDeviceToHost, d2h_stream);
        cudaEventRecord(ev_d2h, d2h_stream);
        cudaEventSynchronize(ev_d2h);

        const auto* hdr = reinterpret_cast<const ColdDispatchPacketHeader*>(h_cold_pkt);
        if (T > 1 && hdr->n_dirty_toks > 0) {
            cudaMemcpyAsync(h_cold_pkt + hdr_stride, d_clat, (size_t)hdr->n_dirty_toks * L * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToHost, d2h_stream);
            cudaStreamSynchronize(d2h_stream);
        }

        // Verify structural invariants per mode
        if (mode == Mode::ALL_HOT && (hdr->n_cold_tasks != 0 || hdr->n_dirty_toks != 0 || hdr->dirty_tok_mask != 0)) {
            std::printf("[FAIL] Wave 2 ALL_HOT T=%d had cold tasks (%u) or dirty toks (%u)\n", T, hdr->n_cold_tasks, hdr->n_dirty_toks);
            return false;
        }
        if (mode == Mode::MIXED && T > 1 && hdr->n_dirty_toks >= (uint16_t)T) {
            std::printf("[FAIL] Wave 2 MIXED T=%d expected n_dirty_toks < T, got %u\n", T, hdr->n_dirty_toks);
            return false;
        }
        if (mode == Mode::ALL_COLD) {
            int32_t h_nhg = -1;
            cudaMemcpy(&h_nhg, d_n_hot_groups, sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (h_nhg != 0 || hdr->n_dirty_toks != (uint16_t)T) {
                std::printf("[FAIL] Wave 2 ALL_COLD T=%d n_hot_groups=%d n_dirty=%u\n", T, h_nhg, hdr->n_dirty_toks);
                return false;
            }
        }

        if (hdr->n_cold_tasks > 0) {
            std::vector<CpuExpertGroup> w2_cpu_grps;
            for (int e = 0; e < E; ++e) {
                std::vector<std::pair<int, float>> hits;
                for (int i = 0; i < (int)hdr->n_cold_tasks; ++i) {
                    if ((int)hdr->cold_eids[i] == e) hits.push_back({(int)hdr->cold_compact_tids[i], hdr->cold_weights[i]});
                }
                for (size_t i = 0; i < hits.size(); i += 8) {
                    int c = (int)std::min<size_t>(8, hits.size() - i);
                    CpuExpertGroup cg{};
                    cg.fmt = ExpertFmt::MXFP4;
                    cg.w1_packed = h_w1p[e].data(); cg.w1_scale = h_w1s[e].data();
                    cg.w2_packed = h_w2p[e].data(); cg.w2_scale = h_w2s[e].data();
                    cg.count = c;
                    for (int j = 0; j < c; ++j) {
                        cg.token_idx[j] = hits[i + j].first;
                        cg.weight[j]    = hits[i + j].second;
                    }
                    w2_cpu_grps.push_back(cg);
                }
            }
            const uint16_t* bf_in = reinterpret_cast<const uint16_t*>(h_cold_pkt + hdr_stride);
            for (size_t i = 0; i < (size_t)hdr->n_dirty_toks * L; ++i) h_cold_lat_f32[i] = bf16_to_f32(bf_in[i]);
            cpu_pool.run_groups(w2_cpu_grps.data(), (int)w2_cpu_grps.size(),
                                h_cold_lat_f32, h_cold_out_f32, (int)hdr->n_dirty_toks, L, I, 16.0f, nullptr, false);
            std::memcpy(h_cold_ret, hdr->dirty_orig_tids, hdr->n_dirty_toks);
            if (fp32_ret) {
                std::memcpy(h_cold_ret + 16, h_cold_out_f32, (size_t)hdr->n_dirty_toks * L * sizeof(float));
                cudaMemcpyAsync(d_cold_ret, h_cold_ret, 16u + (size_t)hdr->n_dirty_toks * L * sizeof(float), cudaMemcpyHostToDevice, g_stream);
                nc_scatter_add_f32_to_f32(reinterpret_cast<const float*>(d_cold_ret + 16), d_cold_ret, d_lat_accum, hdr->n_dirty_toks, L, g_stream);
            } else {
                nc_f32_to_bf16_cpu(h_cold_out_f32, reinterpret_cast<uint16_t*>(h_cold_ret + 16), (size_t)hdr->n_dirty_toks * L);
                cudaMemcpyAsync(d_cold_ret, h_cold_ret, 16u + (size_t)hdr->n_dirty_toks * L * sizeof(uint16_t), cudaMemcpyHostToDevice, g_stream);
                nc_scatter_add_bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(d_cold_ret + 16), d_cold_ret, d_lat_accum, hdr->n_dirty_toks, L, g_stream);
            }
        }
        cudaStreamSynchronize(g_stream);

        std::vector<float> ref((size_t)T * L), got((size_t)T * L);
        cudaMemcpy(ref.data(), d_lat_leg, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(got.data(), d_lat_accum, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost);

        double max_d = 0.0, nrm = 0.0;
        for (int i = 0; i < T * L; ++i) {
            max_d = std::max(max_d, (double)std::abs(ref[i] - got[i]));
            nrm += (double)ref[i] * ref[i];
        }
        const double rel = max_d / (std::sqrt(nrm) + 1e-12);
        const double tol = (fp32_ret || mode == Mode::ALL_HOT) ? 1e-5 : 5e-3;
        const bool pass = (rel < tol);
        if (!pass) {
            std::printf("[FAIL] Wave 2 parity T=%d mode=%d fp32_ret=%d rel=%.3e tol=%.1e\n", T, (int)mode, (int)fp32_ret, rel, tol);
            return false;
        }
        return true;
    };

    for (int T : {1, 4, 6, 12}) {
        ok &= run_case(T, Mode::ALL_HOT, true);
        ok &= run_case(T, Mode::MIXED, true);
        ok &= run_case(T, Mode::ALL_COLD, true);
        ok &= run_case(T, Mode::MIXED, false);
        ok &= run_case(T, Mode::ALL_COLD, false);
    }
    std::printf("[%s] Wave 2 split-dispatch parity across T={1,4,6,12} (ALL_HOT/MIXED/ALL_COLD, FP32+BF16 return)\n", ok ? "PASS" : "FAIL");

    // ---- 3. Cold-Tail Mass Gate + Safety Guard Tests ----
    {
        const int T = 4;
        std::vector<int32_t> tids(T * K);
        std::vector<float> twts(T * K);
        // Token 0: 2 hot (0, 1) weights 0.40, 0.25; 6 cold (8..13) weights 0.18, 0.09, 0.04(<0.05), 0.02, 0.015, 0.005
        //   mass_thresh=0.05, max_cold_per_tok=2 -> cold keeps (8:0.18, 9:0.09), drops 10..13! orig_sum=1.0, kept_sum=0.92
        // Token 1: 1 hot (2) weight 0.50; 7 cold (8..14) weights 0.12, 0.11, 0.10, 0.08, 0.04, 0.03, 0.02
        //   mass_thresh=0.05, max_cold_per_tok=2 -> cold keeps top-2 (8:0.12, 9:0.11), drops 10..14!
        // Token 2: 0 hot, 8 cold (8..15) with weights [0.02, 0.02, ..., 0.02] except cold #3 (eid 11) = 0.86 -> >0.05 -> keeps 1 cold
        // Token 3: 0 hot, 8 cold (8..15) all equal 0.125, tested with mass_thresh=0.99, max_cold_per_tok=0 -> safety guard keeps top-1 (eid 8)!
        for (int k = 0; k < K; ++k) {
            tids[0 * K + k] = (k < 2) ? k : (8 + k - 2);
            const float w0[8] = {0.40f, 0.25f, 0.18f, 0.09f, 0.04f, 0.02f, 0.015f, 0.005f};
            twts[0 * K + k] = w0[k];

            tids[1 * K + k] = (k < 1) ? 2 : (8 + k - 1);
            const float w1[8] = {0.50f, 0.12f, 0.11f, 0.10f, 0.08f, 0.04f, 0.03f, 0.02f};
            twts[1 * K + k] = w1[k];

            tids[2 * K + k] = 8 + k;
            twts[2 * K + k] = (k == 3) ? 0.86f : 0.02f;

            tids[3 * K + k] = 8 + k;
            twts[3 * K + k] = (k == 5) ? 0.20f : 0.114f;
        }
        cudaMemcpy(d_topk_ids, tids.data(), (size_t)T * K * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_topk_wts, twts.data(), (size_t)T * K * sizeof(float), cudaMemcpyHostToDevice);

        auto* d_hdr = reinterpret_cast<ColdDispatchPacketHeader*>(d_cold_pkt);
        auto* d_clat = reinterpret_cast<__nv_bfloat16*>(d_cold_pkt + hdr_stride);
        cudaMemsetAsync(d_lat_accum, 0, (size_t)T * L * sizeof(float), g_stream);
        nc_moe_classify_pack(d_topk_ids, d_topk_wts, d_lat_in, d_e2s, pool_desc,
                             T, E, K, L, 0.05f, 2, 8,
                             d_hot_groups, d_hot_tok_ids, d_hot_wts, d_n_hot_groups,
                             d_hdr, d_clat, g_stream);
        cudaMemcpyAsync(h_cold_pkt, d_cold_pkt, sizeof(ColdDispatchPacketHeader), cudaMemcpyDeviceToHost, g_stream);
        int32_t nhg = 0;
        cudaMemcpyAsync(&nhg, d_n_hot_groups, sizeof(int32_t), cudaMemcpyDeviceToHost, g_stream);
        std::vector<float> hot_wts_got(T * K);
        cudaMemcpyAsync(hot_wts_got.data(), d_hot_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g_stream);
        cudaStreamSynchronize(g_stream);

        const auto* hdr = reinterpret_cast<const ColdDispatchPacketHeader*>(h_cold_pkt);
        // Expected cold tasks: T0 keeps 2 (eid 8,9), T1 keeps 2 (eid 8,9), T2 keeps 1 (eid 11), T3 keeps 2 (eid 13=0.20, eid 8=0.114) = 7 cold tasks
        bool gate_ok = (hdr->n_cold_tasks == 7) && (hdr->n_dirty_toks == 4) && (nhg == 3);
        // Verify weight sum per token after renormalization == orig_sum
        float t_sum[4] = {0, 0, 0, 0};
        std::vector<GpuExpertGroup> h_grps((size_t)nhg);
        std::vector<int32_t> h_tids_out(T * K);
        cudaMemcpy(h_grps.data(), d_hot_groups, (size_t)nhg * sizeof(GpuExpertGroup), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_tids_out.data(), d_hot_tok_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost);
        for (int g = 0; g < nhg; ++g) {
            for (int j = 0; j < h_grps[g].count; ++j) {
                t_sum[h_tids_out[h_grps[g].tok_offset + j]] += hot_wts_got[h_grps[g].tok_offset + j];
            }
        }
        for (int i = 0; i < (int)hdr->n_cold_tasks; ++i) {
            t_sum[hdr->dirty_orig_tids[hdr->cold_compact_tids[i]]] += hdr->cold_weights[i];
        }
        for (int t = 0; t < T; ++t) {
            float orig = 0.0f;
            for (int k = 0; k < K; ++k) orig += twts[t * K + k];
            if (std::abs(t_sum[t] - orig) > 1e-5f) gate_ok = false;
        }

        // Now test extreme guard: 0 hot experts, mass_thresh=0.99f, max_cold_per_tok=0 -> must keep top-1 highest-weight cold expert per token!
        std::vector<int16_t> e2s_none(E, -1);
        cudaMemcpy(d_e2s, e2s_none.data(), (size_t)E * sizeof(int16_t), cudaMemcpyHostToDevice);
        nc_moe_classify_pack(d_topk_ids, d_topk_wts, d_lat_in, d_e2s, pool_desc,
                             T, E, K, L, 0.99f, 0, 8,
                             d_hot_groups, d_hot_tok_ids, d_hot_wts, d_n_hot_groups,
                             d_hdr, d_clat, g_stream);
        cudaMemcpyAsync(h_cold_pkt, d_cold_pkt, sizeof(ColdDispatchPacketHeader), cudaMemcpyDeviceToHost, g_stream);
        cudaStreamSynchronize(g_stream);
        if (hdr->n_cold_tasks != 4 || hdr->cold_eids[0] != 0 || hdr->cold_eids[1] != 2 ||
            hdr->cold_eids[2] != 11 || hdr->cold_eids[3] != 13) {
            gate_ok = false;
        }
        for (int i = 0; i < 4; ++i) {
            float orig = 0.0f;
            for (int k = 0; k < K; ++k) orig += twts[i * K + k];
            if (std::abs(hdr->cold_weights[i] - orig) > 1e-5f) gate_ok = false;
        }
        // Restore e2s
        cudaMemcpy(d_e2s, h_e2s.data(), (size_t)E * sizeof(int16_t), cudaMemcpyHostToDevice);
        std::printf("[%s] Wave 2 Cold-Tail Mass Gate & >=1 expert guard\n", gate_ok ? "PASS" : "FAIL");
        ok &= gate_ok;
    }

    // ---- 4. CUDA Graph Capture + Replay Check (with cudaEventRecordExternal + cold_d2h_stream) ----
    {
        const int T = 1;
        std::vector<int32_t> tids(K);
        std::vector<float> twts(K, 1.0f / (float)K);
        for (int k = 0; k < K; ++k) tids[k] = (k < K / 2) ? k : (n_slots + k);
        cudaMemcpy(d_topk_ids, tids.data(), (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_topk_wts, twts.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);

        auto* d_hdr = reinterpret_cast<ColdDispatchPacketHeader*>(d_cold_pkt);
        auto* d_clat = reinterpret_cast<__nv_bfloat16*>(d_cold_pkt + hdr_stride);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaError_t ge = cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal);
        if (ge == cudaSuccess) {
            cudaMemsetAsync(d_lat_accum, 0, (size_t)T * L * sizeof(float), g_stream);
            nc_moe_classify_pack(d_topk_ids, d_topk_wts, d_lat_in, d_e2s, pool_desc,
                                 T, E, K, L, 0.0f, K, 8,
                                 d_hot_groups, d_hot_tok_ids, d_hot_wts, d_n_hot_groups,
                                 d_hdr, d_clat, g_stream);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
            cudaEventRecord(ev_cls, g_stream);
#else
            cudaEventRecordWithFlags(ev_cls, g_stream, cudaEventRecordExternal);
#endif
            nc_mxfp4_experts_gpu_grouped_indirect(d_lat_in, d_hot_groups, d_n_hot_groups, T * K,
                                                  d_hot_tok_ids, d_hot_wts, d_moe_inter, d_lat_accum,
                                                  L, I, 16.0f, g_stream, false, false);
            ge = cudaStreamEndCapture(g_stream, &graph);
        }
        if (ge == cudaSuccess && graph != nullptr) ge = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        if (graph) cudaGraphDestroy(graph);
        bool g_ok = (ge == cudaSuccess && exec != nullptr);
        if (g_ok) {
            for (int it = 0; it < 3; ++it) {
                if (cudaGraphLaunch(exec, g_stream) != cudaSuccess) { g_ok = false; break; }
                cudaStreamWaitEvent(d2h_stream, ev_cls, 0);
                cudaMemcpyAsync(h_cold_pkt, d_cold_pkt, hdr_stride + (size_t)L * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToHost, d2h_stream);
                cudaEventRecord(ev_d2h, d2h_stream);
                cudaEventSynchronize(ev_d2h);
                const auto* hdr = reinterpret_cast<const ColdDispatchPacketHeader*>(h_cold_pkt);
                if (hdr->n_cold_tasks != K / 2 || hdr->n_dirty_toks != 1) g_ok = false;
            }
            cudaStreamSynchronize(g_stream);
        }
        if (exec) cudaGraphExecDestroy(exec);
        std::printf("[%s] Wave 2 CUDA Graph capture + external event D2H replay\n", g_ok ? "PASS" : "FAIL");
        ok &= g_ok;
    }

    // ---- 5. Micro-benchmark (T=1 and T=6: Wave 2 GPU split vs Legacy D2H+host+H2D overhead) ----
    for (int T : {1, 6}) {
        std::vector<int32_t> tids((size_t)T * K);
        std::vector<float> twts((size_t)T * K, 1.0f / (float)K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) tids[t * K + k] = (k < K - 2) ? (k % n_slots) : (n_slots + k);
        }
        cudaMemcpy(d_topk_ids, tids.data(), (size_t)T * K * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_topk_wts, twts.data(), (size_t)T * K * sizeof(float), cudaMemcpyHostToDevice);
        auto* d_hdr = reinterpret_cast<ColdDispatchPacketHeader*>(d_cold_pkt);
        auto* d_clat = reinterpret_cast<__nv_bfloat16*>(d_cold_pkt + hdr_stride);

        const int iters = 50;
        cudaStreamSynchronize(g_stream);
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            cudaMemsetAsync(d_lat_accum, 0, (size_t)T * L * sizeof(float), g_stream);
            nc_moe_classify_pack(d_topk_ids, d_topk_wts, d_lat_in, d_e2s, pool_desc,
                                 T, E, K, L, 0.0f, K, 8,
                                 d_hot_groups, d_hot_tok_ids, d_hot_wts, d_n_hot_groups,
                                 d_hdr, d_clat, g_stream);
            cudaEventRecord(ev_cls, g_stream);
            nc_mxfp4_experts_gpu_grouped_indirect(d_lat_in, d_hot_groups, d_n_hot_groups, T * K,
                                                  d_hot_tok_ids, d_hot_wts, d_moe_inter, d_lat_accum,
                                                  L, I, 16.0f, g_stream, false, false);
            cudaStreamWaitEvent(d2h_stream, ev_cls, 0);
            const size_t d2h_b = (T == 1) ? (hdr_stride + (size_t)L * sizeof(__nv_bfloat16)) : sizeof(ColdDispatchPacketHeader);
            cudaMemcpyAsync(h_cold_pkt, d_cold_pkt, d2h_b, cudaMemcpyDeviceToHost, d2h_stream);
            cudaEventRecord(ev_d2h, d2h_stream);
            cudaEventSynchronize(ev_d2h);
        }
        cudaStreamSynchronize(g_stream);
        const double us_per_layer = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("[BENCH] Wave 2 split+hot+D2H T=%d (L=%d, I=%d, K=%d): %.1f us/layer\n", T, L, I, K, us_per_layer);
    }

    cudaEventDestroy(ev_cls); cudaEventDestroy(ev_d2h);
    cudaStreamDestroy(g_stream); cudaStreamDestroy(d2h_stream);
    cudaFreeHost(h_cold_pkt); cudaFreeHost(h_cold_ret);
    cudaFreeHost(h_cold_lat_f32); cudaFreeHost(h_cold_out_f32);
    cudaFree(d_pool); cudaFree(d_e2s); cudaFree(d_lat_in); cudaFree(d_moe_inter);
    cudaFree(d_lat_accum); cudaFree(d_lat_leg); cudaFree(d_topk_ids); cudaFree(d_topk_wts);
    cudaFree(d_hot_groups); cudaFree(d_hot_tok_ids); cudaFree(d_hot_wts); cudaFree(d_n_hot_groups);
    cudaFree(d_cold_pkt); cudaFree(d_cold_ret); cudaFree(d_leg_cpu_in);
    cudaFree(d_leg_groups); cudaFree(d_leg_toks); cudaFree(d_leg_wts);
    return ok;
}


// Wave 3 CPU-only S3-FIFO / 2-hit ghost + eprof core-pinning + global per-step promotion budget tests.
static bool test_s3fifo_cache_controller() {
    using namespace strata::nemochonk;
    bool ok = true;

    // 1. eprof core pinning + 500 random 1-hit scan/draft noise triggers 0 promotions & 0 pinned evictions
    {
        const int E = 512, S = 57;
        std::vector<int> s2e((size_t)S);
        for (int i = 0; i < S; ++i) s2e[(size_t)i] = i;
        NcS3FifoCache cache;
        cache.init(E, S, /*min_hits=*/2, /*pin_core_pct=*/35, /*eprof_active=*/true, &s2e, /*ghost_window=*/128);
        ok = ok && (cache.pin_core_slots == 20);
        for (int i = 0; i < 20; ++i) ok = ok && (cache.slot_pinned[(size_t)i] == 1);
        for (int i = 20; i < S; ++i) ok = ok && (cache.slot_pinned[(size_t)i] == 0);

        std::mt19937 rng(202603);
        int promo_triggers = 0;
        std::vector<int> cold_pool;
        for (int e = S; e < E; ++e) cold_pool.push_back(e);
        std::shuffle(cold_pool.begin(), cold_pool.end(), rng);
        for (int step = 1; step <= 500; ++step) {
            cache.begin_step((uint64_t)step);
            // Visit 500 unique one-off cold experts (wrapping after 455 distinct IDs stays > 128 ghost window apart!)
            int e = cold_pool[(size_t)(step - 1) % cold_pool.size()];
            cache.on_cold_miss(e);
            if (cache.is_eligible(e)) promo_triggers++;
        }
        ok = ok && (promo_triggers == 0);

        // Even with all unpinned slots drained to freq=0, pick_victim never evicts pinned core slots (0..19)
        cache.begin_step(501);
        for (int sweep = 0; sweep < 200; ++sweep) {
            int v = cache.pick_victim(s2e);
            ok = ok && (v >= 20 && v < S);
        }
    }

    // 2. Sustained topic shift (>= 2 hits) + current-step protection + global max_promos_per_step=3 cap
    {
        const int E = 512, S = 57;
        std::vector<int> s2e((size_t)S);
        std::vector<int> e2s((size_t)E, -1);
        for (int i = 0; i < S; ++i) { s2e[(size_t)i] = i; e2s[(size_t)i] = i; }
        NcS3FifoCache cache;
        cache.init(E, S, /*min_hits=*/2, /*pin_core_pct=*/35, /*eprof_active=*/true, &s2e, /*ghost_window=*/128);
        NcStepPromoBudget budget;

        // Step 10: touch slots 20..30 and first cold miss for candidates 100..104
        budget.begin_step(3);
        cache.begin_step(budget.step_seq);
        for (int sl = 20; sl <= 30; ++sl) cache.on_vram_hit(sl);
        for (int e = 100; e <= 104; ++e) {
            cache.on_cold_miss(e);
            ok = ok && !cache.is_eligible(e);
        }

        // Step 11: touch slots 20..30 again + second cold miss for 100..104 -> all 5 eligible, capped at 3!
        budget.begin_step(3);
        cache.begin_step(budget.step_seq);
        for (int sl = 20; sl <= 30; ++sl) cache.on_vram_hit(sl);
        std::vector<int> cands;
        for (int e = 100; e <= 104; ++e) {
            cache.on_cold_miss(e);
            if (cache.is_eligible(e)) cands.push_back(e);
        }
        ok = ok && (cands.size() == 5);

        int promoted = 0;
        std::vector<int> victims;
        for (int e : cands) {
            if (!budget.try_consume()) break;
            int v = cache.pick_victim(s2e, S, victims.data(), (int)victims.size());
            ok = ok && (v >= 20 && v < S);
            ok = ok && !(v >= 20 && v <= 30); // never evict a slot touched in the current step!
            ok = ok && (cache.slot_freq[(size_t)v] == 0);
            int old_e = s2e[(size_t)v];
            if (old_e >= 0) e2s[(size_t)old_e] = -1;
            s2e[(size_t)v] = e;
            e2s[(size_t)e] = v;
            cache.on_promote_launch(e, v);
            ok = ok && (cache.cold_count(e) == 0);
            victims.push_back(v);
            promoted++;
        }
        ok = ok && (promoted == 3);
        ok = ok && (budget.remaining() == 0);
    }

    // 3. Symmetric T > 1 verify batch tracking: hot hits + 2-hit cold shift + 1-hit draft noise
    {
        const int E = 256, S = 16;
        std::vector<int> s2e((size_t)S);
        for (int i = 0; i < S; ++i) s2e[(size_t)i] = i;
        NcS3FifoCache cache;
        cache.init(E, S, /*min_hits=*/2, /*pin_core_pct=*/25, /*eprof_active=*/true, &s2e);
        cache.begin_step(42);
        // T=4, K=4: 12 hot hits on slots 4..7, plus cold 99 hit twice, cold 88 & 89 hit once each
        const int batch_ids[16] = {4, 5, 6, 99,  4, 5, 7, 88,  4, 6, 7, 99,  5, 6, 7, 89};
        for (int e : batch_ids) {
            if (e < S) cache.on_vram_hit(e);
            else cache.on_cold_miss(e);
        }
        ok = ok && (cache.slot_freq[4] == 3 && cache.slot_last_step[4] == 42);
        ok = ok && (cache.slot_freq[7] == 3 && cache.slot_last_step[7] == 42);
        ok = ok && !cache.is_eligible(88) && !cache.is_eligible(89);
        ok = ok && cache.is_eligible(99);
        int v = cache.pick_victim(s2e);
        ok = ok && (v >= 8 && v < S); // slots 0..3 pinned, 4..7 touched at step 42 -> victim in 8..15
    }

    std::printf("[PASS/CHECK] Wave 3 S3-FIFO + 2-hit ghost + eprof pin + step budget (CPU-only): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

// Wave 3 GPU parity test (<= 16 MiB VRAM): S0 1-slot GDP checkpoint + stash + partial-reject replay (k_keep=1..3)
// and full-accept (k_keep=4) must match legacy multi-slot `hist` bit-exactly (max_diff == 0.0f).
static bool test_wave3_s0_gdp_parity() {
    using namespace strata::nemochonk;
    const int Vlen = 4;
    const int H = 4, dk_hd = 128, dv_hd = 64, n_hh = 3;
    const int dq = H * dk_hd;               // 512
    const int dk = H * n_hh * dk_hd;        // 1536
    const int dv = H * n_hh * dv_hd;        // 768
    const int dd = H;                       // 4
    const int db = H * n_hh;                // 12
    const int do_dim = H * dv_hd;           // 256
    const size_t q_st_elems = (size_t)dq * 3;
    const size_t k_st_elems = (size_t)dk * 3;
    const size_t v_st_elems = (size_t)dv * 3;
    const size_t ssm_elems  = (size_t)H * dv_hd * dk_hd;

    std::mt19937 rng(77123);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    auto make_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto make_f32 = [&](size_t n) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = nd(rng);
        return v;
    };

    const auto h_q_init = make_bf16(q_st_elems);
    const auto h_k_init = make_bf16(k_st_elems);
    const auto h_v_init = make_bf16(v_st_elems);
    const auto h_s_init = make_f32(ssm_elems);

    const auto h_qw = make_bf16((size_t)dq * 4);
    const auto h_kw = make_bf16((size_t)dk * 4);
    const auto h_vw = make_bf16((size_t)dv * 4);
    const auto h_A_log = make_f32((size_t)H);
    const auto h_dt_bias = make_f32((size_t)H);

    const auto h_pq = make_bf16((size_t)Vlen * dq);
    const auto h_pk = make_bf16((size_t)Vlen * dk);
    const auto h_pv = make_bf16((size_t)Vlen * dv);
    const auto h_pd = make_bf16((size_t)Vlen * dd);
    const auto h_pb = make_bf16((size_t)Vlen * db);

    __nv_bfloat16 *d_qw=nullptr, *d_kw=nullptr, *d_vw=nullptr;
    float *d_A_log=nullptr, *d_dt_bias=nullptr;
    __nv_bfloat16 *d_pq=nullptr, *d_pk=nullptr, *d_pv=nullptr, *d_pd=nullptr, *d_pb=nullptr;
    __nv_bfloat16 *d_qc=nullptr, *d_kc=nullptr, *d_vc=nullptr, *d_out=nullptr;
    __nv_bfloat16 *d_ref_q=nullptr, *d_ref_k=nullptr, *d_ref_v=nullptr;
    float *d_ref_s=nullptr;
    __nv_bfloat16 *d_ref_qh=nullptr, *d_ref_kh=nullptr, *d_ref_vh=nullptr;
    float *d_ref_sh=nullptr;
    __nv_bfloat16 *d_s0_q=nullptr, *d_s0_k=nullptr, *d_s0_v=nullptr;
    float *d_s0_s=nullptr;
    __nv_bfloat16 *d_live_q=nullptr, *d_live_k=nullptr, *d_live_v=nullptr;
    float *d_live_s=nullptr;
    __nv_bfloat16 *d_sq=nullptr, *d_sk=nullptr, *d_sv=nullptr, *d_sd=nullptr, *d_sb=nullptr;
    NcRollbackDesc* d_desc = nullptr;

    bool ok = true;
    auto cchk = [&](cudaError_t e) { ok = ok && (e == cudaSuccess); };
    cchk(cudaMalloc(&d_qw, (size_t)dq * 4 * 2)); cchk(cudaMalloc(&d_kw, (size_t)dk * 4 * 2)); cchk(cudaMalloc(&d_vw, (size_t)dv * 4 * 2));
    cchk(cudaMalloc(&d_A_log, (size_t)H * 4)); cchk(cudaMalloc(&d_dt_bias, (size_t)H * 4));
    cchk(cudaMalloc(&d_pq, (size_t)Vlen * dq * 2)); cchk(cudaMalloc(&d_pk, (size_t)Vlen * dk * 2)); cchk(cudaMalloc(&d_pv, (size_t)Vlen * dv * 2));
    cchk(cudaMalloc(&d_pd, (size_t)Vlen * dd * 2)); cchk(cudaMalloc(&d_pb, (size_t)Vlen * db * 2));
    cchk(cudaMalloc(&d_qc, (size_t)Vlen * dq * 2)); cchk(cudaMalloc(&d_kc, (size_t)Vlen * dk * 2)); cchk(cudaMalloc(&d_vc, (size_t)Vlen * dv * 2));
    cchk(cudaMalloc(&d_out, (size_t)Vlen * do_dim * 2));

    cchk(cudaMalloc(&d_ref_q, q_st_elems * 2)); cchk(cudaMalloc(&d_ref_k, k_st_elems * 2)); cchk(cudaMalloc(&d_ref_v, v_st_elems * 2));
    cchk(cudaMalloc(&d_ref_s, ssm_elems * 4));
    cchk(cudaMalloc(&d_ref_qh, (size_t)Vlen * q_st_elems * 2)); cchk(cudaMalloc(&d_ref_kh, (size_t)Vlen * k_st_elems * 2)); cchk(cudaMalloc(&d_ref_vh, (size_t)Vlen * v_st_elems * 2));
    cchk(cudaMalloc(&d_ref_sh, (size_t)Vlen * ssm_elems * 4));

    cchk(cudaMalloc(&d_s0_q, q_st_elems * 2)); cchk(cudaMalloc(&d_s0_k, k_st_elems * 2)); cchk(cudaMalloc(&d_s0_v, v_st_elems * 2));
    cchk(cudaMalloc(&d_s0_s, ssm_elems * 4));
    cchk(cudaMalloc(&d_live_q, q_st_elems * 2)); cchk(cudaMalloc(&d_live_k, k_st_elems * 2)); cchk(cudaMalloc(&d_live_v, v_st_elems * 2));
    cchk(cudaMalloc(&d_live_s, ssm_elems * 4));
    cchk(cudaMalloc(&d_sq, (size_t)Vlen * dq * 2)); cchk(cudaMalloc(&d_sk, (size_t)Vlen * dk * 2)); cchk(cudaMalloc(&d_sv, (size_t)Vlen * dv * 2));
    cchk(cudaMalloc(&d_sd, (size_t)Vlen * dd * 2)); cchk(cudaMalloc(&d_sb, (size_t)Vlen * db * 2));
    cchk(cudaMalloc(&d_desc, 4 * sizeof(NcRollbackDesc)));

    if (ok) {
        cchk(cudaMemcpy(d_qw, h_qw.data(), (size_t)dq * 4 * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_kw, h_kw.data(), (size_t)dk * 4 * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_vw, h_vw.data(), (size_t)dv * 4 * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_A_log, h_A_log.data(), (size_t)H * 4, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_dt_bias, h_dt_bias.data(), (size_t)H * 4, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_pq, h_pq.data(), (size_t)Vlen * dq * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_pk, h_pk.data(), (size_t)Vlen * dk * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_pv, h_pv.data(), (size_t)Vlen * dv * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_pd, h_pd.data(), (size_t)Vlen * dd * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_pb, h_pb.data(), (size_t)Vlen * db * 2, cudaMemcpyHostToDevice));

        cchk(cudaMemcpy(d_ref_q, h_q_init.data(), q_st_elems * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_ref_k, h_k_init.data(), k_st_elems * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_ref_v, h_v_init.data(), v_st_elems * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_ref_s, h_s_init.data(), ssm_elems * 4, cudaMemcpyHostToDevice));

        cchk(cudaMemcpy(d_live_q, h_q_init.data(), q_st_elems * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_live_k, h_k_init.data(), k_st_elems * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_live_v, h_v_init.data(), v_st_elems * 2, cudaMemcpyHostToDevice));
        cchk(cudaMemcpy(d_live_s, h_s_init.data(), ssm_elems * 4, cudaMemcpyHostToDevice));

        const NcRollbackDesc descs[4] = {
            {d_live_q, d_s0_q, (unsigned long long)(q_st_elems * 2)},
            {d_live_k, d_s0_k, (unsigned long long)(k_st_elems * 2)},
            {d_live_v, d_s0_v, (unsigned long long)(v_st_elems * 2)},
            {d_live_s, d_s0_s, (unsigned long long)(ssm_elems * 4)},
        };
        const size_t max_b = std::max({q_st_elems * 2, k_st_elems * 2, v_st_elems * 2, ssm_elems * 4});
        cchk(cudaMemcpy(d_desc, descs, 4 * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice));

        // Reference pass with full history recording
        nc_gdp_conv1d_silu_qkv(d_pq, d_qc, d_ref_q, d_qw, dq, d_pk, d_kc, d_ref_k, d_kw, dk,
                               d_pv, d_vc, d_ref_v, d_vw, dv, Vlen, 0, d_ref_qh, d_ref_kh, d_ref_vh);
        nc_gdp_recurrence(d_qc, d_kc, d_vc, d_pd, d_pb, d_A_log, d_dt_bias, d_ref_s, d_out,
                          Vlen, H, dk_hd, dv_hd, n_hh, -100.0f, 0, d_ref_sh, true, false);

        // S0 pass: snapshot S0 -> stash inputs -> forward with nullptr hist
        nc_checkpoint_copy(d_desc, 4, max_b, 0);
        nc_gdp_stash_qkvdb(d_pq, d_pk, d_pv, d_pd, d_pb, d_sq, d_sk, d_sv, d_sd, d_sb,
                           Vlen, dq, dk, dv, dd, db, 0);
        nc_gdp_conv1d_silu_qkv(d_pq, d_qc, d_live_q, d_qw, dq, d_pk, d_kc, d_live_k, d_kw, dk,
                               d_pv, d_vc, d_live_v, d_vw, dv, Vlen, 0, nullptr, nullptr, nullptr);
        nc_gdp_recurrence(d_qc, d_kc, d_vc, d_pd, d_pb, d_A_log, d_dt_bias, d_live_s, d_out,
                          Vlen, H, dk_hd, dv_hd, n_hh, -100.0f, 0, nullptr, true, false);
        cchk(cudaDeviceSynchronize());

        auto check_exact = [&](const void* d_got, const void* d_want, size_t nbytes, bool is_f32, float& max_diff) {
            std::vector<uint8_t> g(nbytes), w(nbytes);
            cchk(cudaMemcpy(g.data(), d_got, nbytes, cudaMemcpyDeviceToHost));
            cchk(cudaMemcpy(w.data(), d_want, nbytes, cudaMemcpyDeviceToHost));
            if (is_f32) {
                const float* gf = reinterpret_cast<const float*>(g.data());
                const float* wf = reinterpret_cast<const float*>(w.data());
                for (size_t i = 0; i < nbytes / 4; ++i) max_diff = std::max(max_diff, std::abs(gf[i] - wf[i]));
            }
            return std::equal(g.begin(), g.end(), w.begin());
        };

        // Full accept (k_keep = Vlen = 4): zero rollback, zero replay
        float max_ssm_diff = 0.0f;
        ok = ok && check_exact(d_live_q, d_ref_q, q_st_elems * 2, false, max_ssm_diff);
        ok = ok && check_exact(d_live_k, d_ref_k, k_st_elems * 2, false, max_ssm_diff);
        ok = ok && check_exact(d_live_v, d_ref_v, v_st_elems * 2, false, max_ssm_diff);
        ok = ok && check_exact(d_live_s, d_ref_s, ssm_elems * 4,  true,  max_ssm_diff);

        // Partial rejects: k_keep = 1, 2, 3 (accepted = 0, 1, 2)
        for (int k_keep = 1; k_keep < Vlen; ++k_keep) {
            nc_rollback_copy(d_desc, 4, 0, max_b, 0);
            nc_gdp_conv1d_silu_qkv(d_sq, d_qc, d_live_q, d_qw, dq, d_sk, d_kc, d_live_k, d_kw, dk,
                                   d_sv, d_vc, d_live_v, d_vw, dv, k_keep, 0, nullptr, nullptr, nullptr);
            nc_gdp_recurrence(d_qc, d_kc, d_vc, d_sd, d_sb, d_A_log, d_dt_bias, d_live_s, d_out,
                              k_keep, H, dk_hd, dv_hd, n_hh, -100.0f, 0, nullptr, true, false);
            cchk(cudaDeviceSynchronize());
            const int slot = k_keep - 1;
            ok = ok && check_exact(d_live_q, d_ref_qh + (size_t)slot * q_st_elems, q_st_elems * 2, false, max_ssm_diff);
            ok = ok && check_exact(d_live_k, d_ref_kh + (size_t)slot * k_st_elems, k_st_elems * 2, false, max_ssm_diff);
            ok = ok && check_exact(d_live_v, d_ref_vh + (size_t)slot * v_st_elems, v_st_elems * 2, false, max_ssm_diff);
            ok = ok && check_exact(d_live_s, d_ref_sh + (size_t)slot * ssm_elems,  ssm_elems * 4,  true,  max_ssm_diff);
        }
        std::printf("[PASS/CHECK] Wave 3 S0 GDP checkpoint + partial-reject replay (k_keep=1..4): max_diff=%.1e %s\n",
                    max_ssm_diff, ok ? "OK" : "FAIL");
    }

    cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw); cudaFree(d_A_log); cudaFree(d_dt_bias);
    cudaFree(d_pq); cudaFree(d_pk); cudaFree(d_pv); cudaFree(d_pd); cudaFree(d_pb);
    cudaFree(d_qc); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_out);
    cudaFree(d_ref_q); cudaFree(d_ref_k); cudaFree(d_ref_v); cudaFree(d_ref_s);
    cudaFree(d_ref_qh); cudaFree(d_ref_kh); cudaFree(d_ref_vh); cudaFree(d_ref_sh);
    cudaFree(d_s0_q); cudaFree(d_s0_k); cudaFree(d_s0_v); cudaFree(d_s0_s);
    cudaFree(d_live_q); cudaFree(d_live_k); cudaFree(d_live_v); cudaFree(d_live_s);
    cudaFree(d_sq); cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_sd); cudaFree(d_sb);
    cudaFree(d_desc);
    return ok;
}


static uint16_t w4_f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void w4_pack_q8_0_row(const float* src, uint8_t* dst, int K) {
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const float* p = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(p[i]));
        float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        uint16_t d16 = w4_f32_to_f16(d);
        // Recompute exact decoded d for packing consistency
        float d_exact = nc_dq::fp16_to_f32(d16);
        float inv_d = (d_exact > 1e-30f) ? (1.0f / d_exact) : 0.0f;
        uint8_t* bp = dst + (size_t)b * 34u;
        bp[0] = (uint8_t)(d16 & 0xFFu);
        bp[1] = (uint8_t)(d16 >> 8);
        for (int i = 0; i < 32; ++i) {
            int q = (int)std::lrintf(p[i] * inv_d);
            q = std::clamp(q, -127, 127);
            bp[2 + i] = (uint8_t)(int8_t)q;
        }
    }
}

static bool test_wave4_mtp_gpu_drafter() {
    bool ok = true;
    cudaStream_t g_stream = nullptr;
    if (cudaStreamCreate(&g_stream) != cudaSuccess) {
        std::printf("[FAIL] Wave 4 cudaStreamCreate failed\n");
        return false;
    }
    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(g_stream);
        std::printf("[FAIL] Wave 4 cublasCreate failed\n");
        return false;
    }

    // ---- 1. VRAM-Masked MTP Router Top-K + < K Safety Fallback ----
    {
        const int T = 4, E = 512, K = 8;
        const float routed_scale = 2.5f;
        std::mt19937 rng(40401);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> h_logits((size_t)T * E);
        std::vector<float> h_biases(E);
        for (int i = 0; i < T * E; ++i) h_logits[i] = nd(rng);
        for (int e = 0; e < E; ++e) h_biases[e] = 0.1f * nd(rng);

        // 128 hot experts (e % 4 == 1); make cold experts artificially huge so unmasked would pick cold!
        std::vector<int16_t> h_e2s(E, -1);
        int slot_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if ((e & 3) == 1) h_e2s[e] = (int16_t)(slot_cnt++);
            else {
                for (int t = 0; t < T; ++t) h_logits[(size_t)t * E + e] += 12.0f;
            }
        }

        float* d_logits = nullptr;
        float* d_biases = nullptr;
        int32_t* d_tids = nullptr;
        float* d_twts = nullptr;
        int16_t* d_e2s = nullptr;
        cudaMalloc(&d_logits, (size_t)T * E * sizeof(float));
        cudaMalloc(&d_biases, (size_t)E * sizeof(float));
        cudaMalloc(&d_tids, (size_t)T * K * sizeof(int32_t));
        cudaMalloc(&d_twts, (size_t)T * K * sizeof(float));
        cudaMalloc(&d_e2s, (size_t)E * sizeof(int16_t));

        cudaMemcpyAsync(d_logits, h_logits.data(), (size_t)T * E * sizeof(float), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_biases, h_biases.data(), (size_t)E * sizeof(float), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_e2s, h_e2s.data(), (size_t)E * sizeof(int16_t), cudaMemcpyHostToDevice, g_stream);

        nc_moe_router_topk_masked(d_logits, d_biases, d_tids, d_twts, d_e2s,
                                  T, E, K, routed_scale, true, g_stream);
        std::vector<int32_t> got_ids((size_t)T * K);
        std::vector<float> got_wts((size_t)T * K);
        cudaMemcpyAsync(got_ids.data(), d_tids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g_stream);
        cudaMemcpyAsync(got_wts.data(), d_twts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g_stream);
        cudaStreamSynchronize(g_stream);

        bool router_ok = true;
        for (int t = 0; t < T; ++t) {
            float wsum = 0.0f;
            std::set<int> seen;
            // Reference CPU top-K over hot experts only
            std::vector<std::pair<float, int>> cands;
            for (int e = 0; e < E; ++e) {
                if (h_e2s[e] < 0) continue;
                float sc = 1.0f / (1.0f + std::exp(-h_logits[(size_t)t * E + e]));
                cands.push_back({sc + h_biases[e], e});
            }
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (int k = 0; k < K; ++k) {
                const int id = got_ids[(size_t)t * K + k];
                const float w = got_wts[(size_t)t * K + k];
                if (id < 0 || id >= E || h_e2s[id] < 0 || !std::isfinite(w) || w <= 0.0f || !seen.insert(id).second) {
                    router_ok = false;
                }
                if (id != cands[(size_t)k].second) router_ok = false;
                wsum += w;
            }
            if (std::abs(wsum - routed_scale) > 1e-4f) router_ok = false;
        }

        // < K hot-slot safety fallback check (only 4 < K=8 hot slots -> must fall back to unmasked top-K!)
        std::vector<int16_t> h_e2s_few(E, -1);
        for (int s = 0; s < 4; ++s) h_e2s_few[s * 17 + 1] = (int16_t)s;
        cudaMemcpyAsync(d_e2s, h_e2s_few.data(), (size_t)E * sizeof(int16_t), cudaMemcpyHostToDevice, g_stream);
        nc_moe_router_topk_masked(d_logits, d_biases, d_tids, d_twts, d_e2s,
                                  T, E, K, routed_scale, true, g_stream);
        std::vector<int32_t> fb_ids((size_t)T * K);
        std::vector<float> fb_wts((size_t)T * K);
        cudaMemcpyAsync(fb_ids.data(), d_tids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g_stream);
        cudaMemcpyAsync(fb_wts.data(), d_twts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g_stream);
        cudaStreamSynchronize(g_stream);

        for (int t = 0; t < T; ++t) {
            float wsum = 0.0f;
            int cold_picked = 0;
            std::set<int> seen;
            for (int k = 0; k < K; ++k) {
                const int id = fb_ids[(size_t)t * K + k];
                const float w = fb_wts[(size_t)t * K + k];
                if (id < 0 || id >= E || !std::isfinite(w) || w <= 0.0f || !seen.insert(id).second) router_ok = false;
                if (h_e2s_few[id] < 0) cold_picked++;
                wsum += w;
            }
            if (cold_picked < 4 || std::abs(wsum - routed_scale) > 1e-4f) router_ok = false;
        }
        std::printf("[%s] Wave 4 VRAM-masked MTP router top-K + <K safety fallback\n", router_ok ? "PASS" : "FAIL");
        ok &= router_ok;

        cudaFree(d_logits); cudaFree(d_biases); cudaFree(d_tids); cudaFree(d_twts); cudaFree(d_e2s);
    }

    // ---- 2. Indexed LM-Head GEMV + Argmax/Margin Parity (Q8_0 & BF16) + Dynamic ID 172655 Recall ----
    {
        // Q8_0: W_N = 180000, K = 64 -> ~11.7 MiB VRAM (well under 24 MiB)
        const int W_N = 180000, K = 64, V_fast = 1280;
        const size_t row_b = nc_qtype_row_bytes(NcQuantType::Q8_0, K);
        std::mt19937 rng(40402);
        std::normal_distribution<float> nd(0.0f, 0.25f);

        std::vector<float> h_A_f32(K);
        std::vector<uint16_t> h_A_bf16(K);
        for (int i = 0; i < K; ++i) {
            h_A_f32[i] = (i & 1) ? -0.35f : 0.45f;
            h_A_bf16[i] = f32_to_bf16(h_A_f32[i]);
        }

        std::vector<uint8_t> h_W_q8((size_t)W_N * row_b);
        std::vector<float> tmp_row(K);
        // Generate small random rows for 0..V_fast-1 and row 172655 (plus filler pattern for others)
        std::vector<uint8_t> fill_row(row_b);
        for (int i = 0; i < K; ++i) tmp_row[i] = 0.01f * std::sin((float)i);
        w4_pack_q8_0_row(tmp_row.data(), fill_row.data(), K);
        for (int r = 0; r < W_N; ++r) {
            std::memcpy(h_W_q8.data() + (size_t)r * row_b, fill_row.data(), row_b);
        }
        auto set_row = [&](int r, float scale) {
            for (int i = 0; i < K; ++i) tmp_row[i] = nd(rng) * 0.2f + scale * h_A_f32[i];
            w4_pack_q8_0_row(tmp_row.data(), h_W_q8.data() + (size_t)r * row_b, K);
        };
        for (int r = 0; r < 1024; ++r) set_row(r, 0.0f);

        // Dynamic context tokens at [1024..1279], injecting target token 172655 at slot 1150!
        std::vector<int32_t> h_vocab_ids(V_fast);
        for (int i = 0; i < 1024; ++i) h_vocab_ids[i] = i;
        for (int i = 1024; i < V_fast; ++i) {
            int tid = 50000 + (i - 1024) * 37;
            h_vocab_ids[i] = tid;
            set_row(tid, 0.0f);
        }
        const int target_slot = 1150;
        const int target_id = 172655;
        h_vocab_ids[target_slot] = target_id;
        set_row(target_id, 2.0f);  // Strongly aligned -> guaranteed top-1 winner with large margin!

        uint8_t* d_W = nullptr;
        __nv_bfloat16* d_A = nullptr;
        uint8_t* d_act_q8 = nullptr;
        int32_t* d_vocab_ids = nullptr;
        float* d_logits_idx = nullptr;
        float* d_logits_full = nullptr;
        int32_t* d_pkt = nullptr;
        int32_t* d_out_id = nullptr;
        float* d_scratch = nullptr;
        cudaMalloc(&d_W, h_W_q8.size());
        cudaMalloc(&d_A, (size_t)K * sizeof(__nv_bfloat16));
        cudaMalloc(&d_act_q8, nc_act_img_col_bytes(K));
        cudaMalloc(&d_vocab_ids, (size_t)V_fast * sizeof(int32_t));
        cudaMalloc(&d_logits_idx, (size_t)V_fast * sizeof(float));
        cudaMalloc(&d_logits_full, (size_t)W_N * sizeof(float));
        cudaMalloc(&d_pkt, 2 * sizeof(int32_t));
        cudaMalloc(&d_out_id, sizeof(int32_t));
        cudaMalloc(&d_scratch, 64 * sizeof(float));

        cudaMemcpyAsync(d_W, h_W_q8.data(), h_W_q8.size(), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_A, h_A_bf16.data(), (size_t)K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_vocab_ids, h_vocab_ids.data(), (size_t)V_fast * sizeof(int32_t), cudaMemcpyHostToDevice, g_stream);

        NcLinearWeight W{};
        W.qtype = NcQuantType::Q8_0;
        W.raw = d_W;
        W.N = W_N;
        W.K = K;

        nc_lm_head_indexed_gemv_f32(d_A, W, d_vocab_ids, d_logits_idx, V_fast, d_act_q8, g_stream);
        nc_linear_f32(cublas, d_A, W, d_logits_full, 1, nullptr, g_stream, nullptr, d_act_q8, 0);
        nc_argmax_margin_f32(d_logits_idx, V_fast, d_pkt, d_scratch, g_stream, d_vocab_ids, d_out_id);

        std::vector<float> got_idx(V_fast), got_full(W_N);
        int32_t h_pkt[2] = {}, h_out_id = -1;
        cudaMemcpyAsync(got_idx.data(), d_logits_idx, (size_t)V_fast * sizeof(float), cudaMemcpyDeviceToHost, g_stream);
        cudaMemcpyAsync(got_full.data(), d_logits_full, (size_t)W_N * sizeof(float), cudaMemcpyDeviceToHost, g_stream);
        cudaMemcpyAsync(h_pkt, d_pkt, sizeof(h_pkt), cudaMemcpyDeviceToHost, g_stream);
        cudaMemcpyAsync(&h_out_id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost, g_stream);
        cudaStreamSynchronize(g_stream);

        float max_diff = 0.0f;
        float top1 = -FLT_MAX, top2 = -FLT_MAX;
        int ref_best_id = -1;
        for (int i = 0; i < V_fast; ++i) {
            const int rid = h_vocab_ids[i];
            const float ref_v = got_full[(size_t)rid];
            max_diff = std::max(max_diff, std::abs(got_idx[(size_t)i] - ref_v));
            if (ref_v > top1) { top2 = top1; top1 = ref_v; ref_best_id = rid; }
            else if (ref_v > top2) { top2 = ref_v; }
        }
        float got_margin = 0.0f;
        std::memcpy(&got_margin, &h_pkt[1], sizeof(float));
        bool head_ok = (max_diff < 1e-4f) &&
                       (ref_best_id == target_id) &&
                       (h_pkt[0] == target_id) &&
                       (h_out_id == target_id) &&
                       (std::abs(got_margin - (top1 - top2)) < 1e-4f) &&
                       (got_margin > 1.0f);

        cudaFree(d_W); cudaFree(d_A); cudaFree(d_act_q8); cudaFree(d_vocab_ids);
        cudaFree(d_logits_idx); cudaFree(d_logits_full); cudaFree(d_pkt); cudaFree(d_out_id); cudaFree(d_scratch);

        // Also verify BF16 indexed LM-head GEMV parity
        const int BN = 2048, BK = 256, BV = 640;
        std::vector<uint16_t> h_bf_W((size_t)BN * BK);
        std::vector<uint16_t> h_bf_A(BK);
        std::vector<int32_t> h_bf_ids(BV);
        for (int i = 0; i < BK; ++i) h_bf_A[i] = f32_to_bf16(nd(rng));
        for (int i = 0; i < BN * BK; ++i) h_bf_W[i] = f32_to_bf16(nd(rng));
        for (int i = 0; i < BV; ++i) h_bf_ids[i] = (i * 3 + 7) % BN;

        __nv_bfloat16 *d_bf_W = nullptr, *d_bf_A = nullptr;
        int32_t* d_bf_ids = nullptr;
        float *d_bf_idx = nullptr, *d_bf_full = nullptr;
        cudaMalloc(&d_bf_W, h_bf_W.size() * 2);
        cudaMalloc(&d_bf_A, (size_t)BK * 2);
        cudaMalloc(&d_bf_ids, (size_t)BV * 4);
        cudaMalloc(&d_bf_idx, (size_t)BV * 4);
        cudaMalloc(&d_bf_full, (size_t)BN * 4);
        cudaMemcpyAsync(d_bf_W, h_bf_W.data(), h_bf_W.size() * 2, cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_bf_A, h_bf_A.data(), (size_t)BK * 2, cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_bf_ids, h_bf_ids.data(), (size_t)BV * 4, cudaMemcpyHostToDevice, g_stream);

        NcLinearWeight Wbf{};
        Wbf.qtype = NcQuantType::BF16;
        Wbf.bf16 = d_bf_W;
        Wbf.N = BN;
        Wbf.K = BK;
        nc_lm_head_indexed_gemv_f32(d_bf_A, Wbf, d_bf_ids, d_bf_idx, BV, nullptr, g_stream);
        nc_linear_f32(cublas, d_bf_A, Wbf, d_bf_full, 1, nullptr, g_stream);
        std::vector<float> bf_got(BV), bf_full(BN);
        cudaMemcpyAsync(bf_got.data(), d_bf_idx, (size_t)BV * 4, cudaMemcpyDeviceToHost, g_stream);
        cudaMemcpyAsync(bf_full.data(), d_bf_full, (size_t)BN * 4, cudaMemcpyDeviceToHost, g_stream);
        cudaStreamSynchronize(g_stream);
        float bf_max_diff = 0.0f;
        for (int i = 0; i < BV; ++i) bf_max_diff = std::max(bf_max_diff, std::abs(bf_got[i] - bf_full[h_bf_ids[i]]));
        head_ok &= (bf_max_diff < 1e-4f);
        cudaFree(d_bf_W); cudaFree(d_bf_A); cudaFree(d_bf_ids); cudaFree(d_bf_idx); cudaFree(d_bf_full);

        std::printf("[%s] Wave 4 indexed LM-head GEMV + argmax/margin parity (Q8_0 max_diff=%.2e, BF16 max_diff=%.2e, id=%d)\n",
                    head_ok ? "PASS" : "FAIL", max_diff, bf_max_diff, h_out_id);
        ok &= head_ok;
    }

    // ---- 3. On-GPU tok_embeddings Device-ID Gather Parity (Q8_0 & BF16) ----
    {
        const int V = 64, H = 512;
        std::mt19937 rng(40403);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const size_t q8_rb = nc_qtype_row_bytes(NcQuantType::Q8_0, H);
        std::vector<uint8_t> h_emb_q8((size_t)V * q8_rb);
        std::vector<uint16_t> h_emb_bf16((size_t)V * H);
        std::vector<float> tmp(H);
        for (int v = 0; v < V; ++v) {
            for (int i = 0; i < H; ++i) {
                tmp[i] = nd(rng);
                h_emb_bf16[(size_t)v * H + i] = f32_to_bf16(tmp[i]);
            }
            w4_pack_q8_0_row(tmp.data(), h_emb_q8.data() + (size_t)v * q8_rb, H);
        }

        uint8_t* d_emb_q8 = nullptr;
        uint8_t* d_emb_bf = nullptr;
        int32_t* d_ids = nullptr;
        __nv_bfloat16* d_out = nullptr;
        cudaMalloc(&d_emb_q8, h_emb_q8.size());
        cudaMalloc(&d_emb_bf, h_emb_bf16.size() * 2);
        cudaMalloc(&d_ids, 4 * sizeof(int32_t));
        cudaMalloc(&d_out, (size_t)H * sizeof(__nv_bfloat16));
        const int32_t test_ids[4] = {3, 47, 0, 63};
        cudaMemcpyAsync(d_emb_q8, h_emb_q8.data(), h_emb_q8.size(), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_emb_bf, h_emb_bf16.data(), h_emb_bf16.size() * 2, cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_ids, test_ids, sizeof(test_ids), cudaMemcpyHostToDevice, g_stream);

        bool emb_ok = true;
        float max_q8_diff = 0.0f, max_bf_diff = 0.0f;
        std::vector<float> ref_f32(H);
        std::vector<uint16_t> got_bf(H);
        for (int slot = 0; slot < 4; ++slot) {
            nc_gather_tok_emb(d_emb_q8, NcQuantType::Q8_0, q8_rb, d_ids, slot, 0, d_out, H, V, g_stream);
            cudaMemcpyAsync(got_bf.data(), d_out, (size_t)H * 2, cudaMemcpyDeviceToHost, g_stream);
            cudaStreamSynchronize(g_stream);
            nc_dq::dequant_row_f32(NcQuantType::Q8_0, h_emb_q8.data() + (size_t)test_ids[slot] * q8_rb, ref_f32.data(), H);
            for (int i = 0; i < H; ++i) {
                uint16_t ref_bf = nc_dq::f32_to_bf16_rn(ref_f32[(size_t)i]);
                if (got_bf[(size_t)i] != ref_bf) {
                    max_q8_diff = std::max(max_q8_diff, std::abs(bf16_to_f32(got_bf[(size_t)i]) - bf16_to_f32(ref_bf)));
                }
            }

            nc_gather_tok_emb(d_emb_bf, NcQuantType::BF16, (size_t)H * 2, d_ids, slot, 0, d_out, H, V, g_stream);
            cudaMemcpyAsync(got_bf.data(), d_out, (size_t)H * 2, cudaMemcpyDeviceToHost, g_stream);
            cudaStreamSynchronize(g_stream);
            for (int i = 0; i < H; ++i) {
                uint16_t ref_bf = h_emb_bf16[(size_t)test_ids[slot] * H + i];
                if (got_bf[(size_t)i] != ref_bf) {
                    max_bf_diff = std::max(max_bf_diff, std::abs(bf16_to_f32(got_bf[(size_t)i]) - bf16_to_f32(ref_bf)));
                }
            }
        }
        emb_ok = (max_q8_diff == 0.0f) && (max_bf_diff == 0.0f);
        std::printf("[%s] Wave 4 on-GPU tok_emb gather parity (Q8_0 max_diff=%.2e, BF16 max_diff=%.2e)\n",
                    emb_ok ? "PASS" : "FAIL", max_q8_diff, max_bf_diff);
        ok &= emb_ok;

        cudaFree(d_emb_q8); cudaFree(d_emb_bf); cudaFree(d_ids); cudaFree(d_out);
    }

    cublasDestroy(cublas);
    cudaStreamDestroy(g_stream);
    return ok;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool cpu_only = false;
    bool wave2_only = false;
    bool wave3_only = false;
    bool wave4_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
        if (std::strcmp(argv[i], "--wave2-only") == 0) wave2_only = true;
        if (std::strcmp(argv[i], "--wave3-only") == 0) wave3_only = true;
        if (std::strcmp(argv[i], "--wave4-only") == 0) wave4_only = true;
    }
    bool ok = true;
    if (wave4_only) {
        ok &= test_wave4_mtp_gpu_drafter();
        std::printf("WAVE 4 UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (wave3_only) {
        ok &= test_wave3_s0_gdp_parity();
        std::printf("WAVE 3 UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (wave2_only) {
        ok &= test_wave2_split_dispatch();
        std::printf("WAVE 2 UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (cpu_only) {
        ok &= test_auto_cpu_threads();
        ok &= test_f32_to_bf16_cpu();
        ok &= test_grouped_cpu_mxfp4();
        ok &= test_cpu_mxfp4_wave1_parity();
        ok &= test_cpu_mxfp4_prequant_q8_parity();
        ok &= test_cpu_mxfp4_cold_bench();
        ok &= test_s3fifo_cache_controller();
        std::printf("ALL CPU UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    ok &= test_auto_cpu_threads();
    ok &= test_f32_to_bf16_cpu();
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_gdp_warp_fast_paths();
    ok &= test_gdp_wy_prefill_parity();
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_fp8_block32_linear();
    ok &= test_prefill_bf16_f16_linear();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_kquant_cuda_and_cpu_parity();
    ok &= test_fused_q8_epilogues();
    ok &= test_mqa16_and_256k_dsa_topk();
    ok &= test_mqa_tiled_tc_parity();
    ok &= test_peer_direct_signal_mxfp4();
    ok &= test_q8_1_subnormal_zero();
    ok &= test_mxfp4_w1_grouped_non_mult16();
    ok &= test_router_topk_nonfinite_logits();
    ok &= test_prefix_kv_invalidation();
    ok &= test_elastic_vmm();
    ok &= test_eprof_peer_interleave_placement();
    ok &= test_gpu_sampling();
    ok &= test_compact_sampling_parity();
    ok &= test_gumbel_top_draw_clamp();
    ok &= test_mxfp4_tc_grouped_parity();
    ok &= test_mxfp4_simt_grouped_parity();
    ok &= test_mmproj_gguf();
    ok &= test_dsa_indexer_tc_parity();
    ok &= test_dense_bf16_prefill_cache();
    ok &= test_dsa_kv_quant_parity();
    ok &= test_mtp_spec_sampling_single_step();
    ok &= test_mtp_spec_sampling_chain();
    ok &= test_tekken_consecutive_turns();
    ok &= test_tekken_available_tools_placement();
    ok &= test_http_json_escape_utf8();
    ok &= test_peer_link_decision();
    ok &= test_max_verify_drafts();
    ok &= test_rollback_copy();
    ok &= test_prefix_split_pos();
    ok &= test_decode_serve_path();
    ok &= test_cpu_mxfp4_wave1_parity();
    ok &= test_cpu_mxfp4_prequant_q8_parity();
    ok &= test_cpu_mxfp4_cold_bench();
    ok &= test_wave2_split_dispatch();
    ok &= test_s3fifo_cache_controller();
    ok &= test_wave3_s0_gdp_parity();
    ok &= test_wave4_mtp_gpu_drafter();
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
