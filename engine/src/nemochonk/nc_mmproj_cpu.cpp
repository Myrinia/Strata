// engine/src/nemochonk/nc_mmproj_cpu.cpp - Pure CPU (OpenBLAS + OpenMP) kernels for Pixtral vision encoder.
#include "nc_mmproj_cpu.hpp"

#include <cblas.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace strata::nemochonk {

void nc_mmproj_cpu_set_threads(int threads) {
    int n = threads > 0 ? threads : std::min(10, std::max(1, omp_get_num_procs()));
    n = std::max(1, std::min(n, std::max(1, omp_get_num_procs())));
    openblas_set_num_threads(n);
    omp_set_num_threads(n);
}

void nc_mmproj_cpu_f16_to_f32(const uint16_t* src, float* dst, size_t n) {
    const int64_t n8 = (int64_t)(n / 8);
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n8; ++k) {
        const int64_t i = k * 8;
        __m128i h = _mm_loadu_si128((const __m128i*)(src + i));
        __m256 f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, f);
    }
    for (size_t j = (size_t)n8 * 8; j < n; ++j) {
        dst[j] = _cvtsh_ss(src[j]);
    }
}

void nc_mmproj_cpu_bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        uint32_t u = (uint32_t)src[i] << 16;
        std::memcpy(&dst[i], &u, 4);
    }
}

void nc_mmproj_cpu_bicubic(const uint8_t* rgb, int src_w, int src_h, int dst_w, int dst_h,
                           const float* mean, const float* stdv, float* img) {
    struct Tap { int p[4]; float w[4]; };
    auto make_taps = [](int n, int m) {
        std::vector<Tap> t((size_t)m);
        constexpr float A = -0.75f;
        for (int i = 0; i < m; ++i) {
            const double z = (i + 0.5) * ((double)n / m) - 0.5;
            const int b0 = (int)std::floor(z);
            const float x = (float)(z - b0), y = 1.0f - x;
            for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
            float* w = t[(size_t)i].w;
            w[0] = A * x * y * y;
            w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
            w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
            w[3] = 1 - w[0] - w[1] - w[2];
        }
        return t;
    };
    const auto TX = make_taps(src_w, dst_w);
    const auto TY = make_taps(src_h, dst_h);
    const float inv255 = 1.0f / 255.0f;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < dst_h; ++y) {
        const Tap& ty = TY[(size_t)y];
        for (int x = 0; x < dst_w; ++x) {
            const Tap& tx = TX[(size_t)x];
            for (int c = 0; c < 3; ++c) {
                float v = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const size_t row_off = (size_t)ty.p[j] * src_w;
                    const float wy = ty.w[j];
                    for (int i = 0; i < 4; ++i) {
                        v += (float)rgb[(row_off + tx.p[i]) * 3 + c] * (tx.w[i] * wy);
                    }
                }
                img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] = (v * inv255 - mean[c]) / stdv[c];
            }
        }
    }
}

void nc_mmproj_cpu_patch_embed(const float* img, const float* patch_embd,
                               int dst_h, int dst_w, int ps, int nh, int nw, int H, float* x) {
    const int N = nh * nw;
    const int patch_elems = 3 * ps * ps;
    std::vector<float> patches((size_t)N * patch_elems);

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < N; ++p) {
        const int py = p / nw;
        const int px = p % nw;
        float* dst = patches.data() + (size_t)p * patch_elems;
        for (int c = 0; c < 3; ++c) {
            for (int ky = 0; ky < ps; ++ky) {
                const float* im_row = img + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                std::memcpy(dst + ((size_t)c * ps + ky) * ps, im_row, (size_t)ps * sizeof(float));
            }
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                N, H, patch_elems,
                1.0f, patches.data(), patch_elems,
                patch_embd, patch_elems,
                0.0f, x, H);
}

void nc_mmproj_cpu_rmsnorm(float* x, const float* w, int rows, int dim, float eps) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        float* row = x + (size_t)r * dim;
        double ss = 0.0;
        for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
        const float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
        for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
    }
}

void nc_mmproj_cpu_rope2d(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
    const int half = hd / 2;
    #pragma omp parallel for schedule(static)
    for (int tok = 0; tok < N; ++tok) {
        const float* c = rcos + (size_t)tok * hd;
        const float* s = rsin + (size_t)tok * hd;
        for (int h = 0; h < n_heads; ++h) {
            float* v = t + ((size_t)tok * n_heads + h) * hd;
            for (int i = 0; i < half; ++i) {
                const float x0 = v[2 * i];
                const float x1 = v[2 * i + 1];
                v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
            }
        }
    }
}

void nc_mmproj_cpu_gemm_nt(const float* A, const float* B, float* C, int M, int N, int K, float alpha) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K,
                alpha, A, K,
                B, K,
                0.0f, C, N);
}

void nc_mmproj_cpu_attn(const float* q, const float* k, const float* v,
                        int N, int n_heads, int hd, float inv_sqrt_d, float* attn_out) {
    const int H = n_heads * hd;
    std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
    std::vector<float> scores((size_t)N * N);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int h = 0; h < n_heads; ++h) {
        for (int i = 0; i < N; ++i) {
            std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
            std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
            std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
        }
    }

    for (int h = 0; h < n_heads; ++h) {
        const size_t hoff = (size_t)h * N * hd;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    N, N, hd,
                    inv_sqrt_d, qh.data() + hoff, hd,
                    kh.data() + hoff, hd,
                    0.0f, scores.data(), N);

        #pragma omp parallel for schedule(static)
        for (int r = 0; r < N; ++r) {
            float* rowp = scores.data() + (size_t)r * N;
            float mx = -1e30f;
            for (int j = 0; j < N; ++j) {
                if (rowp[j] > mx) mx = rowp[j];
            }
            float se = 0.0f;
            for (int j = 0; j < N; ++j) {
                float e = std::exp(rowp[j] - mx);
                rowp[j] = e;
                se += e;
            }
            const float isum = 1.0f / std::max(se, 1e-12f);
            for (int j = 0; j < N; ++j) rowp[j] *= isum;
        }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    N, hd, N,
                    1.0f, scores.data(), N,
                    vh.data() + hoff, hd,
                    0.0f, oh.data() + hoff, hd);
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int h = 0; h < n_heads; ++h) {
        for (int i = 0; i < N; ++i) {
            std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
        }
    }
}

void nc_mmproj_cpu_silu_mul(const float* gate, const float* up, float* out, size_t n) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

void nc_mmproj_cpu_add_inplace(float* dst, const float* src, size_t n) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        dst[i] += src[i];
    }
}

void nc_mmproj_cpu_gelu_inplace(float* x, size_t n) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
    }
}

void nc_mmproj_cpu_patch_merger(const float* x, const float* w, int nh, int nw, int sm, int H, float* merged) {
    const int mh = nh / sm;
    const int mw = nw / sm;
    const int M = mh * mw;
    const int merge_in_dim = sm * sm * H;
    std::vector<float> cat_all((size_t)M * merge_in_dim);

    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const int my = m / mw;
        const int mx = m % mw;
        float* cat = cat_all.data() + (size_t)m * merge_in_dim;
        for (int c = 0; c < H; ++c) {
            for (int dy = 0; dy < sm; ++dy) {
                for (int dx = 0; dx < sm; ++dx) {
                    const float* src = x + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                    cat[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                }
            }
        }
    }

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, H, merge_in_dim,
                1.0f, cat_all.data(), merge_in_dim,
                w, merge_in_dim,
                0.0f, merged, H);
}

} // namespace strata::nemochonk
