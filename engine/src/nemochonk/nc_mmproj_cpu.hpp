// engine/src/nemochonk/nc_mmproj_cpu.hpp - Pure CPU (OpenBLAS + OpenMP) kernels for Pixtral vision encoder.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::nemochonk {

void nc_mmproj_cpu_set_threads(int threads);
void nc_mmproj_cpu_f16_to_f32(const uint16_t* src, float* dst, size_t n);
void nc_mmproj_cpu_bf16_to_f32(const uint16_t* src, float* dst, size_t n);
void nc_mmproj_cpu_bicubic(const uint8_t* rgb, int src_w, int src_h, int dst_w, int dst_h,
                           const float* mean, const float* stdv, float* img);
void nc_mmproj_cpu_patch_embed(const float* img, const float* patch_embd,
                               int dst_h, int dst_w, int ps, int nh, int nw, int H, float* x);
void nc_mmproj_cpu_rmsnorm(float* x, const float* w, int rows, int dim, float eps);
void nc_mmproj_cpu_rope2d(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin);
void nc_mmproj_cpu_gemm_nt(const float* A, const float* B, float* C, int M, int N, int K, float alpha);
void nc_mmproj_cpu_attn(const float* q, const float* k, const float* v,
                        int N, int n_heads, int hd, float inv_sqrt_d, float* attn_out);
void nc_mmproj_cpu_silu_mul(const float* gate, const float* up, float* out, size_t n);
void nc_mmproj_cpu_add_inplace(float* dst, const float* src, size_t n);
void nc_mmproj_cpu_gelu_inplace(float* x, size_t n);
void nc_mmproj_cpu_patch_merger(const float* x, const float* w, int nh, int nw, int sm, int H, float* merged);

} // namespace strata::nemochonk
