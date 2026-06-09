#pragma once
#include "llm_types.h"
#include <cstdint>

// ─────────────────────────────────────────────
//  Low-level tensor operations
//  All hot paths use ARM NEON SIMD.
// ─────────────────────────────────────────────

// ── Dequantise & matrix-vector multiply ──────
//  y[rows] += W[rows × cols/Q] * x[cols]
//  W is stored as Q4_0 blocks (one block per QK4_0 = 32 cols)
void matvec_q4_0(const block_q4_0* W, const float* x, float* y,
                 int64_t rows, int64_t cols, int n_threads = 4);

// Q4_K_M variant
void matvec_q4_K(const block_q4_K* W, const float* x, float* y,
                 int64_t rows, int64_t cols, int n_threads = 4);

// F16 (used for small projection matrices and norms)
void matvec_f16(const fp16_t* W, const float* x, float* y,
                int64_t rows, int64_t cols);

// ── RMS Norm ──────────────────────────────────
//  out[i] = x[i] / rms(x) * weight[i]
void rms_norm(const float* x, const float* weight, float* out, int64_t n, float eps = 1e-5f);

// ── Softmax (in-place) ────────────────────────
void softmax_inplace(float* x, int64_t n);

// ── SwiGLU activation ─────────────────────────
//  gate * silu(gate)  applied element-wise
void swiglu_inplace(float* gate, const float* up, float* out, int64_t n);

// ── Rotary positional embedding (RoPE) ───────
//  Applied to Q and K tensors in-place.
//  n_heads: number of heads; head_dim: dimension per head.
//  pos: token position in sequence.
void rope_inplace(float* qkv, int64_t n_heads, int64_t head_dim, int64_t pos,
                  float theta = 500000.0f);

// ── Scaled dot-product attention (single head) ─
//  q[head_dim], k[seq_len × head_dim], v[seq_len × head_dim]
//  out[head_dim] – single head output
void sdp_attention(const float* q, const float* k, const float* v,
                   float* out, float* attn_scratch,
                   int64_t head_dim, int64_t seq_len, float scale);

// ── Residual add ──────────────────────────────
void residual_add(float* dst, const float* src, int64_t n);

// ── Fp32 copy helpers ─────────────────────────
void f32_zero(float* dst, int64_t n);
void f32_copy(float* dst, const float* src, int64_t n);
