#include "include/ops.h"
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <pthread.h>
#include <algorithm>
#include <android/log.h>

// ─────────────────────────────────────────────
//  Parallel matrix-vector multiply work queue
// ─────────────────────────────────────────────
struct MatvecJob {
    const void* W;
    const float* x;
    float*       y;
    int64_t      row_start, row_end, cols;
    GGMLType     wtype;
};

static thread_local MatvecJob tl_job;

// ─────────────────────────────────────────────
//  Q4_0 – single row dot product (ARM NEON)
//  Returns dot product of one Q4_0-quantised row with fp32 vector x.
// ─────────────────────────────────────────────
// q4_0_row_dot is inlined into q4_0_matvec_neon below; not called directly.

// Simpler, correct scalar implementation used when NEON path is complex
static void q4_0_matvec_scalar(const block_q4_0* W, const float* x, float* y,
                                int64_t rows, int64_t cols) {
    int64_t n_blocks = cols / QK4_0;
    for (int64_t r = 0; r < rows; ++r) {
        const block_q4_0* row = W + r * n_blocks;
        float sum = 0.0f;
        for (int64_t b = 0; b < n_blocks; ++b) {
            float scale = fp16_to_fp32(row[b].d);
            const uint8_t* qs = row[b].qs;
            const float* xb = x + b * QK4_0;
            for (int j = 0; j < QK4_0 / 2; ++j) {
                float w0 = (float)((qs[j] & 0x0F)) - 8.0f;
                float w1 = (float)((qs[j] >>   4)) - 8.0f;
                sum += w0 * xb[j * 2    ] * scale;
                sum += w1 * xb[j * 2 + 1] * scale;
            }
        }
        y[r] += sum;
    }
}

static void q4_0_matvec_neon(const block_q4_0* W, const float* x, float* y,
                              int64_t rows, int64_t cols) {
    int64_t n_blocks = cols / QK4_0;
    for (int64_t r = 0; r < rows; ++r) {
        const block_q4_0* row = W + r * n_blocks;
        float32x4_t acc = vdupq_n_f32(0.0f);

        for (int64_t b = 0; b < n_blocks; ++b) {
            float scale = fp16_to_fp32(row[b].d);
            const uint8_t* qs = row[b].qs;
            const float*   xb = x + b * QK4_0;

            float32x4_t vscale = vdupq_n_f32(scale);

            for (int j = 0; j < QK4_0 / 8; ++j) {
                // 4 bytes → 8 packed 4-bit values
                uint8x8_t raw = vld1_u8(qs + j * 4);
                uint8x8_t lo4 = vand_u8(raw, vdup_n_u8(0x0F));
                uint8x8_t hi4 = vshr_n_u8(raw, 4);

                int8x8_t  wlo = vsub_s8(vreinterpret_s8_u8(lo4), vdup_n_s8(8));
                int8x8_t  whi = vsub_s8(vreinterpret_s8_u8(hi4), vdup_n_s8(8));

                // interleave lo and hi back (lo goes to even, hi to odd)
                int8x8x2_t interleaved = vzip_s8(wlo, whi);
                int16x8_t  w16 = vmovl_s8(interleaved.val[0]);
                float32x4_t wf_a = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
                float32x4_t wf_b = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));

                float32x4_t xv_a = vld1q_f32(xb + j * 8);
                float32x4_t xv_b = vld1q_f32(xb + j * 8 + 4);

                acc = vmlaq_f32(acc, vmulq_f32(wf_a, vscale), xv_a);
                acc = vmlaq_f32(acc, vmulq_f32(wf_b, vscale), xv_b);
            }
        }
        y[r] += vaddvq_f32(acc);
    }
}

// ─────────────────────────────────────────────
//  Thread-pool matvec wrapper
// ─────────────────────────────────────────────
struct ParallelWork {
    const block_q4_0* W;
    const float*      x;
    float*            y;
    int64_t           rows, cols;
    int               n_threads;
};

static void* matvec_thread(void* arg) {
    auto* job = static_cast<std::pair<ParallelWork*, int>*>(arg);
    ParallelWork* pw = job->first;
    int           tid = job->second;
    delete job;

    int64_t chunk = (pw->rows + pw->n_threads - 1) / pw->n_threads;
    int64_t rstart = tid * chunk;
    int64_t rend   = std::min(rstart + chunk, pw->rows);
    if (rstart >= rend) return nullptr;

    q4_0_matvec_neon(pw->W + rstart * (pw->cols / QK4_0), pw->x, pw->y + rstart,
                     rend - rstart, pw->cols);
    return nullptr;
}

void matvec_q4_0(const block_q4_0* W, const float* x, float* y,
                 int64_t rows, int64_t cols, int n_threads) {
    if (n_threads <= 1 || rows < 64) {
        q4_0_matvec_neon(W, x, y, rows, cols);
        return;
    }

    ParallelWork pw{W, x, y, rows, cols, n_threads};
    std::vector<pthread_t> threads(n_threads - 1);

    for (int t = 1; t < n_threads; ++t) {
        auto* job = new std::pair<ParallelWork*, int>(&pw, t);
        pthread_create(&threads[t - 1], nullptr, matvec_thread, job);
    }

    // Main thread handles chunk 0
    int64_t chunk = (rows + n_threads - 1) / n_threads;
    q4_0_matvec_neon(W, x, y, std::min(chunk, rows), cols);

    for (auto& th : threads) pthread_join(th, nullptr);
}

void matvec_q4_K(const block_q4_K* W, const float* x, float* y,
                 int64_t rows, int64_t cols, int /*n_threads*/) {
    // Q4_K_M dequantisation (scalar, super-block structure)
    int64_t n_sb = cols / QK_K;   // super-blocks per row
    for (int64_t r = 0; r < rows; ++r) {
        const block_q4_K* row = W + r * n_sb;
        float sum = 0.0f;
        for (int64_t sb = 0; sb < n_sb; ++sb) {
            const block_q4_K& blk = row[sb];
            float d    = fp16_to_fp32(blk.d);
            float dmin = fp16_to_fp32(blk.dmin);

            // Unpack 8 sub-block scales/mins from 12 bytes (6-bit packed)
            float sc[8], mn[8];
            const uint8_t* s = blk.scales;
            sc[0] = (s[0] & 0x3F) * d;         mn[0] = (s[4] & 0x0F) * dmin;
            sc[1] = (s[1] & 0x3F) * d;         mn[1] = ((s[4] >> 4) & 0x0F) * dmin;
            sc[2] = (s[2] & 0x3F) * d;         mn[2] = (s[5] & 0x0F) * dmin;
            sc[3] = (s[3] & 0x3F) * d;         mn[3] = ((s[5] >> 4) & 0x0F) * dmin;
            sc[4] = ((s[8]  & 0x0F) | ((s[0] & 0xC0) >> 2)) * d;
            sc[5] = ((s[8]  >> 4)   | ((s[1] & 0xC0) >> 2)) * d;
            sc[6] = ((s[9]  & 0x0F) | ((s[2] & 0xC0) >> 2)) * d;
            sc[7] = ((s[9]  >> 4)   | ((s[3] & 0xC0) >> 2)) * d;
            mn[4] = (s[6] & 0x0F) * dmin;  mn[5] = ((s[6] >> 4) & 0x0F) * dmin;
            mn[6] = (s[7] & 0x0F) * dmin;  mn[7] = ((s[7] >> 4) & 0x0F) * dmin;

            const uint8_t* qs = blk.qs;
            const float* xb = x + sb * QK_K;

            for (int sub = 0; sub < 8; ++sub) {
                float scale = sc[sub], mins = mn[sub];
                int base_w = sub * 32;
                int base_q = sub * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = (qs[base_q + j] & 0x0F) * scale - mins;
                    float w1 = (qs[base_q + j] >>   4) * scale - mins;
                    sum += w0 * xb[base_w + j * 2    ];
                    sum += w1 * xb[base_w + j * 2 + 1];
                }
            }
        }
        y[r] += sum;
    }
}

void matvec_f16(const fp16_t* W, const float* x, float* y, int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; ++r) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        const fp16_t* row = W + r * cols;
        int64_t c = 0;
        for (; c + 4 <= cols; c += 4) {
            // Convert FP16 to FP32 using NEON
            uint16x4_t h4 = vld1_u16(row + c);
            float32x4_t w4 = vcvt_f32_f16(vreinterpret_f16_u16(h4));
            float32x4_t x4 = vld1q_f32(x + c);
            acc = vmlaq_f32(acc, w4, x4);
        }
        float s = vaddvq_f32(acc);
        for (; c < cols; ++c) s += fp16_to_fp32(row[c]) * x[c];
        y[r] += s;
    }
}

// ─────────────────────────────────────────────
//  RMS Norm  (ARM NEON)
// ─────────────────────────────────────────────
void rms_norm(const float* x, const float* weight, float* out, int64_t n, float eps) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        acc = vmlaq_f32(acc, v, v);
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) sum += x[i] * x[i];

    float scale = 1.0f / sqrtf(sum / (float)n + eps);
    float32x4_t vscale = vdupq_n_f32(scale);

    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t w = vld1q_f32(weight + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(v, vscale), w));
    }
    for (; i < n; ++i) out[i] = x[i] * scale * weight[i];
}

// ─────────────────────────────────────────────
//  Softmax (in-place)
// ─────────────────────────────────────────────
void softmax_inplace(float* x, int64_t n) {
    float max_val = x[0];
    for (int64_t i = 1; i < n; ++i) if (x[i] > max_val) max_val = x[i];

    float32x4_t vmax = vdupq_n_f32(max_val);
    float sum = 0.0f;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vsubq_f32(vld1q_f32(x + i), vmax);
        // Approximate exp via polynomial for speed
        // Using expf for correctness; can be replaced with fast_exp
        float tmp[4];
        vst1q_f32(tmp, v);
        for (int k = 0; k < 4; ++k) tmp[k] = expf(tmp[k]);
        float32x4_t ev = vld1q_f32(tmp);
        vst1q_f32(x + i, ev);
        sum += vaddvq_f32(ev);
    }
    for (; i < n; ++i) { x[i] = expf(x[i] - max_val); sum += x[i]; }

    float inv_sum = 1.0f / sum;
    float32x4_t vinv = vdupq_n_f32(inv_sum);
    i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    for (; i < n; ++i) x[i] *= inv_sum;
}

// ─────────────────────────────────────────────
//  SwiGLU:  out = gate * silu(up)
//  silu(x) = x * sigmoid(x)
// ─────────────────────────────────────────────
void swiglu_inplace(float* gate, const float* up, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        float g = gate[i];
        float u = up[i];
        float silu_g = g / (1.0f + expf(-g)); // g * sigmoid(g)
        out[i] = silu_g * u;
    }
}

// ─────────────────────────────────────────────
//  RoPE (Rotary Position Embedding)
// ─────────────────────────────────────────────
void rope_inplace(float* x, int64_t n_heads, int64_t head_dim, int64_t pos, float theta) {
    for (int64_t h = 0; h < n_heads; ++h) {
        float* hx = x + h * head_dim;
        for (int64_t d = 0; d < head_dim; d += 2) {
            float freq = 1.0f / powf(theta, (float)d / (float)head_dim);
            float angle = (float)pos * freq;
            float cos_a = cosf(angle);
            float sin_a = sinf(angle);
            float x0 = hx[d], x1 = hx[d + 1];
            hx[d    ] = x0 * cos_a - x1 * sin_a;
            hx[d + 1] = x0 * sin_a + x1 * cos_a;
        }
    }
}

// ─────────────────────────────────────────────
//  Scaled dot-product attention (single head)
// ─────────────────────────────────────────────
void sdp_attention(const float* q, const float* k, const float* v,
                   float* out, float* attn_scratch,
                   int64_t head_dim, int64_t seq_len, float scale) {
    // Compute attention scores: attn[t] = q · k[t] * scale
    for (int64_t t = 0; t < seq_len; ++t) {
        float dot = 0.0f;
        const float* kt = k + t * head_dim;
        for (int64_t d = 0; d < head_dim; ++d) dot += q[d] * kt[d];
        attn_scratch[t] = dot * scale;
    }

    softmax_inplace(attn_scratch, seq_len);

    // Weighted sum of values
    f32_zero(out, head_dim);
    for (int64_t t = 0; t < seq_len; ++t) {
        float a = attn_scratch[t];
        const float* vt = v + t * head_dim;
        float32x4_t va = vdupq_n_f32(a);
        int64_t d = 0;
        for (; d + 4 <= head_dim; d += 4) {
            float32x4_t ov = vld1q_f32(out + d);
            float32x4_t vv = vld1q_f32(vt + d);
            vst1q_f32(out + d, vmlaq_f32(ov, vv, va));
        }
        for (; d < head_dim; ++d) out[d] += a * vt[d];
    }
}

void residual_add(float* dst, const float* src, int64_t n) {
    int64_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    for (; i < n; ++i) dst[i] += src[i];
}

void f32_zero(float* dst, int64_t n) { memset(dst, 0, n * sizeof(float)); }
void f32_copy(float* dst, const float* src, int64_t n) { memcpy(dst, src, n * sizeof(float)); }
