#include "include/transformer.h"
#include "include/ops.h"
#include "include/memory_arena.h"
#include <sys/mman.h>
#include <cstring>
#include <cmath>
#include <random>
#include <algorithm>
#include <android/log.h>

#define TAG "Transformer"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  TAG, __VA_ARGS__)

// ─────────────────────────────────────────────
//  Prefetch next layer's weight pages from UFS
//  Snapdragon 8 Elite UFS 4.0: ~3 GB/s read
// ─────────────────────────────────────────────
void prefetch_layer(const Model& model, int layer_idx) {
    if (layer_idx >= model.params().n_layers) return;
    const LayerWeights& lw = model.layer(layer_idx);
    const ModelParams&  p  = model.params();

    // Compute expected tensor sizes and issue MADV_WILLNEED
    int64_t q_bytes = ggml_row_size(lw.wtype, p.n_embd) * p.n_embd;
    int64_t k_bytes = ggml_row_size(lw.wtype, p.n_embd) * p.kv_dim();
    int64_t v_bytes = k_bytes;
    int64_t o_bytes = q_bytes;
    int64_t g_bytes = ggml_row_size(lw.wtype, p.n_embd) * p.n_ff;
    int64_t u_bytes = g_bytes;
    int64_t d_bytes = ggml_row_size(lw.wtype, p.n_ff)   * p.n_embd;

    auto advise = [](const void* p, int64_t n) {
        if (p) madvise(const_cast<void*>(p), n, MADV_WILLNEED);
    };

    advise(lw.wq, q_bytes);
    advise(lw.wk, k_bytes);
    advise(lw.wv, v_bytes);
    advise(lw.wo, o_bytes);
    advise(lw.wg, g_bytes);
    advise(lw.wu, u_bytes);
    advise(lw.wd, d_bytes);
}

// ─────────────────────────────────────────────
//  Dispatch matvec for current weight dtype
// ─────────────────────────────────────────────
static void do_matvec(GGMLType wtype, const void* W, const float* x, float* y,
                      int64_t rows, int64_t cols, int n_threads) {
    switch (wtype) {
        case GGMLType::Q4_0:
            matvec_q4_0(static_cast<const block_q4_0*>(W), x, y, rows, cols, n_threads);
            break;
        case GGMLType::Q4_K:
            matvec_q4_K(static_cast<const block_q4_K*>(W), x, y, rows, cols, n_threads);
            break;
        case GGMLType::F16:
            matvec_f16(static_cast<const fp16_t*>(W), x, y, rows, cols);
            break;
        default:
            break;
    }
}

// ─────────────────────────────────────────────
//  Single token forward pass
// ─────────────────────────────────────────────
float* transformer_forward(Model& model, int32_t token_id, int32_t pos,
                           float* acts, int n_threads) {
    const ModelParams& p = model.params();
    const int n_embd  = p.n_embd;
    const int n_heads = p.n_heads;
    const int n_kv_h  = p.n_kv_heads;
    const int head_dim = p.head_dim();
    const int n_ff    = p.n_ff;
    const int n_vocab = p.n_vocab;
    const int gqa     = p.gqa_ratio();

    MemoryArena& arena = MemoryArena::get();

    // ── Token embedding ──────────────────────
    if (model.token_embed()) {
        // F32 embedding table
        f32_copy(acts, model.token_embed() + (int64_t)token_id * n_embd, n_embd);
    } else {
        f32_zero(acts, n_embd);
        // Q4_0 embedding: dequantise on the fly (not shown – extend as needed)
    }

    // ── Transformer layers ───────────────────
    for (int layer = 0; layer < p.n_layers; ++layer) {
        // Prefetch next layer while computing this one
        if (layer + 1 < p.n_layers) prefetch_layer(model, layer + 1);

        const LayerWeights& lw = model.layer(layer);
        KVCache& kv = model.kv(layer);
        GGMLType wt = lw.wtype;

        // Scratch allocations for this layer (freed after each layer)
        float* normed  = static_cast<float*>(arena.scratch_alloc(n_embd  * 4, 64));
        float* q       = static_cast<float*>(arena.scratch_alloc(n_heads * head_dim * 4, 64));
        float* k_new   = static_cast<float*>(arena.scratch_alloc(n_kv_h  * head_dim * 4, 64));
        float* v_new   = static_cast<float*>(arena.scratch_alloc(n_kv_h  * head_dim * 4, 64));
        float* attn_out= static_cast<float*>(arena.scratch_alloc(n_embd  * 4, 64));
        float* proj_out= static_cast<float*>(arena.scratch_alloc(n_embd  * 4, 64));
        float* gate_buf= static_cast<float*>(arena.scratch_alloc(n_ff    * 4, 64));
        float* up_buf  = static_cast<float*>(arena.scratch_alloc(n_ff    * 4, 64));
        float* ffn_out = static_cast<float*>(arena.scratch_alloc(n_embd  * 4, 64));
        float* attn_sc = static_cast<float*>(arena.scratch_alloc((pos+1) * 4, 64));

        // ── Attention pre-norm ────────────────
        rms_norm(acts, lw.attn_norm, normed, n_embd, p.rms_eps);

        // ── QKV projections ───────────────────
        f32_zero(q, n_heads * head_dim);
        f32_zero(k_new, n_kv_h * head_dim);
        f32_zero(v_new, n_kv_h * head_dim);

        do_matvec(wt, lw.wq, normed, q,     n_heads * head_dim, n_embd, n_threads);
        do_matvec(wt, lw.wk, normed, k_new, n_kv_h  * head_dim, n_embd, n_threads);
        do_matvec(wt, lw.wv, normed, v_new, n_kv_h  * head_dim, n_embd, n_threads);

        // ── RoPE ──────────────────────────────
        rope_inplace(q,     n_heads, head_dim, pos, p.rope_theta);
        rope_inplace(k_new, n_kv_h,  head_dim, pos, p.rope_theta);

        // ── Append to KV cache ────────────────
        float* k_cache_row = kv.k + (int64_t)pos * n_kv_h * head_dim;
        float* v_cache_row = kv.v + (int64_t)pos * n_kv_h * head_dim;
        f32_copy(k_cache_row, k_new, n_kv_h * head_dim);
        f32_copy(v_cache_row, v_new, n_kv_h * head_dim);
        kv.cur_len = pos + 1;

        // ── Multi-head attention (GQA) ────────
        f32_zero(attn_out, n_embd);
        float scale = 1.0f / sqrtf((float)head_dim);

        for (int h = 0; h < n_heads; ++h) {
            int kv_head = h / gqa;  // which KV head this query head maps to
            const float* qh = q + (int64_t)h * head_dim;
            const float* kh = kv.k + (int64_t)kv_head * head_dim;  // stride = n_kv_h*head_dim per token
            const float* vh = kv.v + (int64_t)kv_head * head_dim;

            // KV cache rows: kv.k[pos * n_kv_h * head_dim + kv_head * head_dim]
            // We need to pass pointers with correct stride.
            // Build transient K/V view with stride n_kv_h*head_dim per token:
            // attn_sc is reused per head
            float* head_out = attn_out + (int64_t)h * head_dim;

            // Attention scores
            int seq = pos + 1;
            for (int t = 0; t < seq; ++t) {
                const float* kt = kv.k + (int64_t)t * n_kv_h * head_dim + kv_head * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
                attn_sc[t] = dot * scale;
            }
            softmax_inplace(attn_sc, seq);

            // Weighted sum
            f32_zero(head_out, head_dim);
            for (int t = 0; t < seq; ++t) {
                float a = attn_sc[t];
                const float* vt = kv.v + (int64_t)t * n_kv_h * head_dim + kv_head * head_dim;
                for (int d = 0; d < head_dim; ++d) head_out[d] += a * vt[d];
            }
        }

        // ── Output projection ─────────────────
        f32_zero(proj_out, n_embd);
        do_matvec(wt, lw.wo, attn_out, proj_out, n_embd, n_embd, n_threads);

        // ── Residual ──────────────────────────
        residual_add(acts, proj_out, n_embd);

        // ── FFN pre-norm ──────────────────────
        rms_norm(acts, lw.ffn_norm, normed, n_embd, p.rms_eps);

        // ── Gate + Up projections ─────────────
        f32_zero(gate_buf, n_ff);
        f32_zero(up_buf,   n_ff);
        do_matvec(wt, lw.wg, normed, gate_buf, n_ff, n_embd, n_threads);
        do_matvec(wt, lw.wu, normed, up_buf,   n_ff, n_embd, n_threads);

        // ── SwiGLU ───────────────────────────
        swiglu_inplace(gate_buf, up_buf, gate_buf, n_ff);

        // ── Down projection ───────────────────
        f32_zero(ffn_out, n_embd);
        do_matvec(wt, lw.wd, gate_buf, ffn_out, n_embd, n_ff, n_threads);

        // ── Residual ──────────────────────────
        residual_add(acts, ffn_out, n_embd);

        // Release this layer's scratch allocations
        arena.scratch_reset();
    }

    // ── Final norm + output projection → logits ──
    float* normed  = static_cast<float*>(arena.scratch_alloc(n_embd  * 4, 64));
    float* logits  = static_cast<float*>(arena.scratch_alloc(n_vocab * 4, 64));

    rms_norm(acts, model.output_norm(), normed, n_embd, p.rms_eps);

    f32_zero(logits, n_vocab);
    if (model.output_proj()) {
        matvec_f16(model.output_proj(), normed, logits, n_vocab, n_embd);
    }

    return logits;
}

// ─────────────────────────────────────────────
//  Token sampling
// ─────────────────────────────────────────────
int32_t sample_token(const float* logits, int32_t vocab_size, const InferConfig& cfg,
                     const std::vector<int32_t>& prev_tokens) {
    // Repetition penalty
    std::vector<float> logits_mod(logits, logits + vocab_size);
    for (int32_t id : prev_tokens) {
        if (id >= 0 && id < vocab_size) {
            if (logits_mod[id] > 0) logits_mod[id] /= cfg.repetition_penalty;
            else                     logits_mod[id] *= cfg.repetition_penalty;
        }
    }

    if (cfg.temperature < 1e-6f) {
        // Greedy
        return static_cast<int32_t>(
            std::max_element(logits_mod.begin(), logits_mod.end()) - logits_mod.begin());
    }

    // Temperature
    for (auto& l : logits_mod) l /= cfg.temperature;

    // Top-K
    std::vector<std::pair<float, int32_t>> sorted_logits(vocab_size);
    for (int32_t i = 0; i < vocab_size; ++i) sorted_logits[i] = {logits_mod[i], i};
    int k = std::min(cfg.top_k, vocab_size);
    std::partial_sort(sorted_logits.begin(), sorted_logits.begin() + k,
                      sorted_logits.end(),
                      [](auto& a, auto& b){ return a.first > b.first; });
    sorted_logits.resize(k);

    // Softmax over top-K
    float max_l = sorted_logits[0].first;
    float sum = 0.0f;
    for (auto& [l, _] : sorted_logits) { l = expf(l - max_l); sum += l; }
    for (auto& [l, _] : sorted_logits) l /= sum;

    // Top-P nucleus sampling
    float cumsum = 0.0f;
    int cutoff = k;
    for (int i = 0; i < k; ++i) {
        cumsum += sorted_logits[i].first;
        if (cumsum >= cfg.top_p) { cutoff = i + 1; break; }
    }
    sorted_logits.resize(cutoff);

    // Weighted random sample
    static std::mt19937 rng{std::random_device{}()};
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float accum = 0.0f;
    for (auto& [prob, id] : sorted_logits) {
        accum += prob;
        if (r <= accum) return id;
    }
    return sorted_logits.back().second;
}

// ─────────────────────────────────────────────
//  Main generation loop
// ─────────────────────────────────────────────
void generate(Model& model, Tokenizer& tokenizer,
              const std::string& prompt,
              const InferConfig& cfg,
              std::function<bool(const std::string&)> on_token,
              std::atomic<bool>& stop_flag) {
    const int max_seq = model.max_seq();
    const ModelParams& p = model.params();

    // Encode prompt
    std::vector<int32_t> tokens = tokenizer.encode(prompt, /*add_bos=*/true);
    LOGI("Prompt tokens: %zu", tokens.size());

    // Reset KV caches
    for (int i = 0; i < p.n_layers; ++i) model.kv(i).cur_len = 0;

    // Allocate permanent activation buffer (single token, reused each step)
    float* acts = static_cast<float*>(
        MemoryArena::get().perm_alloc(p.n_embd * sizeof(float), 64));

    // Prefetch first layer
    if (cfg.use_prefetch) prefetch_layer(model, 0);

    // ── Prefill (process prompt tokens) ──────
    int32_t last_token = Tokenizer::BOS_ID;
    for (int32_t pos = 0; pos < (int32_t)tokens.size() && pos < max_seq - 1; ++pos) {
        if (stop_flag.load()) return;
        transformer_forward(model, tokens[pos], pos, acts, cfg.n_threads);
        last_token = tokens[pos];
    }

    // ── Generate new tokens ───────────────────
    int32_t pos = static_cast<int32_t>(tokens.size());
    std::vector<int32_t> gen_tokens;

    for (int step = 0; step < cfg.max_new_tokens && pos < max_seq; ++step) {
        if (stop_flag.load()) break;

        float* logits = transformer_forward(model, last_token, pos, acts, cfg.n_threads);

        int32_t next_id = sample_token(logits, p.n_vocab, cfg, gen_tokens);
        if (next_id == Tokenizer::EOS_ID) break;

        gen_tokens.push_back(next_id);
        last_token = next_id;
        ++pos;

        std::string tok_str = tokenizer.decode_token(next_id);
        if (!on_token(tok_str)) break;  // callback returns false → stop
    }

    // Release activation buffer from permanent zone
    // (arena doesn't support individual frees; caller can reset if needed)
}
