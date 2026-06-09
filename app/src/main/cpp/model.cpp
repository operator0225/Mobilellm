#include "include/model.h"
#include "include/memory_arena.h"
#include <sys/mman.h>
#include <stdexcept>
#include <cstring>
#include <android/log.h>

#define TAG "Model"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

// ─────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────
static float* copy_f32_tensor(const GGUFFile& gguf, const std::string& name, int64_t n) {
    const auto* ti = gguf.find_tensor(name);
    if (!ti) { LOGE("Missing tensor: %s", name.c_str()); return nullptr; }

    // Allocate in permanent arena; copy out of mmap region.
    float* buf = static_cast<float*>(
        MemoryArena::get().perm_alloc(n * sizeof(float), 64));
    if (!buf) return nullptr;

    if (ti->dtype == GGMLType::F32) {
        memcpy(buf, gguf.tensor_data(name), n * sizeof(float));
    } else if (ti->dtype == GGMLType::F16) {
        const fp16_t* src = static_cast<const fp16_t*>(gguf.tensor_data(name));
        for (int64_t i = 0; i < n; ++i) buf[i] = fp16_to_fp32(src[i]);
    } else {
        LOGE("Unsupported dtype for small tensor: %s", name.c_str());
    }
    return buf;
}

// ─────────────────────────────────────────────
//  Model::load
// ─────────────────────────────────────────────
std::unique_ptr<Model> Model::load(const std::string& gguf_path, int32_t max_seq) {
    auto m = std::unique_ptr<Model>(new Model());
    m->max_seq_ = max_seq;

    LOGI("Loading model from %s", gguf_path.c_str());
    m->gguf_ = std::make_unique<GGUFFile>(gguf_path.c_str());
    GGUFFile& g = *m->gguf_;

    // ── Parse hyper-parameters from GGUF metadata ──
    ModelParams& p = m->params_;
    p.n_vocab    = g.kv_i32("tokenizer.ggml.tokens",    0);  // array count
    p.n_ctx      = g.kv_i32("llama.context_length",     4096);
    p.n_embd     = g.kv_i32("llama.embedding_length",   8192);
    p.n_layers   = g.kv_i32("llama.block_count",        96);
    p.n_heads    = g.kv_i32("llama.attention.head_count",         64);
    p.n_kv_heads = g.kv_i32("llama.attention.head_count_kv",      8);
    p.n_ff       = g.kv_i32("llama.feed_forward_length",          28672);
    p.rope_theta = g.kv_f32("llama.rope.freq_base",               500000.0f);
    p.rms_eps    = g.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);

    // Fallback detection for vocab size via output tensor
    if (p.n_vocab == 0) {
        auto* ot = g.find_tensor("output.weight");
        if (ot) p.n_vocab = static_cast<int32_t>(ot->shape[0]);
    }

    LOGI("Params: vocab=%d embd=%d layers=%d heads=%d kv_heads=%d ff=%d",
         p.n_vocab, p.n_embd, p.n_layers, p.n_heads, p.n_kv_heads, p.n_ff);

    // ── Token embedding table (FP32 copy, ~n_vocab×n_embd×4 bytes) ──
    // For 120B model: 32000 × 8192 × 4 = ~1 GB – too large for perm arena.
    // Keep as mmap pointer (non-owning). Embedding lookup is sequential access.
    {
        auto* ti = g.find_tensor("token_embd.weight");
        if (!ti) throw std::runtime_error("Missing token_embd.weight");
        // If stored as F32/F16 we can use directly or dequantise on the fly.
        // We store a raw pointer into the mmap region.
        if (ti->dtype == GGMLType::F32) {
            m->token_embed_ = const_cast<float*>(
                static_cast<const float*>(g.tensor_data("token_embd.weight")));
        } else {
            // Dequantise Q4_0 embedding on demand in transformer_forward.
            m->token_embed_ = nullptr;
        }
    }

    // ── Output norm & projection (FP32/F16, relatively small) ──
    m->output_norm_ = copy_f32_tensor(g, "output_norm.weight", p.n_embd);
    {
        auto* ti = g.find_tensor("output.weight");
        if (ti && ti->dtype == GGMLType::F16) {
            m->output_proj_ = const_cast<fp16_t*>(
                static_cast<const fp16_t*>(g.tensor_data("output.weight")));
        }
    }

    // ── Per-layer weight pointers (non-owning, into mmap) ──
    m->layers_.resize(p.n_layers);
    for (int i = 0; i < p.n_layers; ++i) {
        LayerWeights& lw = m->layers_[i];
        auto prefix = "blk." + std::to_string(i) + ".";

        auto get = [&](const std::string& suf) -> const void* {
            return g.tensor_data(prefix + suf);
        };

        lw.wq  = get("attn_q.weight");
        lw.wk  = get("attn_k.weight");
        lw.wv  = get("attn_v.weight");
        lw.wo  = get("attn_output.weight");
        lw.wg  = get("ffn_gate.weight");
        lw.wu  = get("ffn_up.weight");
        lw.wd  = get("ffn_down.weight");

        // Norm weights – tiny FP32 tensors (n_embd × 4 bytes)
        lw.attn_norm = copy_f32_tensor(g, prefix + "attn_norm.weight", p.n_embd);
        lw.ffn_norm  = copy_f32_tensor(g, prefix + "ffn_norm.weight",  p.n_embd);

        // Determine weight dtype from Q matrix
        auto* ti = g.find_tensor(prefix + "attn_q.weight");
        lw.wtype = ti ? ti->dtype : GGMLType::Q4_K;

        if (!lw.wq || !lw.wk || !lw.wv || !lw.wo ||
            !lw.wg || !lw.wu || !lw.wd) {
            LOGE("Layer %d: missing tensor", i);
        }
    }

    // ── KV cache (permanent allocation) ──
    m->allocate_kv_cache();

    LOGI("Model loaded. Perm arena: %.1f MB",
         MemoryArena::get().perm_bytes() / 1e6f);
    return m;
}

void Model::allocate_kv_cache() {
    const ModelParams& p = params_;
    int64_t kv_stride = (int64_t)p.n_kv_heads * p.head_dim(); // kv_dim
    int64_t bytes_per_cache = max_seq_ * kv_stride * sizeof(float);

    kv_cache_.resize(p.n_layers);
    MemoryArena& arena = MemoryArena::get();

    for (int i = 0; i < p.n_layers; ++i) {
        kv_cache_[i].k = static_cast<float*>(arena.perm_alloc(bytes_per_cache, 64));
        kv_cache_[i].v = static_cast<float*>(arena.perm_alloc(bytes_per_cache, 64));
        kv_cache_[i].cur_len = 0;
    }

    LOGI("KV cache: %d layers × 2 × %d seq × %d kv_dim = %.1f MB",
         p.n_layers, max_seq_, (int)kv_stride,
         p.n_layers * 2 * bytes_per_cache / 1e6f);

    // Switch arena to scratch mode for runtime activations
    arena.scratch_begin();
}

Model::~Model() = default;
