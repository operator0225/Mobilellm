#pragma once
#include "llm_types.h"
#include "gguf.h"
#include <string>
#include <vector>
#include <cstdint>
#include <memory>

// ─────────────────────────────────────────────
//  Model hyper-parameters (parsed from GGUF metadata)
// ─────────────────────────────────────────────
struct ModelParams {
    // Architecture
    int32_t  n_vocab      = 0;
    int32_t  n_ctx        = 4096;   // max context; we cap at 512 for 4 GB budget
    int32_t  n_embd       = 8192;
    int32_t  n_layers     = 96;
    int32_t  n_heads      = 64;
    int32_t  n_kv_heads   = 8;      // grouped-query attention
    int32_t  n_ff         = 28672;  // feed-forward hidden dim
    float    rope_theta   = 500000.0f;
    float    rms_eps      = 1e-5f;

    // Derived
    int32_t  head_dim() const { return n_embd / n_heads; }
    int32_t  kv_dim()   const { return n_kv_heads * head_dim(); }
    int32_t  gqa_ratio() const { return n_heads / n_kv_heads; }
};

// ─────────────────────────────────────────────
//  Per-layer weight tensors (non-owning views into mmap)
// ─────────────────────────────────────────────
struct LayerWeights {
    // Attention
    const void* wq   = nullptr;  // [n_embd × n_embd]         Q-projection
    const void* wk   = nullptr;  // [kv_dim × n_embd]          K-projection
    const void* wv   = nullptr;  // [kv_dim × n_embd]          V-projection
    const void* wo   = nullptr;  // [n_embd × n_embd]          output projection
    const float* attn_norm = nullptr; // RMS norm weights [n_embd]

    // Feed-forward (SwiGLU: gate, up, down)
    const void* wg   = nullptr;  // gate  [n_ff × n_embd]
    const void* wu   = nullptr;  // up    [n_ff × n_embd]
    const void* wd   = nullptr;  // down  [n_embd × n_ff]
    const float* ffn_norm  = nullptr; // RMS norm weights [n_embd]

    GGMLType  wtype = GGMLType::Q4_K;  // weight quantisation type
};

// ─────────────────────────────────────────────
//  KV cache for a single layer
// ─────────────────────────────────────────────
struct KVCache {
    float* k = nullptr;  // [max_seq × kv_dim] in MemoryArena (perm)
    float* v = nullptr;  // [max_seq × kv_dim]
    int32_t cur_len = 0;
};

// ─────────────────────────────────────────────
//  Full model
// ─────────────────────────────────────────────
class Model {
public:
    static std::unique_ptr<Model> load(const std::string& gguf_path,
                                       int32_t max_seq = 512);
    ~Model();

    const ModelParams& params() const { return params_; }
    const LayerWeights& layer(int i) const { return layers_[i]; }
    KVCache& kv(int layer_idx) { return kv_cache_[layer_idx]; }

    const float*   token_embed()  const { return token_embed_; }
    const float*   output_norm()  const { return output_norm_; }
    const fp16_t*  output_proj()  const { return output_proj_; }
    const GGUFFile* gguf()        const { return gguf_.get(); }

    int32_t max_seq() const { return max_seq_; }

private:
    explicit Model() = default;

    ModelParams              params_;
    std::unique_ptr<GGUFFile> gguf_;
    std::vector<LayerWeights> layers_;
    std::vector<KVCache>      kv_cache_;
    int32_t                   max_seq_ = 512;

    // Norm and output head (FP32 / FP16 – small, always resident)
    float*  token_embed_  = nullptr;
    float*  output_norm_  = nullptr;
    fp16_t* output_proj_  = nullptr;

    void allocate_kv_cache();
};
