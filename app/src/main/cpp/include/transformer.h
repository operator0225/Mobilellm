#pragma once
#include "model.h"
#include "tokenizer.h"
#include <functional>
#include <string>
#include <atomic>

// ─────────────────────────────────────────────
//  Inference configuration
// ─────────────────────────────────────────────
struct InferConfig {
    int32_t  max_new_tokens = 256;
    float    temperature    = 0.7f;
    float    top_p          = 0.9f;
    int32_t  top_k          = 40;
    float    repetition_penalty = 1.1f;
    int32_t  n_threads      = 4;   // CPU threads for matmul
    bool     use_prefetch   = true; // madvise WILLNEED next layer
};

// ─────────────────────────────────────────────
//  Prefetching helper – tells the kernel to
//  start reading next layer's weights from UFS
//  while we compute the current layer.
// ─────────────────────────────────────────────
void prefetch_layer(const Model& model, int layer_idx);

// ─────────────────────────────────────────────
//  Single transformer forward pass for one token.
//  Returns logits[vocab_size] in scratch memory.
// ─────────────────────────────────────────────
float* transformer_forward(Model& model, int32_t token_id, int32_t pos,
                           float* activations, // [n_embd] scratch buffer
                           int n_threads);

// ─────────────────────────────────────────────
//  Token sampler
// ─────────────────────────────────────────────
int32_t sample_token(const float* logits, int32_t vocab_size, const InferConfig& cfg,
                     const std::vector<int32_t>& prev_tokens);

// ─────────────────────────────────────────────
//  Main generation loop.
//  Calls on_token(token_str) for each generated token.
//  Respects the stop flag for cancellation.
// ─────────────────────────────────────────────
void generate(Model& model, Tokenizer& tokenizer,
              const std::string& prompt,
              const InferConfig& cfg,
              std::function<bool(const std::string&)> on_token,
              std::atomic<bool>& stop_flag);
