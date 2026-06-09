#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

// ─────────────────────────────────────────────
//  BPE tokenizer compatible with Llama-family models.
//  Vocabulary and merge rules are loaded from the GGUF file.
// ─────────────────────────────────────────────
class Tokenizer {
public:
    static constexpr int32_t BOS_ID = 1;
    static constexpr int32_t EOS_ID = 2;

    // Initialise from pre-loaded token/score arrays (from GGUF metadata).
    Tokenizer(const std::vector<std::string>& vocab,
              const std::vector<float>&       scores);

    // Encode a UTF-8 string → token ids.
    std::vector<int32_t> encode(const std::string& text, bool add_bos = true) const;

    // Decode a single token id → UTF-8 string fragment.
    std::string decode_token(int32_t id) const;

    // Decode a sequence of ids → UTF-8 string.
    std::string decode(const std::vector<int32_t>& ids) const;

    int32_t vocab_size() const { return static_cast<int32_t>(vocab_.size()); }

private:
    std::vector<std::string> vocab_;
    std::vector<float>       scores_;
    std::unordered_map<std::string, int32_t> str_to_id_;

    // BPE merge: returns merged token id or -1
    int32_t find_merge(const std::string& a, const std::string& b) const;
};
