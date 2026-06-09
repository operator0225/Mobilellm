#include "include/tokenizer.h"
#include <algorithm>
#include <stdexcept>
#include <sstream>

Tokenizer::Tokenizer(const std::vector<std::string>& vocab,
                     const std::vector<float>& scores)
    : vocab_(vocab), scores_(scores) {
    for (int32_t i = 0; i < (int32_t)vocab_.size(); ++i) {
        str_to_id_[vocab_[i]] = i;
    }
}

int32_t Tokenizer::find_merge(const std::string& a, const std::string& b) const {
    auto it = str_to_id_.find(a + b);
    if (it == str_to_id_.end()) return -1;
    return it->second;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> ids;
    if (add_bos) ids.push_back(BOS_ID);

    // Convert each UTF-8 byte to its token string form
    // For Llama-style tokenizers: spaces become ▁ (U+2581)
    // Simplified: byte-level fallback
    std::string processed = text;
    // Replace leading space with ▁
    for (size_t i = 0; i < processed.size(); ) {
        if (processed[i] == ' ') {
            processed.replace(i, 1, "\xe2\x96\x81");
            i += 3;
        } else {
            ++i;
        }
    }

    // Start with single-character tokens
    std::vector<std::string> symbols;
    size_t i = 0;
    while (i < processed.size()) {
        // Detect UTF-8 character length
        unsigned char c = processed[i];
        int len = 1;
        if ((c & 0x80) == 0)       len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;

        symbols.push_back(processed.substr(i, len));
        i += len;
    }

    // Map to initial token ids (byte fallback)
    std::vector<int32_t> sym_ids(symbols.size());
    for (size_t j = 0; j < symbols.size(); ++j) {
        auto it = str_to_id_.find(symbols[j]);
        if (it != str_to_id_.end()) {
            sym_ids[j] = it->second;
        } else {
            // Byte fallback: encode as <0xXX>
            char buf[8];
            snprintf(buf, sizeof(buf), "<0x%02X>", (unsigned char)symbols[j][0]);
            auto it2 = str_to_id_.find(buf);
            sym_ids[j] = (it2 != str_to_id_.end()) ? it2->second : 0;
        }
    }

    // BPE merge loop
    bool changed = true;
    while (changed) {
        changed = false;
        float best_score = -1e38f;
        int best_pos = -1;
        int32_t best_merged = -1;

        for (int j = 0; j + 1 < (int)symbols.size(); ++j) {
            int32_t merged = find_merge(symbols[j], symbols[j + 1]);
            if (merged >= 0 && scores_[merged] > best_score) {
                best_score = scores_[merged];
                best_pos = j;
                best_merged = merged;
            }
        }

        if (best_pos >= 0) {
            symbols[best_pos] += symbols[best_pos + 1];
            sym_ids[best_pos]  = best_merged;
            symbols.erase(symbols.begin() + best_pos + 1);
            sym_ids.erase(sym_ids.begin()  + best_pos + 1);
            changed = true;
        }
    }

    for (int32_t id : sym_ids) ids.push_back(id);
    return ids;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= (int32_t)vocab_.size()) return "";
    std::string s = vocab_[id];

    // Replace ▁ (U+2581) with space
    std::string result;
    size_t i = 0;
    while (i < s.size()) {
        if (i + 2 < s.size() &&
            (unsigned char)s[i]   == 0xE2 &&
            (unsigned char)s[i+1] == 0x96 &&
            (unsigned char)s[i+2] == 0x81) {
            result += ' ';
            i += 3;
        } else {
            result += s[i++];
        }
    }

    // Handle byte tokens <0xXX>
    if (result.size() == 6 && result[0] == '<' && result[1] == '0' && result[2] == 'x') {
        char* end;
        unsigned long byte_val = strtoul(result.c_str() + 3, &end, 16);
        if (*end == '>') result = std::string(1, (char)byte_val);
    }

    return result;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string result;
    for (int32_t id : ids) result += decode_token(id);
    return result;
}
