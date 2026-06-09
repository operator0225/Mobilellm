#pragma once
#include "llm_types.h"
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>

// ─────────────────────────────────────────────
//  Minimal GGUF v3 reader.
//  Opens the model file with mmap – no data is copied.
//  All tensor pointers point directly into the mapped region.
// ─────────────────────────────────────────────

struct GGUFTensorInfo {
    std::string name;
    int64_t     shape[4] = {};
    int         ndim     = 0;
    GGMLType    dtype    = GGMLType::F32;
    uint64_t    offset   = 0;   // byte offset from tensor data base
};

class GGUFFile {
public:
    explicit GGUFFile(const char* path);
    ~GGUFFile();

    // ── Metadata ──────────────────────────────
    bool     has_kv(const std::string& key) const;
    uint32_t kv_u32(const std::string& key, uint32_t def = 0) const;
    int32_t  kv_i32(const std::string& key, int32_t  def = 0) const;
    float    kv_f32(const std::string& key, float    def = 0) const;
    std::string kv_str(const std::string& key, const std::string& def = "") const;

    // ── Tensors ──────────────────────────────
    size_t tensor_count() const { return tensors_.size(); }
    const GGUFTensorInfo* find_tensor(const std::string& name) const;

    // Returns a non-owning pointer into the mmap region.
    const void* tensor_data(const std::string& name) const;

    Tensor tensor_view(const std::string& name) const;

    // ── File info ─────────────────────────────
    size_t file_size() const { return file_size_; }

private:
    void parse();

    int      fd_          = -1;
    void*    mmap_ptr_    = nullptr;
    size_t   file_size_   = 0;
    uint64_t data_offset_ = 0;  // byte offset of tensor data section

    struct KVValue {
        uint32_t type;
        std::vector<uint8_t> raw;
    };

    std::unordered_map<std::string, KVValue> kv_;
    std::unordered_map<std::string, GGUFTensorInfo> tensors_;
};
