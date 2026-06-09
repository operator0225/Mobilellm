#include "include/gguf.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <android/log.h>

#define TAG "GGUF"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

// ─────────────────────────────────────────────
//  GGUF v3 on-disk layout constants
// ─────────────────────────────────────────────
static constexpr uint32_t GGUF_MAGIC   = 0x46554747; // "GGUF"
static constexpr uint32_t GGUF_VERSION = 3;

enum GGUFValueType : uint32_t {
    GGUF_VAL_UINT8   = 0,
    GGUF_VAL_INT8    = 1,
    GGUF_VAL_UINT16  = 2,
    GGUF_VAL_INT16   = 3,
    GGUF_VAL_UINT32  = 4,
    GGUF_VAL_INT32   = 5,
    GGUF_VAL_FLOAT32 = 6,
    GGUF_VAL_BOOL    = 7,
    GGUF_VAL_STRING  = 8,
    GGUF_VAL_ARRAY   = 9,
    GGUF_VAL_UINT64  = 10,
    GGUF_VAL_INT64   = 11,
    GGUF_VAL_FLOAT64 = 12,
};

// ─────────────────────────────────────────────
//  Cursor-based reader into mmap buffer
// ─────────────────────────────────────────────
struct Cursor {
    const uint8_t* base;
    size_t         size;
    size_t         pos = 0;

    template<typename T>
    T read() {
        if (pos + sizeof(T) > size) throw std::runtime_error("GGUF: unexpected EOF");
        T v;
        memcpy(&v, base + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }

    std::string read_gguf_str() {
        uint64_t len = read<uint64_t>();
        if (pos + len > size) throw std::runtime_error("GGUF: string OOB");
        std::string s(reinterpret_cast<const char*>(base + pos), len);
        pos += len;
        return s;
    }

    std::vector<uint8_t> read_bytes(size_t n) {
        if (pos + n > size) throw std::runtime_error("GGUF: bytes OOB");
        std::vector<uint8_t> v(base + pos, base + pos + n);
        pos += n;
        return v;
    }

    void align(size_t a) {
        pos = (pos + a - 1) & ~(a - 1);
    }
};

// ─────────────────────────────────────────────
//  GGUFFile implementation
// ─────────────────────────────────────────────
GGUFFile::GGUFFile(const char* path) {
    fd_ = open(path, O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error(std::string("Cannot open: ") + path);

    struct stat st;
    fstat(fd_, &st);
    file_size_ = st.st_size;

    // Map entire file; the OS streams pages from UFS on demand.
    mmap_ptr_ = mmap(nullptr, file_size_, PROT_READ, MAP_SHARED | MAP_POPULATE, fd_, 0);
    if (mmap_ptr_ == MAP_FAILED) throw std::runtime_error("GGUF: mmap failed");

    // Sequential hint for the header/metadata region.
    madvise(mmap_ptr_, std::min(file_size_, (size_t)64 * 1024 * 1024), MADV_SEQUENTIAL);

    parse();
    LOGI("Loaded %s  (%.1f GB, %zu tensors)", path,
         file_size_ / 1e9, tensors_.size());
}

GGUFFile::~GGUFFile() {
    if (mmap_ptr_ && mmap_ptr_ != MAP_FAILED) munmap(mmap_ptr_, file_size_);
    if (fd_ >= 0) close(fd_);
}

void GGUFFile::parse() {
    Cursor cur{static_cast<const uint8_t*>(mmap_ptr_), file_size_, 0};

    uint32_t magic = cur.read<uint32_t>();
    if (magic != GGUF_MAGIC) throw std::runtime_error("GGUF: bad magic");

    uint32_t version = cur.read<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("GGUF: unsupported version");

    uint64_t n_tensors = cur.read<uint64_t>();
    uint64_t n_kv      = cur.read<uint64_t>();

    // ── Key-value metadata ───────────────────
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = cur.read_gguf_str();
        uint32_t    vtype = cur.read<uint32_t>();

        KVValue kv;
        kv.type = vtype;

        auto read_scalar = [&](size_t n) { kv.raw = cur.read_bytes(n); };

        switch (vtype) {
            case GGUF_VAL_UINT8:  read_scalar(1); break;
            case GGUF_VAL_INT8:   read_scalar(1); break;
            case GGUF_VAL_UINT16: read_scalar(2); break;
            case GGUF_VAL_INT16:  read_scalar(2); break;
            case GGUF_VAL_UINT32: read_scalar(4); break;
            case GGUF_VAL_INT32:  read_scalar(4); break;
            case GGUF_VAL_FLOAT32:read_scalar(4); break;
            case GGUF_VAL_BOOL:   read_scalar(1); break;
            case GGUF_VAL_UINT64: read_scalar(8); break;
            case GGUF_VAL_INT64:  read_scalar(8); break;
            case GGUF_VAL_FLOAT64:read_scalar(8); break;
            case GGUF_VAL_STRING: {
                uint64_t slen = cur.read<uint64_t>();
                kv.raw.resize(8 + slen);
                memcpy(kv.raw.data(), &slen, 8);
                memcpy(kv.raw.data() + 8, cur.base + cur.pos, slen);
                cur.pos += slen;
                break;
            }
            case GGUF_VAL_ARRAY: {
                uint32_t atype = cur.read<uint32_t>();
                uint64_t count = cur.read<uint64_t>();
                // Store array type + count header
                kv.raw.resize(12);
                memcpy(kv.raw.data(), &atype, 4);
                memcpy(kv.raw.data() + 4, &count, 8);
                // Skip array data – we don't need it for basic metadata
                size_t elem_size = 0;
                switch (atype) {
                    case GGUF_VAL_UINT8: case GGUF_VAL_INT8: case GGUF_VAL_BOOL: elem_size=1; break;
                    case GGUF_VAL_UINT16:case GGUF_VAL_INT16: elem_size=2; break;
                    case GGUF_VAL_UINT32:case GGUF_VAL_INT32:case GGUF_VAL_FLOAT32: elem_size=4; break;
                    case GGUF_VAL_UINT64:case GGUF_VAL_INT64:case GGUF_VAL_FLOAT64: elem_size=8; break;
                    case GGUF_VAL_STRING: {
                        // Variable – skip each string
                        for (uint64_t s = 0; s < count; ++s) cur.read_gguf_str();
                        elem_size = 0; count = 0;
                        break;
                    }
                    default: elem_size=4; break;
                }
                cur.pos += elem_size * count;
                break;
            }
        }
        kv_[key] = std::move(kv);
    }

    // ── Tensor info ──────────────────────────
    std::vector<GGUFTensorInfo> tensor_list(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensorInfo& ti = tensor_list[i];
        ti.name = cur.read_gguf_str();

        uint32_t ndim = cur.read<uint32_t>();
        ti.ndim = static_cast<int>(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            ti.shape[d] = cur.read<int64_t>();
        }
        ti.dtype  = static_cast<GGMLType>(cur.read<uint32_t>());
        ti.offset = cur.read<uint64_t>();
    }

    // ── Data section base ────────────────────
    // Aligned to GGUF_ALIGNMENT (32 bytes default)
    uint32_t alignment = kv_u32("general.alignment", 32);
    cur.align(alignment);
    data_offset_ = cur.pos;

    for (auto& ti : tensor_list) tensors_[ti.name] = ti;
}

// ── Metadata accessors ───────────────────────
bool GGUFFile::has_kv(const std::string& key) const {
    return kv_.count(key) > 0;
}

uint32_t GGUFFile::kv_u32(const std::string& key, uint32_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end() || it->second.raw.size() < 4) return def;
    uint32_t v; memcpy(&v, it->second.raw.data(), 4); return v;
}

int32_t GGUFFile::kv_i32(const std::string& key, int32_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end() || it->second.raw.size() < 4) return def;
    int32_t v; memcpy(&v, it->second.raw.data(), 4); return v;
}

float GGUFFile::kv_f32(const std::string& key, float def) const {
    auto it = kv_.find(key);
    if (it == kv_.end() || it->second.raw.size() < 4) return def;
    float v; memcpy(&v, it->second.raw.data(), 4); return v;
}

std::string GGUFFile::kv_str(const std::string& key, const std::string& def) const {
    auto it = kv_.find(key);
    if (it == kv_.end() || it->second.type != GGUF_VAL_STRING) return def;
    const auto& raw = it->second.raw;
    if (raw.size() < 8) return def;
    uint64_t slen; memcpy(&slen, raw.data(), 8);
    return std::string(reinterpret_cast<const char*>(raw.data() + 8), slen);
}

// ── Tensor accessors ─────────────────────────
const GGUFTensorInfo* GGUFFile::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const void* GGUFFile::tensor_data(const std::string& name) const {
    auto* ti = find_tensor(name);
    if (!ti) return nullptr;
    return static_cast<const uint8_t*>(mmap_ptr_) + data_offset_ + ti->offset;
}

Tensor GGUFFile::tensor_view(const std::string& name) const {
    auto* ti = find_tensor(name);
    if (!ti) return {};
    Tensor t;
    t.data  = static_cast<const uint8_t*>(mmap_ptr_) + data_offset_ + ti->offset;
    t.ndim  = ti->ndim;
    t.dtype = ti->dtype;
    for (int d = 0; d < ti->ndim; ++d) t.shape[d] = ti->shape[d];
    return t;
}
