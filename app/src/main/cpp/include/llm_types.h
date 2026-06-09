#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <arm_neon.h>

// ─────────────────────────────────────────────
//  Basic numeric types
// ─────────────────────────────────────────────
using fp16_t = uint16_t;  // raw 16-bit float storage

inline float fp16_to_fp32(fp16_t h) {
    float result;
    uint32_t tmp = ((uint32_t)(h & 0x7FFF)) << 13;
    uint32_t exp = tmp & 0x7F800000;
    if (exp == 0) {
        tmp = (tmp & 0x007FFFFF) * 0; // flush denormals
    } else if (exp == 0x7F800000) {
        tmp |= 0x70000000;
    } else {
        tmp += 0x38000000;
    }
    tmp |= ((uint32_t)(h & 0x8000)) << 16;
    memcpy(&result, &tmp, 4);
    return result;
}

// ─────────────────────────────────────────────
//  Q4_0 quantization block  (32 weights, 18 bytes)
// ─────────────────────────────────────────────
static constexpr int QK4_0 = 32;

struct alignas(2) block_q4_0 {
    fp16_t d;              // scale
    uint8_t qs[QK4_0 / 2]; // packed 4-bit weights: lo=even, hi=odd index
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 size mismatch");

// ─────────────────────────────────────────────
//  Q4_K_M quantization block  (256 weights, 144 bytes)
//  Super-block with 8 sub-blocks of 32, shared scale + mins
// ─────────────────────────────────────────────
static constexpr int QK_K = 256;

struct alignas(2) block_q4_K {
    fp16_t d;           // super-block scale
    fp16_t dmin;        // super-block min
    uint8_t scales[12]; // 6-bit packed scales/mins for 8 sub-blocks
    uint8_t qs[QK_K / 2]; // 4-bit packed weights
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size mismatch");

// ─────────────────────────────────────────────
//  Tensor dtype enum
// ─────────────────────────────────────────────
enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q4_K    = 12,  // Q4_K_M
    Q6_K    = 14,
};

inline size_t ggml_type_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:  return 4;
        case GGMLType::F16:  return 2;
        case GGMLType::Q4_0: return sizeof(block_q4_0) * 1;  // per QK4_0 weights
        case GGMLType::Q4_K: return sizeof(block_q4_K) * 1;
        case GGMLType::Q8_0: return 32 + 4;  // 34 bytes/block
        default:             return 0;
    }
}

inline size_t ggml_row_size(GGMLType t, int64_t cols) {
    switch (t) {
        case GGMLType::F32:  return cols * 4;
        case GGMLType::F16:  return cols * 2;
        case GGMLType::Q4_0: return (cols / QK4_0) * sizeof(block_q4_0);
        case GGMLType::Q4_K: return (cols / QK_K)  * sizeof(block_q4_K);
        case GGMLType::Q8_0: return (cols / 32) * 34;
        default:             return 0;
    }
}

// ─────────────────────────────────────────────
//  Simple tensor view (non-owning)
// ─────────────────────────────────────────────
struct Tensor {
    const void* data = nullptr;
    int64_t     shape[4] = {1, 1, 1, 1};
    int         ndim = 0;
    GGMLType    dtype = GGMLType::F32;

    int64_t rows() const { return ndim >= 2 ? shape[ndim-2] : 1; }
    int64_t cols() const { return shape[ndim-1]; }
    size_t  nbytes() const { return ggml_row_size(dtype, cols()) * rows(); }
};
