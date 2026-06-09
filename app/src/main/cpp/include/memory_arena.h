#pragma once
#include <cstddef>
#include <cstdint>
#include <atomic>

// ─────────────────────────────────────────────
//  4 GB lock-free bump allocator backed by a
//  single anonymous mmap reservation.
//
//  Layout (low → high address):
//    [0 .. perm_end)    – permanent zone  (KV cache, embeddings)
//    [perm_end .. mark) – scratch zone    (layer activations, reset each token)
//    [mark .. 4 GB)     – free
//
//  Thread-safety: perm_alloc / scratch_alloc are NOT thread-safe;
//  call them only from the inference thread.
// ─────────────────────────────────────────────
class MemoryArena {
public:
    static constexpr size_t TOTAL_BYTES = 4ULL * 1024 * 1024 * 1024; // 4 GB

    static MemoryArena& get();

    // Permanent allocation – never freed individually.
    void* perm_alloc(size_t bytes, size_t align = 64);

    // Mark the current cursor as the scratch base.
    void scratch_begin();

    // Temporary allocation – valid until next scratch_reset().
    void* scratch_alloc(size_t bytes, size_t align = 64);

    // Free all scratch allocations since scratch_begin().
    void scratch_reset();

    size_t used_bytes()  const;
    size_t perm_bytes()  const { return perm_end_; }
    size_t scratch_bytes() const;

private:
    MemoryArena();
    ~MemoryArena();
    MemoryArena(const MemoryArena&) = delete;
    MemoryArena& operator=(const MemoryArena&) = delete;

    uint8_t* base_     = nullptr;
    size_t   perm_end_ = 0;   // first scratch byte
    size_t   cursor_   = 0;   // next free byte

    static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }
};
