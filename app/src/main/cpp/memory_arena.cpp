#include "include/memory_arena.h"
#include <sys/mman.h>
#include <stdexcept>
#include <android/log.h>

#define TAG "MemArena"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

MemoryArena& MemoryArena::get() {
    static MemoryArena inst;
    return inst;
}

MemoryArena::MemoryArena() {
    // Reserve 4 GB of virtual address space with MAP_NORESERVE.
    // Physical pages are committed only when touched.
    base_ = static_cast<uint8_t*>(
        mmap(nullptr, TOTAL_BYTES,
             PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
             -1, 0));

    if (base_ == MAP_FAILED) {
        throw std::runtime_error("MemoryArena: mmap(4GB) failed");
    }

    // Sequential hint – we scan the arena front-to-back.
    madvise(base_, TOTAL_BYTES, MADV_SEQUENTIAL);
    LOGI("4 GB arena mapped at %p", base_);
}

MemoryArena::~MemoryArena() {
    if (base_ && base_ != MAP_FAILED) {
        munmap(base_, TOTAL_BYTES);
    }
}

void* MemoryArena::perm_alloc(size_t bytes, size_t align) {
    size_t off = align_up(cursor_, align);
    size_t end = off + bytes;
    if (end > TOTAL_BYTES) {
        LOGE("perm_alloc OOM: need %zu, have %zu", bytes, TOTAL_BYTES - cursor_);
        return nullptr;
    }
    cursor_   = end;
    perm_end_ = end;
    return base_ + off;
}

void MemoryArena::scratch_begin() {
    // Mark the end of permanent zone; scratch starts here.
    perm_end_ = cursor_;
}

void* MemoryArena::scratch_alloc(size_t bytes, size_t align) {
    size_t off = align_up(cursor_, align);
    size_t end = off + bytes;
    if (end > TOTAL_BYTES) {
        LOGE("scratch_alloc OOM: need %zu, have %zu", bytes, TOTAL_BYTES - cursor_);
        return nullptr;
    }
    cursor_ = end;
    return base_ + off;
}

void MemoryArena::scratch_reset() {
    // Release physical pages back to the OS for scratch region.
    size_t scratch_size = cursor_ - perm_end_;
    if (scratch_size > 0) {
        madvise(base_ + perm_end_, scratch_size, MADV_DONTNEED);
    }
    cursor_ = perm_end_;
}

size_t MemoryArena::used_bytes() const  { return cursor_; }
size_t MemoryArena::scratch_bytes() const { return cursor_ - perm_end_; }
