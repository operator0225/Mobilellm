cmake_minimum_required(VERSION 3.22)
project(mobilellm CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Compiler flags for Snapdragon 8 Elite (ARM v9.2-A) ───────────────────────
# -march: ARMv9.2-A with SVE2, AES, SHA3, and BF16
# -O3: aggressive optimisation
# -ffast-math: allow floating-point reassociation (safe for inference)
# -fno-finite-math-only: keep Inf/NaN handling for softmax stability
set(ARCH_FLAGS
    "-march=armv9.2-a+sve2+bf16+i8mm"
    "-mtune=cortex-x4"
    "-O3"
    "-ffast-math"
    "-fno-finite-math-only"
    "-funroll-loops"
    "-fvectorize"
)
string(JOIN " " ARCH_FLAGS_STR ${ARCH_FLAGS})
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${ARCH_FLAGS_STR}")

# ── Link-time optimisation ────────────────────────────────────────────────────
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)

# ── Source files ──────────────────────────────────────────────────────────────
set(SOURCES
    memory_arena.cpp
    gguf.cpp
    ops.cpp
    model.cpp
    tokenizer.cpp
    transformer.cpp
    jni_bridge.cpp
)

add_library(mobilellm SHARED ${SOURCES})

target_include_directories(mobilellm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# ── Android system libraries ──────────────────────────────────────────────────
find_library(log-lib    log)
find_library(android-lib android)

target_link_libraries(mobilellm
    ${log-lib}
    ${android-lib}
)

# ── Optimisation: strip debug symbols in release ──────────────────────────────
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    target_link_options(mobilellm PRIVATE -Wl,--strip-all)
endif()
