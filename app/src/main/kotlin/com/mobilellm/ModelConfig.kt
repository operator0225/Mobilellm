package com.mobilellm

import android.os.Parcelable
import kotlinx.parcelize.Parcelize
import java.io.File

@Parcelize
data class ModelConfig(
    val modelPath: String,
    val maxSeq: Int         = 512,
    val nThreads: Int       = 4,
    val temperature: Float  = 0.7f,
    val topP: Float         = 0.9f,
    val topK: Int           = 40,
    val maxNewTokens: Int   = 256,
) : Parcelable {

    val modelFile: File get() = File(modelPath)
    val isValid:   Boolean get() = modelFile.exists() && modelFile.length() > 0

    companion object {
        // Default config tuned for GPT-OSS 120B on Galaxy S25
        // with a 4 GB RAM budget:
        //   - max_seq 512  → KV cache ≈ 512 × 96 × 8 × 128 × 2 × 4B ≈ 402 MB
        //   - 4 threads    → all Oryon efficiency cores + 2 prime cores
        //   - Q4_K_M weights remain in mmap; OS page-evicts cold layers
        fun forGptOss120B(storagePath: String) = ModelConfig(
            modelPath    = storagePath,
            maxSeq       = 512,
            nThreads     = 4,
            temperature  = 0.7f,
            topP         = 0.9f,
            topK         = 40,
            maxNewTokens = 256,
        )

        // Minimal footprint: shorter context, greedy decoding
        fun minimal(storagePath: String) = ModelConfig(
            modelPath    = storagePath,
            maxSeq       = 256,
            nThreads     = 2,
            temperature  = 0.0f,   // greedy
            topP         = 1.0f,
            topK         = 1,
            maxNewTokens = 128,
        )
    }
}
