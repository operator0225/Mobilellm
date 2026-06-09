package com.mobilellm

import android.content.Context
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject

/**
 * Kotlin wrapper around the native inference engine.
 * All heavy work (model loading, generation) runs on IO/Default dispatchers.
 */
class LlmEngine private constructor(private val handle: Long) {

    // ── Token streaming callback interface ───────────────────────────────────
    interface GenerationCallback {
        /** Called for each generated token. Return true to continue, false to stop. */
        fun onToken(token: String): Boolean
        fun onDone()
        fun onError(message: String)
    }

    // ── Native declarations ──────────────────────────────────────────────────
    private external fun nativeGenerate(
        handle: Long, prompt: String, maxNewTokens: Int, callback: GenerationCallback)
    private external fun nativeStop(handle: Long)
    private external fun nativeDestroy(handle: Long)
    private external fun nativeMemStats(handle: Long): String

    // ── Public API ────────────────────────────────────────────────────────────
    fun generate(prompt: String, maxNewTokens: Int = 256, callback: GenerationCallback) {
        nativeGenerate(handle, prompt, maxNewTokens, callback)
    }

    fun stop() = nativeStop(handle)

    fun memStats(): JSONObject = JSONObject(nativeMemStats(handle))

    fun destroy() {
        nativeDestroy(handle)
        Log.i(TAG, "Engine destroyed")
    }

    // ── Companion / factory ──────────────────────────────────────────────────
    companion object {
        private const val TAG = "LlmEngine"

        init {
            System.loadLibrary("mobilellm")
        }

        @JvmStatic
        private external fun nativeCreate(
            modelPath: String,
            maxSeq: Int,
            nThreads: Int,
            temperature: Float,
            topP: Float,
            topK: Int,
        ): Long

        /**
         * Loads the model from [config].
         * Must be called off the main thread.
         * Throws [RuntimeException] on load failure.
         */
        suspend fun load(config: ModelConfig): LlmEngine = withContext(Dispatchers.IO) {
            require(config.isValid) { "Model file not found: ${config.modelPath}" }

            Log.i(TAG, "Loading model: ${config.modelPath}  " +
                    "(${config.modelFile.length() / 1_000_000} MB)")

            val handle = nativeCreate(
                config.modelPath,
                config.maxSeq,
                config.nThreads,
                config.temperature,
                config.topP,
                config.topK,
            )
            if (handle == 0L) throw RuntimeException("Native engine init failed")
            LlmEngine(handle)
        }
    }
}
