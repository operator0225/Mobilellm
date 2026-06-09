package com.mobilellm

import android.app.Application
import android.os.Environment
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class UiState(
    val status: Status    = Status.IDLE,
    val output: String    = "",
    val tokenCount: Int   = 0,
    val tokensPerSec: Float = 0f,
    val errorMsg: String  = "",
    val memStats: String  = "",
)

enum class Status { IDLE, LOADING, GENERATING, DONE, ERROR }

class InferenceViewModel(app: Application) : AndroidViewModel(app) {

    private val _ui = MutableStateFlow(UiState())
    val ui: StateFlow<UiState> = _ui.asStateFlow()

    private var engine: LlmEngine? = null
    private var genJob: Job? = null

    // Default model path on external storage
    val defaultModelPath: String get() =
        File(Environment.getExternalStorageDirectory(), "models/gpt-oss-120b-q4km.gguf")
            .absolutePath

    // ── Load model ────────────────────────────────────────────────────────────
    fun loadModel(modelPath: String = defaultModelPath) {
        if (_ui.value.status == Status.LOADING) return
        _ui.update { it.copy(status = Status.LOADING, output = "", errorMsg = "") }

        viewModelScope.launch {
            try {
                val config = ModelConfig.forGptOss120B(modelPath)
                engine?.destroy()
                engine = LlmEngine.load(config)
                val stats = engine!!.memStats()
                _ui.update { it.copy(
                    status   = Status.IDLE,
                    memStats = "Layers: ${stats.optInt("layers")}  " +
                               "KV: ${stats.optInt("kv_heads")} heads  " +
                               "Arena: ${stats.optDouble("arena_perm_mb", 0.0).toInt()} MB"
                ) }
            } catch (e: Exception) {
                _ui.update { it.copy(status = Status.ERROR, errorMsg = e.message ?: "Unknown error") }
            }
        }
    }

    // ── Generate ──────────────────────────────────────────────────────────────
    fun generate(prompt: String) {
        val eng = engine ?: run {
            _ui.update { it.copy(status = Status.ERROR, errorMsg = "Load a model first") }
            return
        }
        if (_ui.value.status == Status.GENERATING) return

        _ui.update { it.copy(status = Status.GENERATING, output = "", tokenCount = 0) }
        val startMs = System.currentTimeMillis()

        genJob = viewModelScope.launch(Dispatchers.IO) {
            eng.generate(prompt, maxNewTokens = 256, object : LlmEngine.GenerationCallback {
                override fun onToken(token: String): Boolean {
                    val count = _ui.value.tokenCount + 1
                    val elapsed = (System.currentTimeMillis() - startMs) / 1000f
                    val tps = if (elapsed > 0) count / elapsed else 0f
                    _ui.update { it.copy(
                        output      = it.output + token,
                        tokenCount  = count,
                        tokensPerSec = tps,
                    ) }
                    return true
                }
                override fun onDone() {
                    _ui.update { it.copy(status = Status.DONE) }
                }
                override fun onError(message: String) {
                    _ui.update { it.copy(status = Status.ERROR, errorMsg = message) }
                }
            })
        }
    }

    fun stopGeneration() {
        engine?.stop()
        genJob?.cancel()
        _ui.update { it.copy(status = Status.IDLE) }
    }

    override fun onCleared() {
        super.onCleared()
        engine?.destroy()
        engine = null
    }
}
