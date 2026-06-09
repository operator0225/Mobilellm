package com.mobilellm

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.Settings
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.mobilellm.databinding.ActivityMainBinding
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private val vm: InferenceViewModel by viewModels()

    // Permission launcher for Android 11+ storage access
    private val storagePermLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { loadModel() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setupUI()
        observeState()
    }

    // ── UI wiring ─────────────────────────────────────────────────────────────
    private fun setupUI() {
        binding.btnLoadModel.setOnClickListener {
            checkStoragePermAndLoad()
        }

        binding.btnGenerate.setOnClickListener {
            val prompt = binding.editPrompt.text.toString().trim()
            if (prompt.isEmpty()) {
                Toast.makeText(this, "Enter a prompt", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            vm.generate(prompt)
        }

        binding.btnStop.setOnClickListener {
            vm.stopGeneration()
        }
    }

    private fun observeState() {
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                vm.ui.collect { state ->
                    binding.apply {
                        // Status chip
                        val chipText = when (state.status) {
                            Status.IDLE       -> "Ready"
                            Status.LOADING    -> "Loading model…"
                            Status.GENERATING -> "Generating  ${state.tokensPerSec.format(2)} tok/s"
                            Status.DONE       -> "Done  ${state.tokenCount} tokens  " +
                                                  "${state.tokensPerSec.format(2)} tok/s"
                            Status.ERROR      -> "Error"
                        }
                        tvStatus.text = chipText

                        // Model stats
                        tvMemStats.text = state.memStats
                        tvMemStats.visibility = if (state.memStats.isEmpty()) View.GONE else View.VISIBLE

                        // Output text
                        tvOutput.text = state.output

                        // Error banner
                        tvError.visibility = if (state.errorMsg.isEmpty()) View.GONE else View.VISIBLE
                        tvError.text = state.errorMsg

                        // Button states
                        btnLoadModel.isEnabled  = state.status != Status.LOADING
                        btnGenerate.isEnabled   = state.status == Status.IDLE || state.status == Status.DONE
                        btnStop.visibility      = if (state.status == Status.GENERATING) View.VISIBLE else View.GONE

                        // Progress bar
                        progressBar.visibility  = if (state.status == Status.LOADING ||
                                                       state.status == Status.GENERATING)
                                                      View.VISIBLE else View.GONE
                    }
                }
            }
        }
    }

    // ── Storage permission ────────────────────────────────────────────────────
    private fun checkStoragePermAndLoad() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            if (!Environment.isExternalStorageManager()) {
                val intent = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                    Uri.parse("package:$packageName"))
                storagePermLauncher.launch(intent)
                return
            }
        } else {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.READ_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE), 1)
                return
            }
        }
        loadModel()
    }

    private fun loadModel() {
        val path = binding.editModelPath.text.toString().ifBlank { vm.defaultModelPath }
        vm.loadModel(path)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>,
                                            grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 1 && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            loadModel()
        }
    }

    private fun Float.format(digits: Int) = "%.${digits}f".format(this)
}
