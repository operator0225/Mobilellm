#!/usr/bin/env bash
# Benchmark GPT-OSS 120B inference on Galaxy S25
# Run after pushing the APK and model to the device.

set -euo pipefail

PACKAGE="com.mobilellm"
MODEL_PATH="/sdcard/models/gpt-oss-120b-q4km.gguf"

echo "=== Galaxy S25 – GPT-OSS 120B Benchmark ==="

# Device info
echo ""
echo "--- Device ---"
adb shell getprop ro.product.model
adb shell getprop ro.hardware

# RAM info
echo ""
echo "--- Memory ---"
adb shell cat /proc/meminfo | grep -E "MemTotal|MemFree|MemAvailable"

# CPU frequency
echo ""
echo "--- CPU cores ---"
for cpu in /sys/devices/system/cpu/cpu{0..7}; do
    freq=$(adb shell "cat ${cpu}/cpufreq/cpuinfo_max_freq 2>/dev/null || echo N/A")
    echo "  $(basename $cpu): max ${freq} kHz"
done

# UFS read speed
echo ""
echo "--- Storage read speed ---"
adb shell "dd if=$MODEL_PATH of=/dev/null bs=1M count=512 2>&1 | tail -1" || true

# Model file size
echo ""
echo "--- Model file ---"
adb shell ls -lh "$MODEL_PATH" 2>/dev/null || echo "  Model not found at $MODEL_PATH"

# Run a quick logcat capture during inference
echo ""
echo "--- Starting inference log capture ---"
echo "  Launch the app, load the model, and run a prompt."
echo "  Token/s will appear in logcat tagged 'Transformer'."
adb logcat -s "Transformer:I" "LlmJNI:I" "Model:I" "MemArena:I" \
           --pid=$(adb shell pidof $PACKAGE 2>/dev/null | head -1) 2>/dev/null || \
    echo "  (App not running – launch MobileLLM first)"
