#!/usr/bin/env python3
"""
Prepare GPT-OSS 120B for Galaxy S25 inference.

Steps:
  1. Download the model (HuggingFace or local)
  2. Convert to GGUF with llama.cpp
  3. Quantise to Q4_K_M
  4. Push to device via ADB

Prerequisites:
  pip install huggingface_hub
  git clone https://github.com/ggerganov/llama.cpp  (set LLAMA_CPP_DIR)
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

LLAMA_CPP_DIR = os.environ.get("LLAMA_CPP_DIR", str(Path.home() / "llama.cpp"))
DEVICE_MODEL_DIR = "/sdcard/models"
MODEL_FILENAME = "gpt-oss-120b-q4km.gguf"


def run(cmd: list[str], **kwargs) -> int:
    print("$", " ".join(str(c) for c in cmd))
    result = subprocess.run(cmd, **kwargs)
    if result.returncode != 0:
        print(f"FAILED (exit {result.returncode})", file=sys.stderr)
    return result.returncode


def download_hf(repo_id: str, local_dir: str):
    from huggingface_hub import snapshot_download
    print(f"Downloading {repo_id} → {local_dir}")
    snapshot_download(repo_id=repo_id, local_dir=local_dir,
                      ignore_patterns=["*.bin", "*.safetensors.index.json"])


def convert_to_gguf(model_dir: str, output_f16: str):
    convert_script = Path(LLAMA_CPP_DIR) / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        sys.exit(f"convert_hf_to_gguf.py not found in {LLAMA_CPP_DIR}")

    return run([sys.executable, str(convert_script),
                model_dir, "--outtype", "f16", "--outfile", output_f16])


def quantise(f16_gguf: str, q4km_gguf: str):
    quantise_bin = Path(LLAMA_CPP_DIR) / "build" / "bin" / "llama-quantize"
    if not quantise_bin.exists():
        # Try legacy path
        quantise_bin = Path(LLAMA_CPP_DIR) / "quantize"
    if not quantise_bin.exists():
        sys.exit(f"llama-quantize not found – build llama.cpp first:\n"
                 f"  cd {LLAMA_CPP_DIR} && cmake -B build && cmake --build build -j")

    return run([str(quantise_bin), f16_gguf, q4km_gguf, "Q4_K_M"])


def push_to_device(local_gguf: str):
    # Ensure model directory exists on device
    run(["adb", "shell", f"mkdir -p {DEVICE_MODEL_DIR}"])
    dest = f"{DEVICE_MODEL_DIR}/{MODEL_FILENAME}"
    file_gb = Path(local_gguf).stat().st_size / 1e9
    print(f"Pushing {file_gb:.1f} GB to device {dest} …")
    return run(["adb", "push", local_gguf, dest])


def main():
    ap = argparse.ArgumentParser(description="Prepare GPT-OSS 120B for Galaxy S25")
    ap.add_argument("--repo",   default="", help="HuggingFace repo id")
    ap.add_argument("--model-dir", default="./model_hf", help="Local HF model directory")
    ap.add_argument("--work-dir",  default="./work",     help="Working directory for GGUF files")
    ap.add_argument("--push",   action="store_true",     help="Push to connected device via ADB")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-convert",  action="store_true")
    ap.add_argument("--skip-quantise", action="store_true")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    f16_gguf = str(work / "gpt-oss-120b-f16.gguf")
    q4km_gguf = str(work / MODEL_FILENAME)

    if not args.skip_download and args.repo:
        download_hf(args.repo, args.model_dir)

    if not args.skip_convert:
        if convert_to_gguf(args.model_dir, f16_gguf) != 0:
            sys.exit(1)

    if not args.skip_quantise:
        if quantise(f16_gguf, q4km_gguf) != 0:
            sys.exit(1)

    print(f"\nQ4_K_M model ready: {q4km_gguf}")

    if args.push:
        push_to_device(q4km_gguf)
        print(f"\nModel pushed to device at {DEVICE_MODEL_DIR}/{MODEL_FILENAME}")
        print("Open MobileLLM app and enter path:")
        print(f"  {DEVICE_MODEL_DIR}/{MODEL_FILENAME}")


if __name__ == "__main__":
    main()
