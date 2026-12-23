"""Run the benchmarks on Modal GPUs, then pull the results back to your laptop.

Setup (once):
    pip install modal && modal setup

Run everything from the repo root:

    # What driver / CUDA / vLLM do we get? Run this first, it costs a few cents.
    modal run modal/modal_bench.py::env --gpu T4

Prices (modal.com/pricing, Dec 2026, billed per second, $30/month of credit on Starter):
    T4 $0.54/h, L4 $0.74/h, A10 $0.99/h, A100-40GB $2.19/h, H100 $4.29/h, B200 $7.49/h
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

# Same version as the Kaggle notebook: comparing GPUs only works if vLLM is the same.
VLLM_VERSION = os.environ.get("VLLM_VERSION", "0.35.0")
BENCH_DIR = Path(__file__).resolve().parent.parent / "bench"

# The CUDA *devel* image is deliberate: Triton JIT-compiles a small C launcher at
# runtime and needs a C compiler, which slim images don't have. Modal's own vLLM
# example uses the same base image.
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}")
    # FlashInfer's precompiled kernels. Without them Hopper and Blackwell spend minutes
    # compiling at startup, on the GPU's clock. Not fatal if the download fails.
    .run_commands("vllm download-kernels || true")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(BENCH_DIR, "/root/bench")
)

app = modal.App("vllm-trenches-bench", image=image)

# Modal may hand you an H200 when you ask for an "H100". Great for serving, bad for a
# benchmark that prints "H100" in a table. The exclamation mark turns that off.
GPU_REQUEST = {"H100": "H100!"}


@app.function(gpu="T4", timeout=10 * 60)
def env_check() -> str:
    out = subprocess.run(["python", "/root/bench/env_check.py"], capture_output=True, text=True)
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    return smi + "\n" + out.stdout + out.stderr


@app.local_entrypoint()
def env(gpu: str = "T4"):
    print(env_check.with_options(gpu=GPU_REQUEST.get(gpu, gpu)).remote())
