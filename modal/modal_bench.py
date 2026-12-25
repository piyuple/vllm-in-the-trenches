"""Run the benchmarks on Modal GPUs, then pull the results back to your laptop.

Setup (once):
    uv sync && uv run modal setup

Run everything from the repo root:

    # What driver / CUDA / vLLM do we get? Run this first, it costs a few cents.
    uv run modal run modal/modal_bench.py::env --gpu T4

    # Smoke test: one config, so a broken setup costs cents. Reports ignore the "smoke" tag.
    uv run modal run modal/modal_bench.py::main --gpu T4 --suite attn --tag smoke \
        --extra "--dtypes half --backends auto --repeats 1"

    # Attention sweep on one GPU: dtype x backend x FlashAttention version.
    # --detach keeps it running if your laptop sleeps or loses the network.
    uv run modal run --detach modal/modal_bench.py::main --gpu L4 --suite attn

    # Prompt speed by prompt length, for two or more kernels
    uv run modal run --detach modal/modal_bench.py::main --gpu L4 --suite length --extra "--backends auto,TRITON_ATTN"

    # The same sweep on several GPUs in parallel. Only if your laptop stays awake and
    # online: when it disconnects Modal stops the app, and --detach would keep only
    # the last GPU's run alive.
    uv run modal run modal/modal_bench.py::matrix --gpus T4,L4,A100-40GB,H100

    # KV cache experiments (no cache vs cache, HF static vs vLLM paged, prefix caching)
    uv run modal run modal/modal_bench.py::main --gpu L4 --suite kv --extra "--dtype bfloat16"

    # Speculative decoding on an A100
    uv run modal run modal/modal_bench.py::main --gpu A100-40GB --suite spec --model Qwen/Qwen3-8B \
        --extra "--methods baseline,ngram,eagle3 --eagle3-model RedHatAI/Qwen3-8B-speculator.eagle3"

Results are appended to ./results/<suite>.jsonl on your machine, next to the Kaggle
results, so bench/report.py sees everything. A copy (plus full logs) is saved to the
Modal Volume "vllm-trenches-results" while the run is going. If you lost the connection
during a detached run, wait until the app has stopped, then fetch the results yourself:

    uv run modal volume get vllm-trenches-results / modal_out
    cat modal_out/*/attn.jsonl >> results/attn.jsonl    # same for kv and spec

Merging a run twice is harmless: the report keeps one result per config, the newest.

Prices (modal.com/pricing, Dec 2026, billed per second, $30/month of credit on Starter):
    T4 $0.54/h, L4 $0.74/h, A10 $0.99/h, A100-40GB $2.19/h, H100 $4.29/h, B200 $7.49/h
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from collections import deque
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
    # FlashInfer's precompiled kernels, so they aren't compiled at startup on the GPU's clock.
    # The vllm command refuses to run without a GPU, so this one build step gets a cheap one.
    .run_commands("vllm download-kernels", gpu="L4")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(BENCH_DIR, "/root/bench")
)

app = modal.App("vllm-trenches-bench", image=image)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
results = modal.Volume.from_name("vllm-trenches-results", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache, "/results": results}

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


@app.function(gpu="L4", volumes=VOLUMES, timeout=180 * 60)
def run_bench(script: str, args: list[str], run_name: str) -> dict:
    """Run one benchmark script; return the JSONL lines it produced plus a log tail."""
    out_file = Path("/results") / run_name / script.replace("_bench.py", ".jsonl")
    cmd = ["python", "-u", f"/root/bench/{script}", *args, "--out", str(out_file)]
    print("running:", shlex.join(cmd), flush=True)
    tail: deque[str] = deque(maxlen=60)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:  # stream, so progress shows up live in your terminal
        print(line, end="", flush=True)
        tail.append(line)
    returncode = proc.wait()
    for volume in VOLUMES.values():
        volume.commit()
    lines = out_file.read_text().splitlines() if out_file.exists() else []
    return {"lines": lines, "tail": "".join(tail), "returncode": returncode}


SCRIPTS = {"attn": "attn_bench.py", "kv": "kv_bench.py", "spec": "spec_bench.py", "length": "length_bench.py"}

# What to sweep on each GPU. Forced FlashAttention versions a GPU can't run are kept on
# purpose: the refusal (or silent fallback) is a result, and it fails fast.
FA_ALL = "FLASH_ATTN:2,FLASH_ATTN:3,FLASH_ATTN:4"
FULL = f"--dtypes half,bfloat16 --backends auto,{FA_ALL},FLASHINFER,TRITON_ATTN,FLEX_ATTENTION"
GPU_PLANS = {
    # Only a cross-check of Kaggle's T4: fp32 and the bf16 refusal are measured there for free.
    "T4": "--dtypes half --backends auto,TRITON_ATTN,FLEX_ATTENTION",
    # The priciest GPU, so only one precision.
    "B200": FULL.replace("half,bfloat16", "half"),
}


def _run_name(gpu: str, suite: str) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{gpu.lower()}-{suite}"


def _append_local(suite: str, lines: list[str]) -> Path:
    local = Path("results") / f"{suite}.jsonl"
    local.parent.mkdir(exist_ok=True)
    with local.open("a") as f:
        for line in lines:
            f.write(line + "\n")
    return local


@app.local_entrypoint()
def matrix(gpus: str = "T4,L4,A100-40GB,H100", model: str = "Qwen/Qwen3-1.7B", repeats: int = 3):
    """Run the attention sweep on several GPUs in parallel (each GPU is its own container)."""
    calls = {}
    for gpu in [g.strip() for g in gpus.split(",") if g.strip()]:
        plan = GPU_PLANS.get(gpu, FULL)
        args = ["--model", model, "--tag", f"modal-{gpu.lower()}", "--repeats", str(repeats), *shlex.split(plan)]
        print(f"spawning {gpu}: {plan}")
        fn = run_bench.with_options(gpu=GPU_REQUEST.get(gpu, gpu))
        calls[gpu] = fn.spawn("attn_bench.py", args, _run_name(gpu, "attn"))
    for gpu, call in calls.items():
        try:
            result = call.get()
        except Exception as e:  # noqa: BLE001 - one GPU failing shouldn't lose the others
            print(f"{gpu}: container failed: {e}")
            continue
        path = _append_local("attn", result["lines"])
        print(f"{gpu}: {len(result['lines'])} records -> {path}")


@app.local_entrypoint()
def main(
    gpu: str = "L4",
    suite: str = "attn",
    model: str = "Qwen/Qwen3-1.7B",
    extra: str = "",
    tag: str = "",
):
    """Run one suite on one GPU. `extra` is passed straight to the benchmark script."""
    if suite not in SCRIPTS:
        raise SystemExit(f"--suite must be one of: {', '.join(SCRIPTS)}")
    # The plan goes first so that anything in --extra overrides it.
    plan = GPU_PLANS.get(gpu, FULL) if suite == "attn" else ""
    args = ["--model", model, "--tag", tag or f"modal-{gpu.lower()}", *shlex.split(plan), *shlex.split(extra)]
    fn = run_bench.with_options(gpu=GPU_REQUEST.get(gpu, gpu))
    result = fn.remote(SCRIPTS[suite], args, _run_name(gpu, suite))
    path = _append_local(suite, result["lines"])
    if result["returncode"] != 0:
        print(f"\n{SCRIPTS[suite]} exited with code {result['returncode']}:\n{result['tail']}")
    print(f"\nappended {len(result['lines'])} records to {path}")
