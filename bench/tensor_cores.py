#!/usr/bin/env python3
"""Do matrix multiplies on this GPU really run on its tensor cores?

vLLM on a T4 falls back to attention kernels written in Triton. Recent Triton versions
compile tl.dot for Turing GPUs (compute capability 7.5) to ordinary fused multiply-adds,
even though a T4 has tensor cores. Two checks:

  triton   compile a 64x64 fp16 matmul for a T4 (7.5) and an A100 (8.0) and count the
           tensor-core instructions ("mma") in the generated code. Needs no GPU.
  cublas   time a matmul the size of a Qwen3-1.7B MLP layer in PyTorch, in fp16, bf16
           and fp32. That is what the linear layers use. Needs a GPU.

    python bench/tensor_cores.py

To see that an older Triton did use the T4's tensor cores (no GPU needed):

    uv run --no-project --python 3.13 --with triton==3.2.0 --with numpy --with setuptools python bench/tensor_cores.py --out /tmp/old-triton.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import append_jsonl, gpu_info, gpu_label, now_iso  # noqa: E402


def triton_check() -> dict:
    import triton  # noqa: PLC0415
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    from _triton_kernel import matmul_tile  # noqa: PLC0415

    out: dict = {"triton": triton.__version__}
    for arch in (75, 80):
        signature = {"A": "*fp16", "B": "*fp16", "C": "*fp16"}
        try:
            src = ASTSource(fn=matmul_tile, signature=signature, constexprs={"M": 64})
        except TypeError:  # Triton before 3.3 called it constants
            src = ASTSource(fn=matmul_tile, signature=signature, constants={"M": 64})
        ptx = triton.compile(src, target=GPUTarget("cuda", arch, 32), options={"num_warps": 4}).asm["ptx"]
        out[f"sm{arch}"] = {"mma": len(re.findall(r"\bmma", ptx)), "fma": len(re.findall(r"\bfma", ptx))}
    return out


def cublas_check(rows: int = 8192, inner: int = 2048, cols: int = 6144) -> dict:
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}
    out = {}
    for name in ("float16", "bfloat16", "float32"):
        dt = getattr(torch, name)
        try:
            a = torch.randn(rows, inner, device="cuda", dtype=dt)
            b = torch.randn(inner, cols, device="cuda", dtype=dt)
            walls = []
            for _ in range(13):
                torch.cuda.synchronize()
                t = time.perf_counter()
                a @ b
                torch.cuda.synchronize()
                walls.append(time.perf_counter() - t)
            out[name] = round(2 * rows * inner * cols / statistics.median(walls[3:]) / 1e12, 2)
        except Exception as e:  # noqa: BLE001 - a refusal is a result
            out[name] = f"{type(e).__name__}: {e}"[:200]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/tensor_cores.jsonl")
    args = ap.parse_args()
    info = gpu_info()
    rec: dict = {"bench": "tensor_cores", "tag": args.tag or gpu_label(info), "env": info, "finished": now_iso()}
    try:
        rec["triton_dot"] = triton_check()
        print(f"Triton {rec['triton_dot']['triton']}, instructions generated for a 64x64 fp16 tl.dot:")
        for arch in ("sm75", "sm80"):
            c = rec["triton_dot"][arch]
            print(f"  {arch}: {c['mma']:5d} tensor-core (mma)  {c['fma']:5d} ordinary (fma)")
    except Exception as e:  # noqa: BLE001
        rec["triton_error"] = f"{type(e).__name__}: {e}"[:300]
        print("Triton check failed:", rec["triton_error"])
    rec["cublas_tflops"] = cublas_check()
    print("PyTorch matmul, 8192x2048 @ 2048x6144, TFLOP/s:", json.dumps(rec["cublas_tflops"]) if rec["cublas_tflops"] else "no GPU")
    append_jsonl(args.out, rec)


if __name__ == "__main__":
    main()
