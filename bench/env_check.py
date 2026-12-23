#!/usr/bin/env python3
"""Run this first, everywhere. It answers "will vLLM even start here?" before you
burn quota finding out the slow way.

  python bench/env_check.py            # human-readable
  python bench/env_check.py --json     # for the results folder
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import gpu_info  # noqa: E402

# Which compute capabilities (cc) each backend accepts, copied from the checks in
# vLLM v0.35.0 (flash_attn_interface.py, flashinfer.py, triton_attn.py).
# vLLM re-checks all of this at startup; this table is only for a quick heads-up.
BACKENDS = {
    "FLASH_ATTN (FA2)": ("8.0 or newer", lambda cc: cc >= (8, 0)),
    "FLASH_ATTN (FA3)": ("9.x only", lambda cc: cc[0] == 9),
    "FLASH_ATTN (FA4)": ("9.x, 10.x or 11.x", lambda cc: cc[0] in (9, 10, 11)),
    # vLLM raised this floor from 7.5 to 8.0 because of a FlashInfer bug on Turing.
    "FLASHINFER": ("8.0 to 12.1", lambda cc: (8, 0) <= cc <= (12, 1)),
    "TRITON_ATTN": ("any", lambda cc: True),
    "FLEX_ATTENTION": ("any", lambda cc: True),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    info = gpu_info()
    if args.json:
        print(json.dumps(info, indent=2, default=str))
        return

    print(f"python   {info['python']}")
    print(f"torch    {info.get('torch')} (built for CUDA {info.get('torch_cuda')}, available={info.get('cuda_available')})")
    print(f"vllm     {info.get('vllm')}")
    print(f"driver supports up to CUDA {info.get('driver_max_cuda')}")
    gpus = info.get("gpus") or []
    if not gpus:
        print("\nNo NVIDIA GPU visible. vLLM's CUDA build will not run here.")
        return
    for i, g in enumerate(gpus):
        print(f"GPU{i}     {g['name']}  cc={g['compute_cap']}  driver={g['driver']}  mem={g['memory']}")

    warnings: list[str] = []
    major, minor = (int(x) for x in gpus[0]["compute_cap"].split("."))
    cc = (major, minor)
    if cc < (7, 5):
        warnings.append(
            f"Compute capability {major}.{minor} is below vLLM's floor of 7.5: "
            "vLLM will not run on this GPU."
        )
    if cc < (8, 0):
        warnings.append("No bfloat16 on this GPU: pass --dtype half (vLLM will otherwise cast or refuse).")
    torch_cuda = info.get("torch_cuda") or ""
    try:
        drv_major = int(gpus[0]["driver"].split(".")[0])
    except ValueError:
        drv_major = 0
    if torch_cuda.startswith("13") and drv_major and drv_major < 580:
        warnings.append(
            f"torch is built for CUDA {torch_cuda} but the driver is {gpus[0]['driver']} (< 580). "
            "CUDA 13 needs driver 580 or newer. Use a newer driver, or install the last "
            "CUDA 12.9 build of vLLM (0.32.0, see README)."
        )
    # Links show up as NV1, NV2...; the legend always contains the literal text "NV#".
    if len(gpus) > 1 and info.get("topology") and not re.search(r"\bNV\d+\b", info["topology"]):
        warnings.append("Multiple GPUs but no NVLink in `nvidia-smi topo -m`: tensor parallel will go over PCIe.")

    print("\nAttention backends this GPU is *allowed* to try:")
    for name, (needs, allowed) in BACKENDS.items():
        ok = allowed(cc)
        print(f"  {'yes' if ok else ' no'}  {name}" + ("" if ok else f"  (needs compute capability {needs})"))
    if warnings:
        print("\nHeads-up:")
        for w in warnings:
            print("  -", w)


if __name__ == "__main__":
    main()
