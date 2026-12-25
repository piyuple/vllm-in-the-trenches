#!/usr/bin/env python3
"""Does vLLM's own Triton attention kernel use the tensor cores?

tensor_cores.py compiles a tiny matrix multiply. This compiles the kernel that vLLM really
runs: it downloads the source from vLLM's GitHub, lets vLLM's own launch code choose the
settings for one 8,000-token prompt on Qwen3-1.7B, compiles that for each GPU generation
and counts the instructions. Needs no GPU and no vLLM install:

    uv run --no-project --python 3.13 --with triton==3.8.0 --with numpy --with setuptools \\
        --with torch --index https://download.pytorch.org/whl/cpu python bench/vllm_kernel.py
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import logging
import re
import sys
import tempfile
import types
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import append_jsonl, now_iso  # noqa: E402

SOURCE = "https://raw.githubusercontent.com/vllm-project/vllm/v{version}/vllm/v1/attention/ops/{name}.py"
GPUS = {"T4": 75, "A100": 80, "L4": 89, "H100": 90, "B200": 100}  # compute capability x 10


class Platform:
    """Stands in for vLLM's platform object, which wants a real GPU."""

    arch = 0

    def fp8_dtype(self):
        import torch  # noqa: PLC0415

        return torch.float8_e4m3fn

    def is_rocm(self) -> bool:
        return False

    def is_xpu(self) -> bool:
        return False

    def is_device_capability_family(self, capability: int) -> bool:
        return self.arch // 10 * 10 == capability


def load_kernel(version: str, platform: Platform):
    """Import vLLM's kernel file on its own, with stand-ins for the few vLLM modules it needs."""
    import triton  # noqa: PLC0415
    import triton.language as tl  # noqa: PLC0415

    def module(name: str, **attrs):
        m = types.ModuleType(name)
        m.__path__ = []
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    for name in ("vllm", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops"):
        module(name)
    sys.modules["vllm"].envs = module("vllm.envs", VLLM_BATCH_INVARIANT=False)
    module("vllm.logger", init_logger=logging.getLogger)
    module("vllm.platforms", current_platform=platform)
    module("vllm.triton_utils", triton=triton, tl=tl)
    quant = types.SimpleNamespace(NONE=0, FP8_PER_TENSOR=1, INT8_PER_TOKEN_HEAD=2, FP8_PER_TOKEN_HEAD=3, INT4_PER_TOKEN_HEAD=4)
    module("vllm.v1.kv_cache_interface", KVQuantMode=quant)

    folder = Path(tempfile.mkdtemp(prefix="vllm-kernel-"))
    for name in ("triton_attention_helpers", "triton_unified_attention"):
        path = folder / f"{name}.py"
        with urllib.request.urlopen(SOURCE.format(version=version, name=name), timeout=60) as r:
            text = r.read().decode()
        # The one annotation that reads the quantization enum's type rather than a value.
        path.write_text(text.replace("kv_quant_mode: KVQuantMode =", "kv_quant_mode="))
        spec = importlib.util.spec_from_file_location(f"vllm.v1.attention.ops.{name}", path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
    return m


def launch_args(ops, tokens: int) -> dict:
    """What vLLM would launch the kernel with, for one prompt on Qwen3-1.7B."""
    import torch  # noqa: PLC0415

    heads, kv_heads, dim, block = 16, 8, 128, 64  # Qwen3-1.7B, and vLLM 0.35's block size
    seen: dict = {}

    class Recorder:
        def __getitem__(self, grid):
            return lambda **kwargs: seen.update(kwargs)

    kernel, ops.kernel_unified_attention = ops.kernel_unified_attention, Recorder()
    q = torch.zeros(tokens, heads, dim, dtype=torch.float16)
    blocks = tokens // block + 1
    k, v = (torch.zeros(blocks, block, kv_heads, dim, dtype=torch.float16) for _ in range(2))
    ints = lambda *x: torch.tensor(x, dtype=torch.int32)  # noqa: E731
    try:
        ops.unified_attention(q, k, v, torch.zeros_like(q), ints(0, tokens), tokens, ints(tokens), tokens, dim**-0.5, True,
                              (-1, -1), torch.zeros(1, blocks, dtype=torch.int32), 0, None, None, None)
    finally:
        ops.kernel_unified_attention = kernel
    return seen


def count(ops, args: dict, arch: int) -> dict:
    """Compile the kernel for one GPU generation and count its multiply instructions."""
    import torch  # noqa: PLC0415
    import triton  # noqa: PLC0415
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    options = {k: args[k] for k in ("num_warps", "num_stages") if k in args}
    pointers = {torch.float16: "*fp16", torch.int32: "*i32"}
    signature, constants = {}, {}
    kernel = ops.kernel_unified_attention
    for name, p in inspect.signature(kernel.fn).parameters.items():
        value = args.get(name, p.default)
        if value is None or "constexpr" in str(p.annotation):
            signature[name], constants[name] = "constexpr", value
        elif isinstance(value, torch.Tensor):
            signature[name] = pointers[value.dtype]
        elif isinstance(value, float):
            signature[name] = "fp32"
        else:
            signature[name] = "i64" if "int64" in str(p.annotation) else "i32"
    src = ASTSource(fn=kernel, signature=signature, constexprs=constants)
    ptx = triton.compile(src, target=GPUTarget("cuda", arch, 32), options=options).asm["ptx"]
    return {"mma": len(re.findall(r"\bmma", ptx)), "fma": len(re.findall(r"\bfma", ptx))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm", default="0.35.0", help="which vLLM release to take the kernel from")
    ap.add_argument("--tokens", type=int, default=8000)
    ap.add_argument("--out", default="results/vllm_kernel.jsonl")
    args = ap.parse_args()

    import triton  # noqa: PLC0415

    platform = Platform()
    ops = load_kernel(args.vllm, platform)
    print(f"Triton {triton.__version__}, vLLM {args.vllm}'s attention kernel, one {args.tokens:,}-token prompt in fp16:")
    counts = {}
    for gpu, arch in GPUS.items():
        platform.arch = arch
        counts[f"sm{arch}"] = c = count(ops, launch_args(ops, args.tokens), arch)
        print(f"  {gpu:4} (sm{arch}): {c['mma']:5d} tensor-core (mma)  {c['fma']:5d} ordinary (fma)", flush=True)
    append_jsonl(args.out, {"bench": "vllm_kernel", "vllm": args.vllm, "triton": triton.__version__, "tokens": args.tokens,
                            "finished": now_iso(), "counts": counts})


if __name__ == "__main__":
    main()
