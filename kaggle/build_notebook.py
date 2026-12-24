#!/usr/bin/env python3
"""Build the Kaggle notebooks from the scripts in bench/:

  vllm_bench_kaggle.ipynb      the full run, about 3.5 hours
  vllm_followup_kaggle.ipynb   checks that came up afterwards, about 25 minutes

The bench scripts are embedded with %%writefile so the notebook is
self-contained: upload it to Kaggle, set Accelerator = "GPU T4 x2",
Internet = On, and Run All.

    python kaggle/build_notebook.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
FILES = ["common.py", "env_check.py", "_triton_kernel.py", "tensor_cores.py", "attn_bench.py", "kv_bench.py", "spec_bench.py", "single_stream.py", "length_bench.py", "report.py"]

# One place for the version: read it from the Modal app.
VLLM_VERSION = re.search(r'"VLLM_VERSION", "([\d.]+)"', (ROOT / "modal" / "modal_bench.py").read_text()).group(1)


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": src.strip("\n").splitlines(keepends=True),
    }


cells = [
    md(
        """
# vLLM in the trenches: Kaggle T4 x2 run

Before you press Run All:

1. **Settings → Accelerator → GPU T4 x2.** (The P100 you may see in older guides was retired in September 2026.)
2. **Settings → Internet → On** (needs a phone-verified account).
3. Optional: add a Kaggle secret called `HF_TOKEN` if you swap in a gated model.

Every benchmark config runs in its own subprocess, so a crash or OOM in one
config is recorded and the sweep moves on. Results land in `/kaggle/working/results/`.
"""
    ),
    code(
        """
!nvidia-smi
!nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv
!nvidia-smi topo -m
!python --version
!free -g
!df -h / /kaggle/working
"""
    ),
    md(
        f"""
## Install vLLM

Pinned to {VLLM_VERSION}, the same version `modal/modal_bench.py` uses: comparing GPUs only
works if vLLM is the same. This version needs an NVIDIA driver 580 or newer (CUDA 13),
so check the `nvidia-smi` output above first.

Kaggle comes with its own PyTorch, built for a different CUDA version than the one on Modal.
uv would keep it, so the install replaces it on purpose. The cell must print `cuda 13.0`.
"""
    ),
    code(
        f"""
%%time
!pip install -q -U uv
!uv pip install --system "vllm=={VLLM_VERSION}" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio > install.log 2>&1 || (echo "uv failed, falling back to pip" && pip install -q "vllm=={VLLM_VERSION}" >> install.log 2>&1); tail -n 5 install.log
!python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, 'cuda', torch.version.cuda)"
"""
    ),
    code(
        """
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded")
except Exception as e:
    print("no HF_TOKEN secret (fine for Qwen3):", type(e).__name__)
os.makedirs("bench", exist_ok=True)
"""
    ),
    md("## Benchmark scripts (generated from the repo's `bench/` folder)"),
]

for name in FILES:
    cells.append(code(f"%%writefile bench/{name}\n" + (BENCH / name).read_text()))

setup = list(cells)
followup = setup + [
    md("## Does the prompt length explain why the T4 feels slow?"),
    code("!CUDA_VISIBLE_DEVICES=0 python bench/length_bench.py --dtype half --tag kaggle-t4"),
    md("## Why is one request alone slower per step than four?"),
    code("!CUDA_VISIBLE_DEVICES=0 python bench/single_stream.py --dtype half --tag kaggle-t4"),
    md("## The fp8 KV cache refusal, this time with vLLM's real reason"),
    code("!CUDA_VISIBLE_DEVICES=0 python bench/attn_bench.py --dtypes half --backends TRITON_ATTN --kv-cache-dtypes fp8 --tag kaggle-t4"),
    code("!cd /kaggle/working && zip -qr results-kaggle-followup.zip results && ls -lh results-kaggle-followup.zip"),
]

cells += [
    code("!python bench/env_check.py"),
    md("### Smoke test\n\nOne config, one sample. If this fails, stop and fix it before spending quota on the rest. "
       "The report ignores the `smoke` tag."),
    code("!CUDA_VISIBLE_DEVICES=0 python bench/attn_bench.py --dtypes half --backends auto --repeats 1 --tag smoke"),
    md("## Are the T4's tensor cores used at all?"),
    code("!CUDA_VISIBLE_DEVICES=0 python bench/tensor_cores.py --tag kaggle-t4"),
    md(
        """
## Parts 2 and 3: precision and attention backends on one T4

`FLASH_ATTN`, `FLASHINFER` and `bfloat16` are *expected* to fail here. Keep them in the
list anyway: the error message is the finding. `float32` is slow (no tensor cores), but
its perplexity is the numerical reference that fp16 gets compared against.
"""
    ),
    code(
        """
!CUDA_VISIBLE_DEVICES=0 python bench/attn_bench.py \\
    --model Qwen/Qwen3-1.7B --dtypes half \\
    --backends auto,FLASH_ATTN,FLASHINFER,TRITON_ATTN,FLEX_ATTENTION --tag kaggle-t4
!CUDA_VISIBLE_DEVICES=0 python bench/attn_bench.py \\
    --model Qwen/Qwen3-1.7B --dtypes bfloat16,float32 --backends auto --tag kaggle-t4
"""
    ),
    md("### CUDA graphs vs eager mode"),
    code(
        """
!CUDA_VISIBLE_DEVICES=0 python bench/attn_bench.py \\
    --model Qwen/Qwen3-1.7B --dtypes half --backends TRITON_ATTN --eager true --tag kaggle-t4
"""
    ),
    md(
        """
## Part 4: the KV cache

vLLM can't run without a KV cache or without paging, so the "without" side is
Hugging Face transformers on the same T4. HF batch sizes that run out of memory
are recorded (and bigger ones skipped).
"""
    ),
    code(
        """
!CUDA_VISIBLE_DEVICES=0 python bench/kv_bench.py \\
    --model Qwen/Qwen3-1.7B --dtype half --parts nocache,paged,prefix --tag kaggle-t4
"""
    ),
    md("### Block size, and an fp8 KV cache on a GPU with no fp8 hardware"),
    code(
        """
!CUDA_VISIBLE_DEVICES=0 python bench/attn_bench.py \\
    --model Qwen/Qwen3-1.7B --dtypes half --backends TRITON_ATTN --block-sizes 16,32,128 --tag kaggle-t4
!CUDA_VISIBLE_DEVICES=0 python bench/attn_bench.py \\
    --model Qwen/Qwen3-1.7B --dtypes half --backends TRITON_ATTN --kv-cache-dtypes fp8 --tag kaggle-t4
"""
    ),
    md("## Part 5: speculative decoding, the methods that need no extra model"),
    code(
        """
!CUDA_VISIBLE_DEVICES=0 python bench/spec_bench.py \\
    --model Qwen/Qwen3-1.7B --dtype half \\
    --methods baseline,ngram,ngram_gpu,suffix,suffix_corpus --levels 1,4,16 --tag kaggle-t4
"""
    ),
    md("### Draft model: Qwen3-0.6B drafts, Qwen3-4B verifies"),
    code(
        """
!CUDA_VISIBLE_DEVICES=0 python bench/spec_bench.py \\
    --model Qwen/Qwen3-4B --dtype half --gpu-mem 0.9 \\
    --methods baseline,draft --draft-model Qwen/Qwen3-0.6B --tag kaggle-t4-4b
"""
    ),
    md("### EAGLE-3 on Qwen3-8B across both T4s"),
    code(
        """
!python bench/spec_bench.py \\
    --model Qwen/Qwen3-8B --dtype half --tp 2 --max-model-len 4096 \\
    --methods baseline,eagle3 --eagle3-model RedHatAI/Qwen3-8B-speculator.eagle3 \\
    --tag kaggle-t4x2-8b
"""
    ),
    md(
        """
## Part 6: both T4s, tensor parallel over PCIe

Qwen3-8B in fp16 is ~16 GB of weights: it does not fit on one T4, it does fit on two.
"""
    ),
    code(
        """
!python bench/attn_bench.py \\
    --model Qwen/Qwen3-8B --dtypes half --tp 2 --max-model-len 4096 --prefill-in 3500 \\
    --backends auto --tag kaggle-t4x2-8b
"""
    ),
    md("## Report"),
    code(
        """
!python -c "import matplotlib" 2>/dev/null || pip install -q matplotlib
!python bench/report.py
from IPython.display import Markdown, display, Image
display(Markdown(open("results/report.md").read()))
import glob
for p in sorted(glob.glob("results/charts/*.png")):
    display(Image(p))
"""
    ),
    code(
        """
# Download this zip from the Output panel. The README says how to merge it into the repo.
!cd /kaggle/working && zip -qr results-kaggle.zip results && ls -lh results-kaggle.zip
"""
    ),
]

nb = {
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
for name, content in (("vllm_bench_kaggle.ipynb", cells), ("vllm_followup_kaggle.ipynb", followup)):
    out = Path(__file__).resolve().parent / name
    out.write_text(json.dumps({"cells": content, **nb}, indent=1))
    print("wrote", out.relative_to(ROOT))
