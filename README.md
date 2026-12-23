# vLLM in the trenches

What does vLLM actually do differently on a free Kaggle T4, an L4, an A100 and an H100?
These are the benchmark scripts behind my blog post on [piyuple.dev](https://piyuple.dev),
covering precision, attention backends, the KV cache and speculative decoding.

## Files

| File | What it does | Post |
|---|---|---|
| `bench/common.py` | Shared helpers. Not run directly | |
| `bench/env_check.py` | Will vLLM start on this GPU, and which backends can it use? | Part 1 |
| `bench/attn_bench.py` | dtypes × attention backends × FlashAttention versions, with a perplexity check | Parts 2 and 3 |
| `bench/kv_bench.py` | No KV cache vs cache, static batching vs vLLM, prefix caching | Part 4 |
| `bench/spec_bench.py` | Speculative decoding methods × prompt type × batch size | Part 5 |
| `bench/serve_bench.sh` | Latency percentiles from a real `vllm serve` | Part 7 |
| `bench/report.py` | Turns `results/*.jsonl` into tables and charts | |
| `modal/modal_bench.py` | Runs the scripts on Modal GPUs | |
| `kaggle/vllm_bench_kaggle.ipynb` | Runs the scripts on Kaggle's 2× T4. Generated, don't edit | |
| `kaggle/build_notebook.py` | Regenerates the notebook from `bench/` | |

## How it works

- Every config runs in a **fresh process**. vLLM doesn't reliably free GPU memory, and one
  crash shouldn't end the sweep.
- **Failures are results.** A backend that refuses to start is recorded with vLLM's reason.
- Every run stores the backend vLLM **actually used**, read from its log.
- Speed tests use random tokens, `ignore_eos`, a warm-up and no prefix caching, so every
  config does the same work.
- Every attention run also measures **perplexity on a fixed passage**, so a dtype or kernel
  that changes the model's output shows up as a number.
- Speculative decoding uses real prompts, because random tokens can't be predicted.

## Run it on Kaggle (free, 2× T4)

1. Create → Import notebook → `kaggle/vllm_bench_kaggle.ipynb`.
2. Settings → Accelerator → **GPU T4 x2**, and Settings → Internet → **On**.
3. Run the first cells up to `env_check`. The driver must be 580 or newer.
4. Save Version → **Save & Run All**. It keeps running with the tab closed (12-hour limit).
5. Download `results-kaggle.zip` from the Output panel and merge it:

```bash
unzip results-kaggle.zip -d kaggle_out
mkdir -p results
for f in attn kv spec; do cat kaggle_out/results/$f.jsonl >> results/$f.jsonl; done
```

After changing anything in `bench/`, run `python kaggle/build_notebook.py`.

## Run it on Modal ($30 of free credit a month)

```bash
pip install modal && modal setup

# First: which driver, CUDA and vLLM do we get?
modal run modal/modal_bench.py::env --gpu T4

# dtype × backend × FlashAttention version, one container per GPU
modal run modal/modal_bench.py::matrix --gpus T4,L4,A100-40GB,H100
modal run modal/modal_bench.py::matrix --gpus B200    # optional and pricey

# KV cache
modal run modal/modal_bench.py::main --gpu L4 --suite kv --extra "--dtype bfloat16"

# Speculative decoding
modal run modal/modal_bench.py::main --gpu A100-40GB --suite spec --model Qwen/Qwen3-8B \
    --extra "--methods baseline,ngram,eagle3 --eagle3-model RedHatAI/Qwen3-8B-speculator.eagle3"

# Qwen3-8B on one GPU, to compare with two T4s
modal run modal/modal_bench.py::main --gpu L4 --suite attn --model Qwen/Qwen3-8B --tag modal-l4-8b \
    --extra "--dtypes bfloat16 --backends auto --max-model-len 4096 --prefill-in 3500"
modal run modal/modal_bench.py::main --gpu A100-40GB --suite attn --model Qwen/Qwen3-8B --tag modal-a100-8b \
    --extra "--dtypes bfloat16 --backends auto --max-model-len 4096 --prefill-in 3500"
```

Results are appended to `results/` on your machine. Full logs stay in the Modal Volume
`vllm-trenches-results`.

Rough budget. The prices are Modal's (December 2026); **the run times are my guesses** until
the runs are done:

| Run | GPU | Price | Time (guess) | Cost |
|---|---|---:|---:|---:|
| matrix | T4 | $0.54/h | 45 min | $0.41 |
| matrix | L4 | $0.74/h | 50 min | $0.62 |
| matrix | A100-40GB | $2.19/h | 40 min | $1.46 |
| matrix | H100 | $4.29/h | 45 min | $3.22 |
| kv | L4 | $0.74/h | 30 min | $0.37 |
| spec, 8B | A100-40GB | $2.19/h | 30 min | $1.10 |
| 8B on one GPU | L4 and A100-40GB | | 10 min each | $0.49 |
| **Total** | | | | **about $8** |
| optional matrix | B200 | $7.49/h | 25 min | $3.12 |

## Run it on your own NVIDIA GPU

```bash
uv venv && source .venv/bin/activate
uv pip install "vllm==0.35.0" matplotlib --torch-backend=auto
vllm download-kernels    # optional: skips FlashInfer compiling its kernels on first use

python bench/env_check.py
python bench/attn_bench.py --tag my-gpu
python bench/kv_bench.py --tag my-gpu
python bench/spec_bench.py --tag my-gpu
bench/serve_bench.sh Qwen/Qwen3-1.7B auto '' my-gpu
```

On a Turing card (T4, RTX 20xx) add `--dtype half` to the three Python benchmarks, and
`SERVE_ARGS="--dtype half"` in front of `serve_bench.sh`.

vLLM 0.33 and newer need NVIDIA driver 580+ (CUDA 13). On an older driver, 0.32.0 is the
last version with a CUDA 12.9 build. It has to come from vLLM's own index, because the
wheel on PyPI is CUDA 13 as well:

```bash
uv pip install "vllm==0.32.0" --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129
```

On 0.32.0 the `suffix` methods also need `uv pip install arctic-inference`.

## Make the tables and charts

```bash
pip install matplotlib
python bench/report.py    # writes results/report.md and results/charts/
```
