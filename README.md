# vLLM in the trenches

What does vLLM actually do differently on a free Kaggle T4, an L4, an A100, an H100 and a B200?
These are the benchmark scripts behind my blog post on [piyuple.dev](https://piyuple.dev),
covering precision, attention backends, the KV cache and speculative decoding.

## Files

| File | What it does | Post in the series |
|---|---|---|
| `bench/common.py` | Shared helpers. Not run directly | |
| `bench/env_check.py` | Will vLLM start on this GPU, and which backends can it use? | 1 |
| `bench/tensor_cores.py` | Do fp16 matrix multiplies use the tensor cores? The Triton half needs no GPU | 1 |
| `bench/vllm_kernel.py` | The same question for the attention kernel vLLM really runs. Needs no GPU | 1 |
| `bench/attn_bench.py` | dtypes × attention backends × FlashAttention versions, with a perplexity check | 1 (and 3, for two T4s) |
| `bench/length_bench.py` | How fast prompts of different lengths are read | 1 |
| `bench/kv_bench.py` | No KV cache vs cache, static batching vs vLLM, prefix caching | 2 |
| `bench/spec_bench.py` | Speculative decoding methods × prompt type × batch size | 3 |
| `bench/single_stream.py` | Why one request alone was slower per step than four together | 3 |
| `bench/serve_bench.sh` | Latency percentiles from a real `vllm serve` | not used, optional |
| `bench/post_charts.py` | Draws the charts used in the posts | |
| `bench/report.py` | Turns `results/*.jsonl` into tables and charts | |
| `modal/modal_bench.py` | Runs the scripts on Modal GPUs | |
| `kaggle/vllm_bench_kaggle.ipynb` | Runs the scripts on Kaggle's 2× T4. Generated, don't edit | |
| `kaggle/vllm_followup_kaggle.ipynb` | Short extra checks on the T4, about 25 minutes. Generated too | |
| `kaggle/build_notebook.py` | Regenerates both notebooks from `bench/` | |

## How it works

- Every config runs in a **fresh process**. vLLM doesn't reliably free GPU memory, and one
  crash shouldn't end the sweep.
- **Failures are results.** A backend that refuses to start is recorded with vLLM's reason.
- Every run stores the backend vLLM **actually used**, read from its log.
- Speed tests use random tokens, `ignore_eos`, a warm-up and no prefix caching, so every
  config does the same work.
- Speed is the **median of at least 3 samples**, with the lowest and highest next to it. The
  report also compares two runs of the same kernel, to show how big the noise is.
- Every attention run also measures **perplexity on a fixed passage**, so a dtype or kernel
  that changes the model's output shows up as a number.
- Speculative decoding uses real prompts, because random tokens can't be predicted.

## Run it on Kaggle (free, 2× T4)

1. Create → Import notebook → `kaggle/vllm_bench_kaggle.ipynb`.
2. Settings → Accelerator → **GPU T4 x2**, and Settings → Internet → **On**.
3. Run the first cells up to `env_check` and the smoke test. The driver must be 580 or newer.
4. Save Version → **Save & Run All**. It keeps running with the tab closed (12-hour limit).
5. Download `results-kaggle.zip` from the Output panel and merge it:

```bash
unzip results-kaggle.zip -d kaggle_out
mkdir -p results
for f in tensor_cores attn kv spec; do cat kaggle_out/results/$f.jsonl >> results/$f.jsonl; done
```

After changing anything in `bench/`, run `uv run python kaggle/build_notebook.py`.

## Run it on Modal ($30 of free credit a month)

```bash
uv sync
uv run modal setup

# First: which driver, CUDA and vLLM do we get?
uv run modal run modal/modal_bench.py::env --gpu T4

# Smoke test: one config, so a broken setup costs cents
uv run modal run modal/modal_bench.py::main --gpu T4 --suite attn --tag smoke \
    --extra "--dtypes half --backends auto --repeats 1"

# dtype × backend × FlashAttention version, one GPU at a time
uv run modal run --detach modal/modal_bench.py::main --gpu L4 --suite attn
uv run modal run --detach modal/modal_bench.py::main --gpu A100-40GB --suite attn
uv run modal run --detach modal/modal_bench.py::main --gpu H100 --suite attn
uv run modal run --detach modal/modal_bench.py::main --gpu B200 --suite attn
uv run modal run --detach modal/modal_bench.py::main --gpu T4 --suite attn      # optional, cross-checks Kaggle

# Prompt speed by prompt length
uv run modal run --detach modal/modal_bench.py::main --gpu L4 --suite length --extra "--backends auto,TRITON_ATTN"
uv run modal run --detach modal/modal_bench.py::main --gpu H100 --suite length --extra "--backends FLASH_ATTN:2,FLASH_ATTN:3,FLASH_ATTN:4"
uv run modal run --detach modal/modal_bench.py::main --gpu B200 --suite length --extra "--backends FLASH_ATTN:2,FLASH_ATTN:4,FLASHINFER"

# KV cache
uv run modal run --detach modal/modal_bench.py::main --gpu L4 --suite kv --extra "--dtype bfloat16"

# Speculative decoding
uv run modal run --detach modal/modal_bench.py::main --gpu A100-40GB --suite spec --model Qwen/Qwen3-8B \
    --extra "--methods baseline,ngram,eagle3 --eagle3-model RedHatAI/Qwen3-8B-speculator.eagle3"

# Qwen3-8B on one GPU, to compare with two T4s
uv run modal run --detach modal/modal_bench.py::main --gpu L4 --suite attn --model Qwen/Qwen3-8B --tag modal-l4-8b \
    --extra "--dtypes bfloat16 --backends auto --max-model-len 4096 --prefill-in 3500"
uv run modal run --detach modal/modal_bench.py::main --gpu A100-40GB --suite attn --model Qwen/Qwen3-8B --tag modal-a100-8b \
    --extra "--dtypes bfloat16 --backends auto --max-model-len 4096 --prefill-in 3500"
```

`--detach` keeps a run going if your laptop sleeps or drops off the network. There is also
`matrix`, which sweeps several GPUs in parallel, but use it only with a laptop that stays
online: Modal stops the app when it disconnects, and in detached mode only the last GPU's
run would survive.

Results are appended to `results/` on your machine when a run ends. If the connection was
lost, wait for the app to stop and fetch them from the Volume, which also has the full logs:

```bash
uv run modal volume get vllm-trenches-results / modal_out
mkdir -p results
for f in attn length kv spec; do cat modal_out/*/$f.jsonl >> results/$f.jsonl 2>/dev/null; done
```

What it cost me, from Modal's dashboard in December 2026. The price per hour is for the GPU
alone, CPU and memory come on top:

| Run | GPU | Price | Time | Cost |
|---|---|---:|---:|---:|
| env and smoke test | T4 | $0.54/h | | $0.07 |
| attn | L4 | $0.74/h | 33 min, in two runs | $0.51 |
| attn | A100-40GB | $2.19/h | 17 min | $0.63 |
| attn | H100 | $4.29/h | 16 min | $1.13 |
| attn | B200 | $7.49/h | 11 min | $1.32 |
| length | L4 | $0.74/h | 5 min | $0.06 |
| length | H100 | $4.29/h | 5 min | $0.35 |
| length | B200 | $7.49/h | 6 min | $0.74 |
| **Total for the first post** | | | | **$4.81** |

Still to run for the next two posts. These are estimates:

| Run | GPU | Time | Cost |
|---|---|---:|---:|
| kv | L4 | 30 min | $0.37 |
| spec, 8B | A100-40GB | 40 min | $1.46 |
| 8B on one GPU | L4 and A100-40GB | 10 min each | $0.49 |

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
uv run python bench/report.py    # writes results/report.md and results/charts/
```

## Licence

MIT, see [LICENSE](LICENSE).
