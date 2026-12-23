# vLLM in the trenches

What does vLLM actually do differently on a free Kaggle T4, an L4, an A100 and an H100?
These are the benchmark scripts behind my blog post on [piyuple.dev](https://piyuple.dev),
covering precision, attention backends, the KV cache and speculative decoding.

## Files

| File | What it does | Post |
|---|---|---|
| `bench/common.py` | Shared helpers. Not run directly | |
| `bench/env_check.py` | Will vLLM start on this GPU, and which backends can it use? | Part 1 |
| `modal/modal_bench.py` | Runs the scripts on Modal GPUs | |

## Run it on Modal ($30 of free credit a month)

```bash
pip install modal && modal setup

# First: which driver, CUDA and vLLM do we get?
modal run modal/modal_bench.py::env --gpu T4
```
