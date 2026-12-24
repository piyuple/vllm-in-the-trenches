#!/usr/bin/env python3
"""Compare vLLM attention setups on whatever GPU you are sitting on.

Sweep dimensions (every combination runs in a fresh process):

  --backends        auto, FLASH_ATTN, FLASH_ATTN:2, FLASH_ATTN:3, FLASH_ATTN:4,
                    FLASHINFER, TRITON_ATTN, FLEX_ATTENTION
                    ("FLASH_ATTN:3" forces FlashAttention version 3, etc.)
  --dtypes          half, bfloat16, float32, auto
  --eager           false,true   (CUDA graphs + torch.compile vs plain eager)
  --kv-cache-dtypes auto, fp8, ...
  --block-sizes     auto, 16, 32, 128  (PagedAttention block size, in tokens)

Workloads per combination:

  decode   1 request, 512 in / 256 out   -> TTFT and inter-token latency (ITL)
  batch    64 requests, 512 in / 256 out -> output tokens per second
  prefill  2 requests, long prompt, 1 out -> prefill tokens per second
  quality  perplexity of a fixed English+code passage (prompt logprobs)
           -> catches fp16 overflow and numerically sloppy kernels
  sanity   one short greedy answer, stored verbatim

Every speed workload runs at least --repeats times, and longer if it is over quickly.
The median is reported, with the lowest and highest sample stored next to it.

Random token ids + ignore_eos=True for the speed workloads, prefix caching OFF.
Configs that refuse to start are recorded with vLLM's reason.

Examples
--------
  # Kaggle T4: try everything, keep the failures
  python bench/attn_bench.py --dtypes half,bfloat16,float32 \
      --backends auto,FLASH_ATTN,FLASHINFER,TRITON_ATTN,FLEX_ATTENTION --tag kaggle-t4

  # Hopper (H100/H200) is the only generation where FA2, FA3 and FA4 can all run
  python bench/attn_bench.py --dtypes bfloat16 \
      --backends FLASH_ATTN:2,FLASH_ATTN:3,FLASH_ATTN:4,FLASHINFER,TRITON_ATTN --tag modal-h100
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    append_jsonl,
    emit_result,
    gpu_info,
    gpu_label,
    median,
    now_iso,
    rate_stats,
    repeat_timed,
    run_isolated,
    summarize_line,
)

SANITY_PROMPT = "The three primary colors of light are"

# Fixed text for the perplexity check: some prose, some code, some numbers.
QUALITY_TEXT = (
    "The harbour authority published its quarterly report on Monday. Container traffic rose to "
    "412,000 TEU, up 6.3 percent from the same quarter last year, while bulk cargo fell 2.1 percent "
    "to 3.8 million tonnes. The new eastern berth opened in March after a fourteen-month delay.\n\n"
    "def merge_intervals(intervals):\n"
    "    intervals.sort(key=lambda x: x[0])\n"
    "    merged = [intervals[0]]\n"
    "    for start, end in intervals[1:]:\n"
    "        if start <= merged[-1][1]:\n"
    "            merged[-1][1] = max(merged[-1][1], end)\n"
    "        else:\n"
    "            merged.append([start, end])\n"
    "    return merged\n\n"
    "Photosynthesis converts light energy into chemical energy. In the light-dependent reactions, "
    "water is split and oxygen is released; the Calvin cycle then fixes carbon dioxide into sugars."
)


# --------------------------------------------------------------------------- #
# Worker: runs inside the fresh process
# --------------------------------------------------------------------------- #
def _random_prompts(n: int, length: int, vocab: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    hi = max(2000, min(vocab - 1, 30000))  # stay clear of special tokens
    return [{"prompt_token_ids": [rng.randint(1000, hi) for _ in range(length)]} for _ in range(n)]


def _timed_generate(llm, prompts, params) -> tuple[float, list]:
    t0 = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=False)
    return time.perf_counter() - t0, outs


def _perplexity(llm, SamplingParams) -> float | None:
    """exp(mean negative log-likelihood) of QUALITY_TEXT under the model."""
    out = llm.generate([QUALITY_TEXT], SamplingParams(max_tokens=1, prompt_logprobs=1), use_tqdm=False)[0]
    ids, plps = out.prompt_token_ids, out.prompt_logprobs
    nll, n = 0.0, 0
    for tok, lp in zip(ids[1:], plps[1:]):
        if lp and tok in lp:
            v = lp[tok].logprob
            if v is None or math.isnan(v) or math.isinf(v):
                return float("nan")
            nll -= v
            n += 1
    return round(math.exp(nll / n), 4) if n else None


def _parse_backend(spec: str) -> tuple[str, int | None]:
    if ":" in spec:
        name, ver = spec.split(":", 1)
        return name, int(ver)
    return spec, None


def worker(cfg: dict) -> None:
    rec: dict = {"status": "ok", "started": now_iso()}
    t0 = time.perf_counter()
    try:
        from vllm import LLM, SamplingParams  # noqa: PLC0415

        kwargs = dict(
            model=cfg["model"],
            dtype=cfg["dtype"],
            max_model_len=cfg["max_model_len"],
            gpu_memory_utilization=cfg["gpu_mem"],
            tensor_parallel_size=cfg["tp"],
            enforce_eager=cfg["enforce_eager"],
            enable_prefix_caching=False,
            kv_cache_dtype=cfg["kv_cache_dtype"],
            max_num_seqs=max(64, cfg["batch_n"]),
            seed=0,
        )
        if cfg["block_size"] != "auto":
            kwargs["block_size"] = int(cfg["block_size"])
        backend, fa_version = _parse_backend(cfg["backend"])
        if fa_version is not None:
            kwargs["attention_config"] = {"backend": backend, "flash_attn_version": fa_version}
        elif backend != "auto":
            kwargs["attention_backend"] = backend
        llm = LLM(**kwargs)
        rec["init_s"] = round(time.perf_counter() - t0, 1)

        vocab = len(llm.get_tokenizer())
        greedy = dict(temperature=0.0, ignore_eos=True)

        # Warm-up so the first measured call doesn't pay for lazy init / JIT. Triton compiles
        # kernels on first use, so touch every prompt length that is measured below.
        prefill_len = min(cfg["prefill_in"], cfg["max_model_len"] - 8)
        for n, length in ((2, 64), (1, cfg["decode_in"]), (1, prefill_len)):
            _timed_generate(llm, _random_prompts(n, length, vocab, 99), SamplingParams(max_tokens=8, **greedy))

        # 1) single-request decode latency
        p = _random_prompts(1, cfg["decode_in"], vocab, 1)
        ttfts, fulls = [], []
        for _ in range(cfg["repeats"]):
            t, _ = _timed_generate(llm, p, SamplingParams(max_tokens=1, **greedy))
            ttfts.append(t)
            t, _ = _timed_generate(llm, p, SamplingParams(max_tokens=cfg["decode_out"], **greedy))
            fulls.append(t)
        itls = [(f - t) / (cfg["decode_out"] - 1) * 1000 for t, f in zip(ttfts, fulls)]
        rec["decode_ttft_ms"] = round(median(ttfts) * 1000, 1)
        rec["decode_itl_ms"] = round(median(itls), 2)
        rec["decode_itl_ms_range"] = [round(min(itls), 2), round(max(itls), 2)]
        rec["decode_tok_s"] = round(cfg["decode_out"] / median(fulls), 1)

        # 2) batched throughput
        p = _random_prompts(cfg["batch_n"], cfg["batch_in"], vocab, 2)
        sp = SamplingParams(max_tokens=cfg["batch_out"], **greedy)
        walls = repeat_timed(lambda: _timed_generate(llm, p, sp)[0], cfg["repeats"])
        rec["batch_wall_s"] = round(median(walls), 2)
        # ignore_eos: every request produces exactly batch_out tokens
        rec.update(rate_stats("batch_out_tok_s", cfg["batch_n"] * cfg["batch_out"], walls))

        # 3) long-prompt prefill
        p_long = _random_prompts(cfg["prefill_n"], prefill_len, vocab, 3)
        sp1 = SamplingParams(max_tokens=1, **greedy)
        walls = repeat_timed(lambda: _timed_generate(llm, p_long, sp1)[0], cfg["repeats"])
        rec["prefill_len"] = prefill_len
        rec.update(rate_stats("prefill_tok_s", cfg["prefill_n"] * prefill_len, walls))

        # 4) numerical quality: perplexity of a fixed passage
        try:
            rec["ppl"] = _perplexity(llm, SamplingParams)
        except Exception as e:  # noqa: BLE001
            rec["ppl_error"] = f"{type(e).__name__}: {e}"[:300]

        # 5) does it still produce sane text?
        out = llm.generate([SANITY_PROMPT], SamplingParams(temperature=0.0, max_tokens=24), use_tqdm=False)
        rec["sanity_text"] = out[0].outputs[0].text
    except Exception as e:  # noqa: BLE001 - failures are data here
        import traceback  # noqa: PLC0415

        rec["status"] = "error"
        rec["error_type"] = type(e).__name__
        rec["error_tail"] = traceback.format_exc().strip().splitlines()[-12:]
    rec["worker_wall_s"] = round(time.perf_counter() - t0, 1)
    emit_result(rec)


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument(
        "--backends",
        default="auto,FLASH_ATTN,FLASHINFER,TRITON_ATTN,FLEX_ATTENTION",
        help="comma list; 'auto' lets vLLM pick; FLASH_ATTN:3 forces FA3",
    )
    ap.add_argument("--dtypes", "--dtype", dest="dtypes", default="auto", help="e.g. half,bfloat16,float32")
    ap.add_argument("--eager", default="false", help="comma list of true/false for enforce_eager")
    ap.add_argument("--kv-cache-dtypes", default="auto")
    ap.add_argument("--block-sizes", default="auto", help="PagedAttention block size(s), e.g. auto,16,32,128")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size (number of GPUs)")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--repeats", type=int, default=3, help="minimum samples per speed workload")
    ap.add_argument("--batch-n", type=int, default=64)
    ap.add_argument("--prefill-in", type=int, default=8000)
    ap.add_argument("--prefill-n", type=int, default=2, help="requests per sample; fast GPUs just take more samples")
    ap.add_argument("--tag", default="", help="free-form label, e.g. kaggle-t4, modal-l4, local-3090")
    ap.add_argument("--out", default="results/attn.jsonl")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per config")
    args = ap.parse_args()

    if args.worker:
        worker(json.loads(args.worker))
        return

    info = gpu_info()
    tag = args.tag or gpu_label(info)
    print(f"GPU: {gpu_label(info)} | vLLM {info.get('vllm')} | torch {info.get('torch')} | tag={tag}")

    combos = list(
        itertools.product(
            _csv(args.backends),
            _csv(args.dtypes),
            [x.lower() == "true" for x in _csv(args.eager)],
            _csv(args.kv_cache_dtypes),
            _csv(args.block_sizes),
        )
    )
    multi_dtype = len(_csv(args.dtypes)) > 1
    script = str(Path(__file__).resolve())
    log_dir = Path(args.out).parent / "logs"
    for backend, dtype, eager, kvd, bs in combos:
        label = backend.replace(":", "-fa")
        label += f"-{dtype}" if multi_dtype or dtype != "auto" else ""
        label += "-eager" if eager else ""
        label += "" if kvd == "auto" else f"-kv{kvd}"
        label += "" if bs == "auto" else f"-bs{bs}"
        cfg = dict(
            run_id=f"attn-{tag}-{label}-{int(time.time())}".replace(" ", "_"),
            label=label,
            model=args.model,
            backend=backend,
            dtype=dtype,
            enforce_eager=eager,
            kv_cache_dtype=kvd,
            block_size=bs,
            tp=args.tp,
            max_model_len=args.max_model_len,
            gpu_mem=args.gpu_mem,
            repeats=args.repeats,
            decode_in=512,
            decode_out=256,
            batch_n=args.batch_n,
            batch_in=512,
            batch_out=256,
            prefill_n=args.prefill_n,
            prefill_in=args.prefill_in,
        )
        print(f"\n=== {label} ===", flush=True)
        rec = run_isolated(script, cfg, log_dir, args.timeout)
        rec.update({"bench": "attn", "tag": tag, "env": info, "finished": now_iso()})
        append_jsonl(args.out, rec)
        print(summarize_line(rec), flush=True)
        for line in rec.get("log_highlights", [])[:8]:
            print("   log:", line)
    print(f"\nWrote {len(combos)} records to {args.out}")


if __name__ == "__main__":
    main()
