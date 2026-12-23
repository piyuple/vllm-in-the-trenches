#!/usr/bin/env python3
"""KV cache experiments: why it exists, why vLLM pages it, and what reusing it buys.

vLLM always uses a paged KV cache, and you can't switch either off. So the
"without" sides of these comparisons use Hugging Face transformers on the same
GPU, same model, same dtype. Three parts, each in fresh processes:

  nocache   HF generate() with use_cache=False vs use_cache=True, batch 1,
            for growing output lengths up to 2,048 tokens. Without a cache every
            new token re-runs the model over the whole sequence, so cost per token
            grows with length. On short outputs the gap can be surprisingly small.

  paged     The same 128 requests (256-token prompts, output lengths drawn
            from 16..512) served three ways:
              hf-static-bN  HF batches of N, everyone runs until the longest
                            request in the batch finishes (static batching,
                            contiguous per-sequence cache), N = 8,16,32,64,128
              vllm          vLLM: paged KV cache + continuous batching
            We count only *useful* tokens (each request's target length) and
            record peak memory. HF batch sizes that OOM are recorded too. vLLM is
            timed --repeats times; an HF run takes minutes, so it is timed once.

  prefix    vLLM with enable_prefix_caching on vs off. 64 requests that share
            a 2,048-token prefix (think: a long system prompt or a RAG document)
            plus a short unique suffix. Measures cold vs warm TTFT (median over
            several different prefixes), batch time, and the engine's own
            prefix-cache hit counters for the batch.

Examples
--------
  python bench/kv_bench.py --parts nocache,paged,prefix --dtype half --tag kaggle-t4
  python bench/kv_bench.py --parts paged --dtype bfloat16 --tag modal-l4
"""

from __future__ import annotations

import argparse
import json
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
    run_isolated,
    summarize_line,
)

N_REQUESTS = 128
PROMPT_LEN = 256


def _workload(vocab: int, seed: int = 7) -> tuple[list[list[int]], list[int]]:
    rng = random.Random(seed)
    hi = max(2000, min(vocab - 1, 30000))
    prompts = [[rng.randint(1000, hi) for _ in range(PROMPT_LEN)] for _ in range(N_REQUESTS)]
    trng = random.Random(seed + 1)  # separate stream: same targets for every tokenizer
    targets = [trng.randint(16, 512) for _ in range(N_REQUESTS)]
    return prompts, targets


def _torch_dtype(name: str):
    import torch  # noqa: PLC0415

    return {
        "half": torch.float16,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "auto": "auto",
    }[name]


def _sync(device: str) -> None:
    import torch  # noqa: PLC0415

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _load_hf(model: str, dtype: str, device: str = "cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(model)
    kw = dict(attn_implementation="sdpa")  # no device_map: that would need `accelerate`
    try:
        m = AutoModelForCausalLM.from_pretrained(model, dtype=_torch_dtype(dtype), **kw)
    except TypeError:  # transformers < 4.56 called it torch_dtype
        m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=_torch_dtype(dtype), **kw)
    m.to(device).eval()
    return tok, m


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #
def worker_nocache(cfg: dict, rec: dict) -> None:
    import torch  # noqa: PLC0415

    dev = cfg.get("device", "cuda")
    tok, model = _load_hf(cfg["model"], cfg["dtype"], dev)
    rng = random.Random(1)
    hi = max(2000, min(min(len(tok), model.get_input_embeddings().num_embeddings) - 1, 30000))
    ids = torch.tensor([[rng.randint(1000, hi) for _ in range(128)]], device=dev)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rec["runs"] = []

    def gen(n: int, use_cache: bool) -> float:
        _sync(dev)
        t = time.perf_counter()
        with torch.inference_mode():
            model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=n,
                min_new_tokens=n,
                do_sample=False,
                use_cache=use_cache,
                pad_token_id=pad,
            )
        _sync(dev)
        return time.perf_counter() - t

    gen(8, True)  # warm-up
    for use_cache in (True, False):
        for n in cfg["gen_lens"]:
            times = [gen(n, use_cache)]
            while len(times) < cfg["repeats"] and sum(times) < 30:  # long runs average themselves out
                times.append(gen(n, use_cache))
            t = median(times)
            rec["runs"].append(
                {"use_cache": use_cache, "new_tokens": n, "wall_s": round(t, 3), "ms_per_token": round(t / n * 1000, 2),
                 "samples": len(times)}
            )
            print(f"  use_cache={use_cache} n={n}: {t / n * 1000:.1f} ms/token", flush=True)
            if t > cfg["max_run_s"]:
                print("  (stopping this series: too slow to be worth the quota)", flush=True)
                break


def worker_hf_static(cfg: dict, rec: dict) -> None:
    import torch  # noqa: PLC0415

    dev = cfg.get("device", "cuda")
    tok, model = _load_hf(cfg["model"], cfg["dtype"], dev)
    prompts, targets = _workload(min(len(tok), model.get_input_embeddings().num_embeddings))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    b = cfg["hf_batch"]
    with torch.inference_mode():  # warm-up
        x = torch.tensor(prompts[:2], device=dev)
        model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=4, do_sample=False, pad_token_id=pad)
    _sync(dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    generated = 0
    for i in range(0, N_REQUESTS, b):
        chunk = torch.tensor(prompts[i : i + b], device=dev)
        longest = max(targets[i : i + b])
        with torch.inference_mode():
            model.generate(
                chunk,
                attention_mask=torch.ones_like(chunk),
                max_new_tokens=longest,
                min_new_tokens=longest,
                do_sample=False,
                pad_token_id=pad,
            )
        generated += longest * chunk.shape[0]
    _sync(dev)
    wall = time.perf_counter() - t0
    useful = sum(targets)
    rec.update(
        {
            "wall_s": round(wall, 2),
            "useful_tokens": useful,
            "generated_tokens": generated,
            "wasted_fraction": round(1 - useful / generated, 3),
            "useful_tok_s": round(useful / wall, 1),
            "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None,
            "weights_gib": round(sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30, 2),
        }
    )


def worker_vllm_paged(cfg: dict, rec: dict) -> None:
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    llm = LLM(
        model=cfg["model"],
        dtype=cfg["dtype"],
        max_model_len=2048,
        gpu_memory_utilization=cfg["gpu_mem"],
        enable_prefix_caching=False,
        seed=0,
    )
    prompts, targets = _workload(len(llm.get_tokenizer()))
    llm.generate([{"prompt_token_ids": prompts[0]}], SamplingParams(max_tokens=4), use_tqdm=False)
    params = [SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True) for n in targets]
    walls = []
    for _ in range(cfg["repeats"]):
        t0 = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        walls.append(time.perf_counter() - t0)
    useful = sum(len(o.outputs[0].token_ids) for o in outs)
    rec.update({"wall_s": round(median(walls), 2), "useful_tokens": useful, "generated_tokens": useful,
                "wasted_fraction": 0.0, **rate_stats("useful_tok_s", useful, walls)})


def worker_prefix(cfg: dict, rec: dict) -> None:
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    llm = LLM(
        model=cfg["model"],
        dtype=cfg["dtype"],
        max_model_len=4096,
        gpu_memory_utilization=cfg["gpu_mem"],
        enable_prefix_caching=cfg["prefix_caching"],
        disable_log_stats=False,
        seed=0,
    )
    rng = random.Random(11)
    hi = min(len(llm.get_tokenizer()) - 1, 30000)
    prefixes = [[rng.randint(1000, hi) for _ in range(2048)] for _ in range(max(5, cfg["repeats"]))]

    def req(prefix: list[int], seed: int) -> dict:
        r = random.Random(seed)
        return {"prompt_token_ids": prefix + [r.randint(1000, hi) for _ in range(32)]}

    one = SamplingParams(max_tokens=1, temperature=0.0)
    llm.generate([{"prompt_token_ids": [rng.randint(1000, hi) for _ in range(64)]}], one, use_tqdm=False)  # warm-up

    def timed(reqs: list[dict], params) -> float:
        t = time.perf_counter()
        llm.generate(reqs, params, use_tqdm=False)
        return time.perf_counter() - t

    def counters() -> tuple[float, float]:
        q = h = 0
        try:
            for m in llm.get_metrics():
                if m.name == "vllm:prefix_cache_queries":
                    q += m.value
                elif m.name == "vllm:prefix_cache_hits":
                    h += m.value
        except Exception:  # noqa: BLE001
            pass
        return q, h

    # Every prefix is new the first time (cold) and cached the second time (warm).
    cold, warm = [], []
    for i, prefix in enumerate(prefixes):
        cold.append(timed([req(prefix, 2 * i)], one) * 1000)
        warm.append(timed([req(prefix, 2 * i + 1)], one) * 1000)
    for name, xs in (("ttft_cold_ms", cold), ("ttft_warm_ms", warm)):
        rec[name] = round(median(xs), 1)
        rec[f"{name}_range"] = [round(min(xs), 1), round(max(xs), 1)]

    # The batch shares the first prefix. New suffixes every round, so only the prefix can hit.
    q0, h0 = counters()
    many = SamplingParams(max_tokens=32, temperature=0.0, ignore_eos=True)
    walls = [timed([req(prefixes[0], 1000 * (r + 1) + i) for i in range(64)], many) for r in range(cfg["repeats"])]
    q1, h1 = counters()
    rec["batch64_wall_s"] = round(median(walls), 3)
    rec["batch64_wall_s_range"] = [round(min(walls), 3), round(max(walls), 3)]
    rec["prefix_cache_hit_rate"] = round((h1 - h0) / (q1 - q0), 3) if q1 > q0 else None


WORKERS = {
    "nocache": worker_nocache,
    "hf_static": worker_hf_static,
    "vllm_paged": worker_vllm_paged,
    "prefix": worker_prefix,
}


def worker(cfg: dict) -> None:
    rec: dict = {"status": "ok", "started": now_iso()}
    t0 = time.perf_counter()
    try:
        WORKERS[cfg["kind"]](cfg, rec)
    except Exception as e:  # noqa: BLE001
        import traceback  # noqa: PLC0415

        msg = f"{type(e).__name__}: {e}"
        rec["status"] = "oom" if "out of memory" in msg.lower() else "error"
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
    ap.add_argument("--parts", default="nocache,paged,prefix")
    ap.add_argument("--dtype", default="auto", help="half on T4")
    ap.add_argument("--gen-lens", default="32,128,512,1024,2048")
    ap.add_argument("--hf-batches", default="8,16,32,64,128")
    ap.add_argument("--max-run-s", type=float, default=300, help="stop a no-cache series once a run takes this long")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="cuda", help="HF parts only: cuda, cpu or mps (vLLM parts need CUDA)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/kv.jsonl")
    ap.add_argument("--timeout", type=int, default=2400)
    args = ap.parse_args()

    if args.worker:
        worker(json.loads(args.worker))
        return

    info = gpu_info()
    tag = args.tag or gpu_label(info)
    print(f"GPU: {gpu_label(info)} | vLLM {info.get('vllm')} | tag={tag}")
    base = dict(model=args.model, dtype=args.dtype, gpu_mem=args.gpu_mem, device=args.device, repeats=args.repeats)
    jobs: list[dict] = []
    parts = _csv(args.parts)
    if "nocache" in parts:
        jobs.append(dict(base, kind="nocache", label="hf-nocache-vs-cache",
                         gen_lens=[int(x) for x in _csv(args.gen_lens)], max_run_s=args.max_run_s))
    if "paged" in parts:
        jobs.append(dict(base, kind="vllm_paged", label="vllm-paged"))
        jobs += [dict(base, kind="hf_static", label=f"hf-static-b{b}", hf_batch=int(b)) for b in _csv(args.hf_batches)]
    if "prefix" in parts:
        jobs += [dict(base, kind="prefix", label=f"prefix-cache-{'on' if on else 'off'}", prefix_caching=on)
                 for on in (False, True)]

    script = str(Path(__file__).resolve())
    log_dir = Path(args.out).parent / "logs"
    hf_oomed = False
    for cfg in jobs:
        if cfg["kind"] == "hf_static" and hf_oomed:
            rec = {"status": "skipped", "config": cfg, "note": "smaller batch already ran out of memory"}
        else:
            cfg["run_id"] = f"kv-{tag}-{cfg['label']}-{int(time.time())}".replace(" ", "_")
            print(f"\n=== {cfg['label']} ===", flush=True)
            rec = run_isolated(script, cfg, log_dir, args.timeout)
            if cfg["kind"] == "hf_static" and rec.get("status") == "oom":
                hf_oomed = True
        rec.update({"bench": "kv", "tag": tag, "env": info, "finished": now_iso()})
        append_jsonl(args.out, rec)
        print(summarize_line(rec), flush=True)
    print(f"\nWrote {len(jobs)} records to {args.out}")


if __name__ == "__main__":
    main()
