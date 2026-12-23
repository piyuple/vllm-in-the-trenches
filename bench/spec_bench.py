#!/usr/bin/env python3
"""Speculative decoding: does it actually help on *this* GPU and *this* traffic?

For each method (baseline, ngram, suffix, draft model, EAGLE-3, ...) we start a
fresh vLLM engine and run four kinds of prompts at a few batch sizes:

  edit       rewrite code you were given      (output copies the prompt a lot)
  extract    pull facts out of a passage      (some copying)
  chat       open-ended explanation           (little copying)
  math       step-by-step arithmetic          (structured, little copying)

We record output tokens/s and, from vLLM's own counters, the mean acceptance
length (1 + accepted draft tokens per drafting step). Every combination runs
--repeats times and the median speed is reported. Greedy outputs at batch size 1
are stored in full, so the report can check whether speculation changed the text.

n-gram and suffix decoding both guess 4 tokens per step, so they are compared like
for like. vLLM's own default for suffix is 8: use --spec-k 8 to try that.

Examples
--------
  # Cheap methods only, small model (fits a single T4)
  python bench/spec_bench.py --model Qwen/Qwen3-1.7B --methods baseline,ngram,ngram_gpu,suffix

  # Draft model: 4B target, 0.6B drafter (same tokenizer)
  python bench/spec_bench.py --model Qwen/Qwen3-4B --methods baseline,draft \
      --draft-model Qwen/Qwen3-0.6B

  # EAGLE-3 (needs a head trained for the exact target model)
  python bench/spec_bench.py --model Qwen/Qwen3-8B --methods baseline,eagle3 \
      --eagle3-model RedHatAI/Qwen3-8B-speculator.eagle3
"""

from __future__ import annotations

import argparse
import json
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
    run_isolated,
    summarize_line,
)

_CODE = '''def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last = merged[-1]
        if start <= last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return merged


def parse_duration(text):
    units = {"h": 3600, "m": 60, "s": 1}
    total = 0
    number = ""
    for ch in text.strip():
        if ch.isdigit():
            number += ch
        elif ch in units and number:
            total += int(number) * units[ch]
            number = ""
        else:
            raise ValueError(f"bad duration: {text!r}")
    return total
'''

_PASSAGE = (
    "The harbour authority published its quarterly report on Monday. Container traffic rose to "
    "412,000 TEU, up 6.3 percent from the same quarter last year, while bulk cargo fell 2.1 percent "
    "to 3.8 million tonnes. The new eastern berth, which opened in March after a fourteen-month "
    "delay, handled 61 vessel calls. Average crane productivity was 27.4 moves per hour, below the "
    "target of 30. The authority blamed a shortage of trained operators and said a second training "
    "intake of 45 people would start in September. Dredging of the approach channel to 16.5 metres "
    "is scheduled to finish by the end of next year at a cost of 118 million."
)

PROMPTS: dict[str, list[str]] = {
    "edit": [
        f"Add type hints and a one-line docstring to every function below. Return the full code and nothing else.\n\n{_CODE}",
        f"Rename `intervals` to `ranges` everywhere in this code and return the whole file unchanged otherwise.\n\n{_CODE}",
        f"Convert both functions below to use early returns where possible. Return the complete code only.\n\n{_CODE}",
        f"Add input validation that raises TypeError for non-list input to merge_intervals. Return all the code.\n\n{_CODE}",
    ],
    "extract": [
        f"List every number in this passage with what it measures, one per line.\n\n{_PASSAGE}",
        f"Quote the sentences that mention a delay or a shortfall, verbatim.\n\n{_PASSAGE}",
        f"Turn this passage into a JSON object with keys for each metric mentioned.\n\n{_PASSAGE}",
        f"Rewrite this passage as five bullet points, keeping the original wording where you can.\n\n{_PASSAGE}",
    ],
    "chat": [
        "Why does a bicycle stay upright when it is moving but fall over when it is stopped?",
        "Explain to a new engineer what a write-ahead log is and why databases use one.",
        "What are the trade-offs between living in a big city and a small town in your twenties?",
        "Describe how a sourdough starter works, and what can go wrong with it.",
    ],
    "math": [
        "A train leaves at 09:40 and travels 312 km at an average of 78 km/h. It then waits 25 minutes and travels 140 km at 70 km/h. When does it arrive? Show your steps.",
        "A shop discounts a jacket by 20 percent, then by another 15 percent off the new price. What is the total discount as a single percentage? Show the working.",
        "If 7 workers build a wall in 12 days, how long do 4 workers take, assuming the same rate? Then how many workers finish it in 3 days? Explain each step.",
        "Compute the sum of all multiples of 3 or 5 below 200. Show the inclusion-exclusion steps.",
    ],
}


def method_config(name: str, args) -> dict | None:
    k = args.spec_k
    if name == "baseline":
        return None
    if name == "ngram":
        return {"method": "ngram", "num_speculative_tokens": k or 4, "prompt_lookup_min": 2, "prompt_lookup_max": 5}
    if name == "ngram_gpu":
        return {"method": "ngram_gpu", "num_speculative_tokens": k or 4, "prompt_lookup_min": 2, "prompt_lookup_max": 5}
    if name == "suffix":
        # By default suffix decoding also drafts from the answers of *earlier requests*.
        # This benchmark repeats its prompts at every batch size, so that would let it
        # copy its own previous answers and look far better than it is. Switched off here.
        return {"method": "suffix", "num_speculative_tokens": k or 4, "suffix_decoding_max_cached_requests": 0}
    if name == "suffix_corpus":  # the vLLM default, useful to show how big that effect is
        return {"method": "suffix", "num_speculative_tokens": k or 4}
    if name == "draft":
        if not args.draft_model:
            raise SystemExit("--draft-model is required for method 'draft'")
        return {"method": "draft_model", "model": args.draft_model, "num_speculative_tokens": k or 4}
    if name == "eagle3":
        if not args.eagle3_model:
            raise SystemExit("--eagle3-model is required for method 'eagle3'")
        return {"method": "eagle3", "model": args.eagle3_model, "num_speculative_tokens": k or 3}
    if name == "mtp":
        return {"method": "mtp", "num_speculative_tokens": k or 1}
    raise SystemExit(f"unknown method {name}")


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
def _spec_counters(llm) -> dict:
    tot = {"drafts": 0, "draft_tokens": 0, "accepted": 0, "per_pos": []}
    try:
        for m in llm.get_metrics():
            if m.name == "vllm:spec_decode_num_drafts":
                tot["drafts"] += m.value
            elif m.name == "vllm:spec_decode_num_draft_tokens":
                tot["draft_tokens"] += m.value
            elif m.name == "vllm:spec_decode_num_accepted_tokens":
                tot["accepted"] += m.value
            elif m.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
                vals = list(m.values)
                if len(tot["per_pos"]) < len(vals):
                    tot["per_pos"] += [0] * (len(vals) - len(tot["per_pos"]))
                for i, v in enumerate(vals):
                    tot["per_pos"][i] += v
    except Exception:  # noqa: BLE001 - metrics API moved around between versions
        pass
    return tot


def _delta(a: dict, b: dict) -> dict:
    d = {k: b[k] - a[k] for k in ("drafts", "draft_tokens", "accepted")}
    pa = a["per_pos"] + [0] * (len(b["per_pos"]) - len(a["per_pos"]))
    d["per_pos"] = [y - x for x, y in zip(pa, b["per_pos"])]
    return d


def worker(cfg: dict) -> None:
    rec: dict = {"status": "ok", "started": now_iso(), "runs": []}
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
            max_num_seqs=max(cfg["levels"]),
            disable_log_stats=False,  # required, or get_metrics() has no spec counters
            seed=0,
        )
        if cfg["spec"] is not None:
            kwargs["speculative_config"] = cfg["spec"]
        if cfg.get("attention_backend"):
            kwargs["attention_backend"] = cfg["attention_backend"]
        llm = LLM(**kwargs)
        rec["init_s"] = round(time.perf_counter() - t0, 1)
        ctk = {"enable_thinking": False} if cfg["no_thinking"] else None

        def chat(msgs, params):
            return llm.chat(msgs, params, use_tqdm=False, chat_template_kwargs=ctk)

        chat([[{"role": "user", "content": "Say hi."}]], SamplingParams(max_tokens=8))  # warm-up

        for temp in cfg["temperatures"]:
            params = SamplingParams(temperature=temp, max_tokens=cfg["max_tokens"], seed=0)
            for cat, prompts in PROMPTS.items():
                convs = [[{"role": "user", "content": p}] for p in prompts]
                for c in cfg["levels"]:
                    rounds = max(1, len(convs) // c)
                    before = _spec_counters(llm)
                    n_out, wall, texts, speeds = 0, 0.0, [], []
                    for rep in range(cfg["repeats"]):  # one repeat = all prompts of this category
                        rep_out, rep_wall = 0, 0.0
                        for r in range(rounds):
                            batch = [convs[(r * c + i) % len(convs)] for i in range(c)]
                            t = time.perf_counter()
                            outs = chat(batch, params)
                            rep_wall += time.perf_counter() - t
                            rep_out += sum(len(o.outputs[0].token_ids) for o in outs)
                            if c == 1 and rep == 0:
                                texts.append(outs[0].outputs[0].text)
                        speeds.append(rep_out / rep_wall)
                        n_out, wall = n_out + rep_out, wall + rep_wall
                    d = _delta(before, _spec_counters(llm))
                    run = {
                        "temperature": temp,
                        "category": cat,
                        "concurrency": c,
                        "out_tokens": n_out,
                        "wall_s": round(wall, 3),
                        "out_tok_s": round(median(speeds), 1),
                        "out_tok_s_range": [round(min(speeds), 1), round(max(speeds), 1)],
                        "acceptance_len": round(1 + d["accepted"] / d["drafts"], 3) if d["drafts"] else None,
                        "draft_acceptance_rate": round(d["accepted"] / d["draft_tokens"], 3)
                        if d["draft_tokens"]
                        else None,
                        "per_pos_acceptance": [round(x / d["drafts"], 3) for x in d["per_pos"]]
                        if d["drafts"]
                        else None,
                    }
                    if texts and temp == 0.0:
                        run["texts"] = texts
                    rec["runs"].append(run)
                    print(f"  t={temp} {cat:8s} c={c:<3d} {run['out_tok_s']:>8} tok/s  AL={run['acceptance_len']}", flush=True)
    except Exception as e:  # noqa: BLE001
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
    ap.add_argument("--methods", default="baseline,ngram,suffix", help="baseline,ngram,ngram_gpu,suffix,suffix_corpus,draft,eagle3,mtp")
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--eagle3-model", default=None)
    ap.add_argument("--spec-k", type=int, default=None, help="override num_speculative_tokens")
    ap.add_argument("--levels", default="1,4,16", help="batch sizes to test")
    ap.add_argument("--temperatures", default="0.0", help="e.g. 0.0,0.8")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--attention-backend", default=None)
    ap.add_argument("--thinking", action="store_true", help="leave Qwen3-style thinking on")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/spec.jsonl")
    ap.add_argument("--timeout", type=int, default=5400, help="seconds per method")
    args = ap.parse_args()

    if args.worker:
        worker(json.loads(args.worker))
        return

    info = gpu_info()
    tag = args.tag or gpu_label(info)
    print(f"GPU: {gpu_label(info)} | vLLM {info.get('vllm')} | tag={tag}")
    script = str(Path(__file__).resolve())
    log_dir = Path(args.out).parent / "logs"
    methods = _csv(args.methods)
    for name in methods:
        cfg = dict(
            run_id=f"spec-{tag}-{name}-{int(time.time())}".replace(" ", "_"),
            label=name,
            model=args.model,
            spec=method_config(name, args),
            levels=[int(x) for x in _csv(args.levels)],
            temperatures=[float(x) for x in _csv(args.temperatures)],
            max_tokens=args.max_tokens,
            repeats=args.repeats,
            dtype=args.dtype,
            tp=args.tp,
            max_model_len=args.max_model_len,
            gpu_mem=args.gpu_mem,
            enforce_eager=args.enforce_eager,
            attention_backend=args.attention_backend,
            no_thinking=not args.thinking,
        )
        print(f"\n=== {name}: {json.dumps(cfg['spec'])} ===", flush=True)
        rec = run_isolated(script, cfg, log_dir, args.timeout)
        rec.update({"bench": "spec", "tag": tag, "env": info, "finished": now_iso()})
        append_jsonl(args.out, rec)
        print(summarize_line(rec), flush=True)
    print(f"\nWrote {len(methods)} records to {args.out}")


if __name__ == "__main__":
    main()
