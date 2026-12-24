#!/usr/bin/env python3
"""How does the speed of reading a prompt change with its length?

Attention work grows with the square of the prompt length, everything else grows in a
straight line. So a slow attention kernel hardly shows on short prompts and takes over on
long ones. One request at a time, one output token, prefix caching off.

  python bench/length_bench.py --dtype half --tag kaggle-t4
  python bench/length_bench.py --backends FLASH_ATTN:2,FLASH_ATTN:3,FLASH_ATTN:4 --tag modal-h100

A series stops after the first length that takes longer than --max-s seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn_bench import _csv, _parse_backend, _random_prompts, _timed_generate  # noqa: E402
from common import (  # noqa: E402
    append_jsonl,
    emit_result,
    gpu_info,
    gpu_label,
    median,
    now_iso,
    repeat_timed,
    run_isolated,
    summarize_line,
)


def worker(cfg: dict) -> None:
    rec: dict = {"status": "ok", "started": now_iso(), "lengths": []}
    t0 = time.perf_counter()
    try:
        from vllm import LLM, SamplingParams  # noqa: PLC0415

        kwargs = dict(model=cfg["model"], dtype=cfg["dtype"], max_model_len=max(cfg["lengths"]) + 64, max_num_seqs=4,
                      gpu_memory_utilization=cfg["gpu_mem"], enable_prefix_caching=False, seed=0)
        backend, fa_version = _parse_backend(cfg["backend"])
        if fa_version is not None:
            kwargs["attention_config"] = {"backend": backend, "flash_attn_version": fa_version}
        elif backend != "auto":
            kwargs["attention_backend"] = backend
        llm = LLM(**kwargs)
        rec["init_s"] = round(time.perf_counter() - t0, 1)
        vocab = len(llm.get_tokenizer())
        one = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)

        for n in cfg["lengths"]:
            def read() -> float:
                return _timed_generate(llm, _random_prompts(1, n, vocab, n), one)[0]  # noqa: B023

            first = read()  # may include compiling a kernel for this shape
            if first < 5:
                walls = repeat_timed(read, cfg["repeats"], min_total_s=2.0)
            elif first < 20:
                walls = [first, read(), read()]
            else:
                walls = [first]
            t = median(walls)
            row = {"tokens": n, "seconds": round(t, 4), "tok_s": round(n / t, 1), "samples": len(walls),
                   "tok_s_range": [round(n / max(walls), 1), round(n / min(walls), 1)]}
            rec["lengths"].append(row)
            print("  ", json.dumps(row), flush=True)
            if t > cfg["max_s"]:
                print("   (stopping: longer prompts would only take longer)", flush=True)
                break
    except Exception as e:  # noqa: BLE001
        import traceback  # noqa: PLC0415

        rec.update(status="error", error_type=type(e).__name__, error_tail=traceback.format_exc().strip().splitlines()[-12:])
    rec["worker_wall_s"] = round(time.perf_counter() - t0, 1)
    emit_result(rec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--backends", default="auto", help="comma list, as in attn_bench.py")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--lengths", default="512,1024,2048,4096,8000,16000,32000")
    ap.add_argument("--max-s", type=float, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/length.jsonl")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    if args.worker:
        worker(json.loads(args.worker))
        return
    info = gpu_info()
    tag = args.tag or gpu_label(info)
    print(f"GPU: {gpu_label(info)} | vLLM {info.get('vllm')} | tag={tag}")
    for backend in _csv(args.backends):
        label = backend.replace(":", "-fa")
        cfg = dict(run_id=f"length-{tag}-{label}-{int(time.time())}".replace(" ", "_"), label=label, model=args.model,
                   backend=backend, dtype=args.dtype, lengths=[int(x) for x in _csv(args.lengths)], max_s=args.max_s,
                   repeats=args.repeats, gpu_mem=args.gpu_mem)
        print(f"\n=== {label} ===", flush=True)
        rec = run_isolated(str(Path(__file__).resolve()), cfg, Path(args.out).parent / "logs", args.timeout)
        rec.update({"bench": "length", "tag": tag, "env": info, "finished": now_iso()})
        append_jsonl(args.out, rec)
        print(summarize_line(rec))
        for r in rec.get("lengths", []):
            print(f"  {r['tokens']:6d} tokens: {r['seconds']:8.3f} s  {r['tok_s']:10,.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
