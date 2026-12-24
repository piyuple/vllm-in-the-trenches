#!/usr/bin/env python3
"""Why is one request alone sometimes slower per step than four together?

On Kaggle's T4 the speculative decoding baseline needed about 31 ms per step for one
request, but 20 ms per step for four. One request is less work, so it can't be slower
unless something else changed. Two suspects:

  clocks   the GPU lowers its clocks when it is lightly loaded
  engine   vLLM's asynchronous scheduling adds waiting time when there is only one request

This runs 1, 2, 4, 8 and then 1 request again, with asynchronous scheduling on and off,
and records the GPU's clocks, power and load during each phase.

    python bench/single_stream.py --dtype half --tag kaggle-t4
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import append_jsonl, emit_result, gpu_info, gpu_label, median, now_iso, run_isolated, summarize_line  # noqa: E402

class GpuSampler:
    """Reads the GPU's state from the driver four times a second while a phase runs."""

    def __enter__(self):
        import pynvml as nv  # noqa: PLC0415 - installed with vLLM

        nv.nvmlInit()
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        self.reads = {
            "core_mhz": lambda: nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM),
            "memory_mhz": lambda: nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_MEM),
            "power_w": lambda: nv.nvmlDeviceGetPowerUsage(gpu) / 1000,
            "load_pct": lambda: nv.nvmlDeviceGetUtilizationRates(gpu).gpu,
            "temp_c": lambda: nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
            "perf_state": lambda: nv.nvmlDeviceGetPerformanceState(gpu),
        }
        self.rows: dict[str, list] = {k: [] for k in self.reads}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self) -> None:
        while not self.stop.wait(0.25):
            for name, read in self.reads.items():
                try:
                    self.rows[name].append(read())
                except Exception:  # noqa: BLE001 - not every GPU reports everything
                    pass

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.stats = {k: round(median(v), 1) for k, v in self.rows.items() if v}


def worker(cfg: dict) -> None:
    rec: dict = {"status": "ok", "started": now_iso(), "phases": []}
    try:
        from vllm import LLM, SamplingParams  # noqa: PLC0415

        llm = LLM(model=cfg["model"], dtype=cfg["dtype"], max_model_len=4096, gpu_memory_utilization=0.85, max_num_seqs=16,
                  enable_prefix_caching=False, async_scheduling=cfg["async"], seed=0)
        rng = random.Random(5)
        params = SamplingParams(max_tokens=256, temperature=0.0, ignore_eos=True)

        def run(n: int) -> float:
            prompts = [{"prompt_token_ids": [rng.randint(1000, 30000) for _ in range(32)]} for _ in range(n)]
            t = time.perf_counter()
            llm.generate(prompts, params, use_tqdm=False)
            return time.perf_counter() - t

        run(1)  # warm-up
        for n in (1, 2, 4, 8, 1):
            walls: list[float] = []
            with GpuSampler() as gpu:
                while len(walls) < 3 or sum(walls) < cfg["phase_s"]:
                    walls.append(run(n))
            steps = [w / 256 * 1000 for w in walls]
            phase = {"requests": n, "ms_per_step": round(median(steps), 2),
                     "ms_per_step_range": [round(min(steps), 2), round(max(steps), 2)], **gpu.stats}
            rec["phases"].append(phase)
            print("  ", json.dumps(phase), flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback  # noqa: PLC0415

        rec.update(status="error", error_type=type(e).__name__, error_tail=traceback.format_exc().strip().splitlines()[-12:])
    emit_result(rec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--phase-s", type=float, default=12, help="seconds per phase")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/single_stream.jsonl")
    args = ap.parse_args()
    if args.worker:
        worker(json.loads(args.worker))
        return
    info = gpu_info()
    tag = args.tag or gpu_label(info)
    for use_async in (True, False):
        label = f"async-{'on' if use_async else 'off'}"
        cfg = {"run_id": f"single-{tag}-{label}-{int(time.time())}".replace(" ", "_"), "label": label, "model": args.model,
               "dtype": args.dtype, "async": use_async, "phase_s": args.phase_s}
        print(f"\n=== {label} ===", flush=True)
        rec = run_isolated(str(Path(__file__).resolve()), cfg, Path(args.out).parent / "logs", 1800)
        rec.update({"bench": "single_stream", "tag": tag, "env": info, "finished": now_iso()})
        append_jsonl(args.out, rec)
        print(summarize_line(rec))
        for p in rec.get("phases", []):
            print(f"  {p['requests']} request(s): {p['ms_per_step']:6.2f} ms/step  core {p.get('core_mhz', '?')} MHz  "
                  f"memory {p.get('memory_mhz', '?')} MHz  {p.get('power_w', '?')} W  load {p.get('load_pct', '?')}%")


if __name__ == "__main__":
    main()
