"""Shared helpers for the vLLM benchmark scripts.

Every benchmark config runs in a *fresh Python process*. That is deliberate:
vLLM does not reliably hand GPU memory back after `del llm`, the attention
backend is chosen once per process, and a crash (OOM, illegal memory access,
missing kernel) in one config must not take the whole sweep down with it.
Failures are results too, so they are written to the JSONL file like any
other run.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

RESULT_PREFIX = "RESULT_JSON:"

# Lines worth keeping from vLLM's own logs. These end up in the results file
# so the blog post can quote the real messages instead of paraphrasing them.
INTERESTING_LOG_PATTERNS = [
    r"Using \S+ attention backend out of potential backends: .*",
    r"Using AttentionBackendEnum\.\w+ backend",
    r"Selected backend .* is not valid for this configuration.*",
    r"No valid attention backend found.*",
    r"Your device .* doesn't support torch\.\w+.*",
    r"Casting torch\.\w+ to torch\.\w+",
    r"Bfloat16 is only supported on GPUs.*",
    r"Unknown vLLM environment variable detected.*",
    r"[Mm]aximum concurrency for .*",
    r"GPU KV cache size: .*",
    r"Available KV cache memory: .*",
    r"Graph capturing finished in .*",
    r"torch\.compile (?:took|takes) .*",
    r"Model loading took .*",
    r"init engine .* took .*",
    r"CUDA out of memory.*",
    r"OutOfResources.*",
    r"no kernel image is available.*",
    r"CUDA driver version is insufficient.*",
    r"libcudart\.so\.\d+.*",
    r"Failed to find C compiler.*",
    r"[Cc]ustom all-?reduce.*",
    r"NCCL.*(?:error|WARN).*",
    r"Prefix cache hit rate: [\d.]+%",
    r"Using FlashAttention version \S+",
    r"FlashAttention \d is not supported \(.*",
    r"Cannot use FA version .*",
    r"FA\d .*(?:defaulting|upgrading).*",
    r"(?:Value|Runtime|Type|Assertion|NotImplemented)Error: .*",
]


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001 - best effort only
        return ""


def gpu_info() -> dict:
    """What hardware/software are we on? Cheap, no vLLM import."""
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if shutil.which("nvidia-smi"):
        q = _run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        )
        gpus = []
        for line in q.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 4:
                gpus.append(
                    {
                        "name": parts[0],
                        "compute_cap": parts[1],
                        "driver": parts[2],
                        "memory": parts[3],
                    }
                )
        info["gpus"] = gpus
        header = _run(["nvidia-smi"])
        m = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", header)
        info["driver_max_cuda"] = m.group(1) if m else None
        topo = _run(["nvidia-smi", "topo", "-m"])
        info["topology"] = topo if len(info["gpus"]) > 1 else None
    else:
        info["gpus"] = []
    try:
        import torch  # noqa: PLC0415

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
    except Exception as e:  # noqa: BLE001
        info["torch"] = f"unavailable: {e}"
    try:
        from importlib.metadata import version  # noqa: PLC0415

        info["vllm"] = version("vllm")
    except Exception:  # noqa: BLE001
        info["vllm"] = None
    return info


def gpu_label(info: dict) -> str:
    gpus = info.get("gpus") or []
    if not gpus:
        return "cpu"
    name = gpus[0]["name"].replace("NVIDIA ", "").replace("Tesla ", "")
    return f"{name} x{len(gpus)}" if len(gpus) > 1 else name


def append_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def median(xs: list[float]) -> float:
    return statistics.median(xs)


def repeat_timed(fn, repeats: int, min_total_s: float = 5.0, max_n: int = 20) -> list[float]:
    """Time fn() at least `repeats` times, and keep going until min_total_s has passed.

    A fast GPU finishes some workloads in a fraction of a second, where one sample
    is mostly noise. fn must return its own wall time in seconds.
    """
    samples: list[float] = []
    while len(samples) < repeats or (sum(samples) < min_total_s and len(samples) < max_n):
        samples.append(fn())
    return samples


def rate_stats(name: str, tokens: float, walls: list[float], nd: int = 1) -> dict:
    """Tokens per second as median, [min, max] and sample count, e.g. batch_out_tok_s*."""
    rates = [tokens / w for w in walls]
    return {
        name: round(median(rates), nd),
        f"{name}_range": [round(min(rates), nd), round(max(rates), nd)],
        f"{name}_n": len(rates),
    }


def emit_result(record: dict) -> None:
    """Called by a worker: print the result on one line the parent can find."""
    print(RESULT_PREFIX + json.dumps(record, default=str), flush=True)


def extract_log_highlights(text: str, limit: int = 40) -> list[str]:
    seen: list[str] = []
    for pat in INTERESTING_LOG_PATTERNS:
        for m in re.finditer(pat, text):
            line = m.group(0).strip()[:400]
            if line not in seen:
                seen.append(line)
    return seen[:limit]


def reported_backend(text: str) -> str | None:
    m = re.search(r"Using (\S+?) attention backend out of potential backends", text)
    if m:
        return m.group(1)
    m = re.search(r"Using AttentionBackendEnum\.(\w+) backend", text)
    return m.group(1) if m else None


def reported_kv_tokens(text: str) -> int | None:
    m = re.search(r"GPU KV cache size: ([\d,]+) tokens", text)
    return int(m.group(1).replace(",", "")) if m else None


def reported_compile_s(text: str) -> float | None:
    """torch.compile time. It is part of init, and nearly zero when vLLM's disk cache is warm."""
    m = re.search(r"torch\.compile (?:took|takes) ([\d.]+) s", text)
    return float(m.group(1)) if m else None


def reported_fa_version(text: str) -> str | None:
    m = re.search(r"Using FlashAttention version (\d)", text)
    return m.group(1) if m else None


def failure_reason(rec: dict) -> str:
    """The most useful line about why a run failed.

    vLLM's final exception is usually a generic "Engine core initialization failed",
    while the real reason was logged earlier by the engine process.
    """
    keys = ("not valid", "No valid", "Bfloat16", "is not supported (", "out of memory")
    # Every T4 run logs "FlashAttention 2 is not supported", even healthy ones. It is only
    # the reason for a failure if FlashAttention was asked for.
    asked_fa = "FLASH_ATTN" in str(rec.get("config", {}).get("backend"))
    logged = next(
        (h for h in rec.get("log_highlights", [])
         if any(k in h for k in keys) and (asked_fa or not h.startswith("FlashAttention"))),
        None,
    )
    if logged:
        return logged
    # Otherwise the first real exception in the log, not vLLM's generic wrapper around it.
    raised = (h for h in rec.get("log_highlights", []) if "Error: " in h[:30] and "initialization failed" not in h)
    return next(raised, None) or (rec.get("error_tail") or ["unknown"])[-1]


def last_error_lines(text: str, n: int = 25) -> list[str]:
    """The bit of a traceback a human actually wants to read."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    for i in range(len(lines) - 1, -1, -1):
        if re.match(r"^\w*(Error|Exception)\b|^\w+\.\w+Error|^RuntimeError|^ValueError", lines[i]):
            return lines[max(0, i - n + 1) : i + 1]
    return lines[-n:]


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill the worker and everything it started.

    vLLM's engine core is a separate process. Killing only the worker can leave
    that process alive and still holding GPU memory, which would ruin the next run.
    """
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_isolated(script: str, cfg: dict, log_dir: str | Path, timeout_s: int) -> dict:
    """Run `script --worker '<json cfg>'` in a fresh process and collect its result."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cfg['run_id']}.log"
    env = os.environ.copy()
    # DEBUG, not INFO: since vLLM 0.35 the "Using X attention backend" line is only
    # logged at DEBUG, and that line is the proof of which backend really ran.
    env["VLLM_LOGGING_LEVEL"] = "DEBUG"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    t0 = time.perf_counter()
    timed_out = False
    err_path = log_path.with_suffix(".stderr")
    # Files, not pipes: a leftover engine process would hold a pipe open and make us wait for it.
    with log_path.open("w") as fout, err_path.open("w") as ferr:
        proc = subprocess.Popen(
            [sys.executable, script, "--worker", json.dumps(cfg)],
            stdout=fout,
            stderr=ferr,
            env=env,
            start_new_session=True,  # own process group, so _kill_group reaches the engine too
        )
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            _kill_group(proc)  # on timeout, on Ctrl-C, and for stragglers after a crash
            proc.wait()
    rc = None if timed_out else proc.returncode
    wall = time.perf_counter() - t0
    out = log_path.read_text(errors="replace")
    err = err_path.read_text(errors="replace")
    err_path.unlink()
    log_path.write_text(out + "\n----- STDERR -----\n" + err)

    record: dict | None = None
    for line in out.splitlines():
        if line.startswith(RESULT_PREFIX):
            record = json.loads(line[len(RESULT_PREFIX) :])
    # Drop our own RESULT line so log scraping only sees what vLLM printed.
    combined = "\n".join(ln for ln in (out + "\n" + err).splitlines() if not ln.startswith(RESULT_PREFIX))
    if record is None:
        record = {"status": "timeout" if timed_out else "crash"}
        record["error_tail"] = [f"timed out after {timeout_s} s"] if timed_out else last_error_lines(combined)
    record.update(
        {
            "config": cfg,
            "returncode": rc,
            "process_wall_s": round(wall, 2),
            "backend_reported": reported_backend(combined),
            "fa_version_reported": reported_fa_version(combined),
            "kv_cache_tokens": reported_kv_tokens(combined),
            "compile_s": reported_compile_s(combined),
            "log_highlights": extract_log_highlights(combined),
            "log_file": str(log_path),
        }
    )
    return record


def summarize_line(rec: dict) -> str:
    cfg = rec.get("config", {})
    label = cfg.get("label") or cfg.get("run_id")
    if rec.get("status") == "skipped":
        return f"[skipped] {label}: {rec.get('note')}"
    if rec.get("status") != "ok":
        return f"[{rec.get('status')}] {label}: {failure_reason(rec)[:200]}"
    bits = [f"[ok] {label} (backend={rec.get('backend_reported')})"]
    if rec.get("fa_version_reported"):
        bits.append(f"fa={rec['fa_version_reported']}")
    for k in ("init_s", "ppl", "decode_itl_ms", "batch_out_tok_s", "prefill_tok_s", "out_tok_s", "acceptance_len",
              "useful_tok_s", "peak_mem_gib", "wasted_fraction", "ttft_cold_ms", "ttft_warm_ms",
              "batch64_wall_s", "prefix_cache_hit_rate"):
        if k in rec and rec[k] is not None:
            bits.append(f"{k}={rec[k]}")
    return " ".join(bits)
