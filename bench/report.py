#!/usr/bin/env python3
"""Turn results/*.jsonl into Markdown tables and PNG charts for the blog post.

  python bench/report.py
  python bench/report.py --charts-dir content/posts/vllm-in-the-trenches/

Reads results/attn.jsonl.
Writes results/report.md and PNG charts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import failure_reason  # noqa: E402

# Fixed categorical order (never cycled, never re-ranked).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Each backend keeps its colour in every chart.
COLOR = dict(zip(["FA2", "FA3", "FA4", "FLASH_ATTN", "FLASHINFER", "TRITON_ATTN", "FLEX_ATTENTION"], SERIES))
TEXT, TEXT2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def latest(recs: list[dict]) -> list[dict]:
    """If you re-ran a config, keep the newest result."""
    out: dict = {}
    for r in recs:
        out[(r.get("tag"), r.get("config", {}).get("label"))] = r
    return list(out.values())


def fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def gpu_of(r: dict) -> str:
    g = (r.get("env") or {}).get("gpus") or [{}]
    return f"{g[0].get('name', '?').replace('NVIDIA ', '')} (sm{str(g[0].get('compute_cap', '?')).replace('.', '')})"


def fail_reason(r: dict) -> str:
    return failure_reason(r)[:300].replace("|", "/").replace("`", "'")  # keep the Markdown intact


def default_knobs(r: dict) -> bool:
    """True for a plain run: CUDA graphs on, default KV dtype and block size."""
    c = r["config"]
    return not c.get("enforce_eager") and c.get("kv_cache_dtype", "auto") == "auto" and c.get("block_size", "auto") == "auto"


def split_backend(r: dict) -> tuple[str, str | None]:
    """'FLASH_ATTN:3' -> ('FLASH_ATTN', '3')."""
    name, _, ver = r["config"]["backend"].partition(":")
    return name, ver or None


def series_name(r: dict) -> str:
    name, ver = split_backend(r)
    return f"FA{ver}" if ver else name


def silent_fallback(r: dict) -> bool:
    """Asked for one FlashAttention version, vLLM ran another."""
    want, got = split_backend(r)[1], r.get("fa_version_reported")
    return r.get("status") == "ok" and bool(want and got and want != got)


# --------------------------------------------------------------------------- #
# Attention
# --------------------------------------------------------------------------- #
HEAD = ("| Run | Backend used | FA ver. | Init (s) | TTFT (ms) | ITL (ms) | Batch-64 tok/s | Prefill tok/s | KV cache (tokens) | PPL |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|")


def attn_row(r: dict) -> str:
    lab = r["config"]["label"]
    if r.get("status") != "ok":
        return f"| {lab} | ✗ {r.get('status')} | | | | | | | | |"
    return (
        f"| {lab} | `{r.get('backend_reported') or '?'}` | {r.get('fa_version_reported') or '-'} | "
        f"{fmt(r.get('init_s'))} | {fmt(r.get('decode_ttft_ms'))} | {fmt(r.get('decode_itl_ms'), 2)} | "
        f"{fmt(r.get('batch_out_tok_s'))} | {fmt(r.get('prefill_tok_s'), 0)} | {fmt(r.get('kv_cache_tokens'))} | "
        f"{fmt(r.get('ppl'), 3)} |"
    )


def attn_tables(recs: list[dict]) -> str:
    by_tag = defaultdict(list)
    for r in latest(recs):
        by_tag[r["tag"]].append(r)
    md = ["## Attention backends (per GPU)\n"]
    for tag, rows in by_tag.items():
        env = rows[0].get("env", {})
        rows.sort(key=lambda r: r["config"]["label"])
        plain = [r for r in rows if default_knobs(r)]
        knobs = [r for r in rows if not default_knobs(r)]
        md.append(f"### {tag} · {gpu_of(rows[0])}  \n`vLLM {env.get('vllm')}`, `torch {env.get('torch')}`, "
                  f"model `{rows[0]['config']['model']}`\n")
        if plain:
            md += [HEAD, *map(attn_row, plain), ""]
        if knobs:
            # Repeat the matching plain rows so every knob has its baseline next to it.
            keys = {(r["config"]["backend"], r["config"]["dtype"]) for r in knobs}
            base = [r for r in plain if (r["config"]["backend"], r["config"]["dtype"]) in keys]
            md += ["**Knobs: eager mode, KV-cache dtype, block size**\n", HEAD, *map(attn_row, base + knobs), ""]
        sanity = {r["config"]["label"]: r.get("sanity_text") for r in rows if r.get("status") == "ok"}
        if len(set(sanity.values())) > 1:
            md.append("**Greedy outputs differ between runs:**\n")
            md += [f"- `{lab}`: {txt!r}" for lab, txt in sanity.items()] + [""]
        for r in filter(silent_fallback, rows):
            md.append(f"⚠ `{r['config']['label']}` asked for FA{split_backend(r)[1]} "
                      f"but vLLM ran FA{r['fa_version_reported']}.\n")
        fails = [r for r in rows if r.get("status") != "ok"]
        if fails:
            md.append("**What failed, in vLLM's words:**\n")
            md += [f"- `{r['config']['label']}`: `{fail_reason(r)}`" for r in fails] + [""]
    return "\n".join(md)


def cross_gpu_tables(recs: list[dict]) -> str:
    """dtype × GPU and FlashAttention version × GPU, from the plain runs only."""
    recs = [r for r in latest(recs) if default_knobs(r)]
    md = ["## Across GPUs\n"]

    # One cell per (tag, dtype): the fastest backend that worked. Never mix models in a row.
    cell: dict = {}
    for r in recs:
        key = (r["tag"], r["config"]["model"], r["config"]["dtype"])
        prev = cell.get(key)
        speed = r.get("batch_out_tok_s") or 0
        if prev is None or (r.get("status") == "ok" and (prev.get("status") != "ok" or speed > (prev.get("batch_out_tok_s") or 0))):
            cell[key] = r
    order = ["half", "bfloat16", "float32", "auto"]
    dtypes = sorted({k[2] for k in cell}, key=lambda d: order.index(d) if d in order else 9)
    if cell:
        md.append("### dtype × GPU (fastest backend per cell: batch-64 tok/s · perplexity)\n")
        md.append("| GPU | Model | " + " | ".join(dtypes) + " |")
        md.append("|---|---|" + "---:|" * len(dtypes))
        for tag, model in sorted({k[:2] for k in cell}):
            row = []
            for d in dtypes:
                r = cell.get((tag, model, d))
                if r is None:
                    row.append("-")
                elif r.get("status") != "ok":
                    row.append("✗")
                else:
                    row.append(f"{fmt(r.get('batch_out_tok_s'), 0)} · {fmt(r.get('ppl'), 3)}")
            any_r = next(r for k, r in cell.items() if k[:2] == (tag, model))
            md.append(f"| {tag} · {gpu_of(any_r)} | {model.split('/')[-1]} | " + " | ".join(row) + " |")
        md.append("")

    fa = [r for r in recs if split_backend(r)[0] == "FLASH_ATTN"]
    if fa:
        md.append("### FlashAttention versions\n")
        md.append("| GPU | dtype | Asked for | Ran | ITL (ms) | Batch-64 tok/s | Prefill tok/s | Note |")
        md.append("|---|---|---|---|---:|---:|---:|---|")
        for r in sorted(fa, key=lambda r: (r["tag"], r["config"]["label"])):
            want = split_backend(r)[1]
            asked = f"FA{want}" if want else "FLASH_ATTN (default)"
            start = f"| {r['tag']} | {r['config']['dtype']} | {asked}"
            if r.get("status") != "ok":
                md.append(f"{start} | ✗ | | | | `{fail_reason(r)[:160]}` |")
                continue
            md.append(f"{start} | FA{r.get('fa_version_reported') or '?'} | {fmt(r.get('decode_itl_ms'), 2)} | "
                      f"{fmt(r.get('batch_out_tok_s'))} | {fmt(r.get('prefill_tok_s'), 0)} | "
                      f"{'silent fallback' if silent_fallback(r) else ''} |")
        md.append("")
    return "\n".join(md)


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def _style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=12)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.tick_params(colors=TEXT2, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    from matplotlib.ticker import FuncFormatter  # noqa: PLC0415

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if abs(v) >= 10 else f"{v:g}"))


def _grouped(plt, groups, series, value, title, unit, path):
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    width = 0.8 / max(1, len(series))
    for i, s in enumerate(series):
        # Skip missing bars instead of drawing a zero: "did not run" is not "0 tokens/s".
        pts = [(j + i * width, value(g, s)) for j, g in enumerate(groups) if value(g, s)]
        bars = ax.bar([x for x, _ in pts], [v for _, v in pts], width * 0.92, color=COLOR[s], label=s)
        for b, (_, v) in zip(bars, pts):
            ax.annotate(f"{v:,.0f}" if v > 50 else f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), ha="center",
                        va="bottom", fontsize=7, color=TEXT2, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(groups))], groups)
    _style(ax, title, unit)
    ax.legend(frameon=False, fontsize=8, ncol=min(6, len(series)), loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def charts(attn, outdir: Path) -> list[str]:
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        return []
    outdir.mkdir(parents=True, exist_ok=True)
    made = []

    # Bars compare like with like: plain runs, a named backend, and one dtype per GPU
    # (bf16 where the GPU has it, fp16 where it doesn't). Runs where vLLM swapped the
    # FlashAttention version are left out: the label would be a lie.
    ok = [r for r in latest(attn) if r.get("status") == "ok" and default_knobs(r)
          and r["config"]["backend"] != "auto" and not silent_fallback(r)]
    have = defaultdict(set)
    for r in ok:
        have[r["tag"]].add(r["config"]["dtype"])
    pick = {t: next((d for d in ("bfloat16", "half", "auto", "float32") if d in ds), None) for t, ds in have.items()}
    ok = [r for r in ok if r["config"]["dtype"] == pick[r["tag"]]]
    if ok:
        def val(metric):
            return lambda t, s: next((r.get(metric) for r in ok if r["tag"] == t and series_name(r) == s), None)

        tags = sorted({r["tag"] for r in ok})
        names = [n for n in COLOR if n in {series_name(r) for r in ok}]
        made.append(_grouped(plt, tags, names, val("batch_out_tok_s"),
                             "Batch of 64: output tokens per second (higher is better)", "tokens/s",
                             outdir / "attn-batch_out_tok_s.png"))
        made.append(_grouped(plt, tags, names, val("decode_itl_ms"),
                             "Single request: time between tokens (lower is better)", "ms",
                             outdir / "attn-decode_itl_ms.png"))
        versions = [n for n in names if n in ("FA2", "FA3", "FA4")]
        ftags = sorted({r["tag"] for r in ok if series_name(r) in versions})
        if versions:
            for metric, title in (("prefill_tok_s", "FlashAttention versions: prefill tokens per second"),
                                  ("batch_out_tok_s", "FlashAttention versions: batch-64 output tokens per second")):
                made.append(_grouped(plt, ftags, versions, val(metric), title, "tokens/s", outdir / f"fa-{metric}.png"))

    return made


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--charts-dir", default=None)
    args = ap.parse_args()
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    out = Path(args.charts_dir) if args.charts_dir else res / "charts"
    parts = []
    attn = load(res / "attn.jsonl")
    if attn:
        parts += [attn_tables(attn), cross_gpu_tables(attn)]
    report = "\n\n".join(parts) or "No results yet."
    (res / "report.md").write_text(report + "\n")
    print(report)
    made = charts(attn, out)
    for m in made:
        print("chart:", m)


if __name__ == "__main__":
    main()
