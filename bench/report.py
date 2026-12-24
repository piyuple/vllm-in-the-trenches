#!/usr/bin/env python3
"""Turn results/*.jsonl into Markdown tables and PNG charts for the blog post.

  python bench/report.py
  python bench/report.py --charts-dir content/posts/vllm-in-the-trenches/

Reads results/attn.jsonl, length.jsonl, kv.jsonl and spec.jsonl (any that exist).
Writes results/report.md and PNG charts.
"""

from __future__ import annotations

import argparse
import calendar
import json
import sys
import time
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
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in recs if not str(r.get("tag", "")).startswith("smoke")]  # smoke tests aren't results


def finished_at(r: dict) -> float:
    """Epoch seconds. Kaggle, Modal and your laptop can be in different time zones."""
    try:
        t = time.strptime(r["finished"], "%Y-%m-%dT%H:%M:%S%z")
        return calendar.timegm(t) - (t.tm_gmtoff or 0)
    except (KeyError, ValueError):
        return 0.0


def latest(recs: list[dict]) -> list[dict]:
    """If you re-ran a config, keep the newest result, whatever order the files were merged in."""
    out: dict = {}
    for r in sorted(recs, key=finished_at):
        out[(r.get("tag"), r.get("config", {}).get("label"))] = r
    return list(out.values())


def fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def fmt_range(r: dict, key: str, nd: int = 1) -> str:
    """Median, then the lowest and highest sample: '1,234.0 (1,220.1–1,241.7)'."""
    span = r.get(f"{key}_range")
    text = fmt(r.get(key), nd)
    return f"{text} ({fmt(span[0], nd)}–{fmt(span[1], nd)})" if span else text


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
HEAD = ("| Run | Backend used | FA ver. | Init (s) | Compile (s) | TTFT (ms) | ITL (ms) | Batch-64 tok/s | Prefill tok/s | KV cache (tokens) | PPL |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")


def attn_row(r: dict) -> str:
    lab = r["config"]["label"]
    if r.get("status") != "ok":
        return f"| {lab} | ✗ {r.get('status')} | | | | | | | | | |"
    return (
        f"| {lab} | `{r.get('backend_reported') or '?'}` | {r.get('fa_version_reported') or '-'} | "
        f"{fmt(r.get('init_s'))} | {fmt(r.get('compile_s'))} | {fmt(r.get('decode_ttft_ms'))} | {fmt_range(r, 'decode_itl_ms', 2)} | "
        f"{fmt_range(r, 'batch_out_tok_s', 0)} | {fmt_range(r, 'prefill_tok_s', 0)} | {fmt(r.get('kv_cache_tokens'))} | "
        f"{fmt(r.get('ppl'), 3)} |"
    )


def attn_tables(recs: list[dict]) -> str:
    by_tag = defaultdict(list)
    for r in latest(recs):
        by_tag[r["tag"]].append(r)
    md = ["## Attention backends (per GPU)\n", "Speeds are medians, with the lowest and highest sample in brackets.\n"]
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


def kernel(r: dict) -> str:
    """What really ran, e.g. 'TRITON_ATTN' or 'FLASH_ATTN (FA3)'."""
    fa = r.get("fa_version_reported")
    return (r.get("backend_reported") or "?") + (f" (FA{fa})" if fa and r.get("backend_reported") == "FLASH_ATTN" else "")


def noise_rows(recs: list[dict]) -> list[str]:
    ok = [r for r in recs if r.get("status") == "ok" and r.get("backend_reported")]
    out = []
    for a in ok:
        if a["config"]["backend"] != "auto":
            continue
        for b in ok:
            same = all(a["config"][k] == b["config"][k] for k in ("model", "dtype")) and a["tag"] == b["tag"]
            if not same or b["config"]["backend"] == "auto" or kernel(a) != kernel(b):
                continue
            diffs = []
            for key in ("decode_itl_ms", "batch_out_tok_s", "prefill_tok_s"):
                x, y = a.get(key), b.get(key)
                diffs.append(f"{abs(x - y) / x * 100:.1f}%" if x and y else "-")
            out.append(f"| {a['tag']} | {a['config']['dtype']} | {kernel(a)} | " + " | ".join(diffs) + " |")
    return sorted(out)


def cross_gpu_tables(recs: list[dict]) -> str:
    """dtype × GPU and FlashAttention version × GPU, from the plain runs only."""
    recs = [r for r in latest(recs) if default_knobs(r)]
    md = ["## Across GPUs\n"]

    # Only vLLM's default backend. Picking the fastest backend per cell would compare
    # kernels and dtypes at the same time. Never mix models in a row.
    cell = {(r["tag"], r["config"]["model"], r["config"]["dtype"]): r for r in recs if r["config"]["backend"] == "auto"}
    order = ["half", "bfloat16", "float32", "auto"]
    dtypes = sorted({k[2] for k in cell}, key=lambda d: order.index(d) if d in order else 9)
    if cell:
        md.append("### dtype × GPU (vLLM's default backend: batch-64 tok/s · perplexity)\n")
        md.append("| GPU | Model | Backend | " + " | ".join(dtypes) + " |")
        md.append("|---|---|---|" + "---:|" * len(dtypes))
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
            mine = [r for k, r in cell.items() if k[:2] == (tag, model)]
            used = sorted({kernel(r) for r in mine if r.get("status") == "ok"})
            md.append(f"| {tag} · {gpu_of(mine[0])} | {model.split('/')[-1]} | {', '.join(used) or '-'} | " + " | ".join(row) + " |")
        md.append("")

    noise = noise_rows(recs)
    if noise:
        md += ["### Noise check\n", "Two runs of the same kernel: vLLM's default, and the same backend asked for by name. "
               "A difference between backends that is smaller than this is not a result.\n",
               "| GPU | dtype | Kernel | ITL | Batch-64 | Prefill |", "|---|---|---|---:|---:|---:|", *noise, ""]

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
            md.append(f"{start} | FA{r.get('fa_version_reported') or '?'} | {fmt_range(r, 'decode_itl_ms', 2)} | "
                      f"{fmt_range(r, 'batch_out_tok_s', 0)} | {fmt_range(r, 'prefill_tok_s', 0)} | "
                      f"{'silent fallback' if silent_fallback(r) else ''} |")
        md.append("")
    return "\n".join(md)


# --------------------------------------------------------------------------- #
# Prompt length
# --------------------------------------------------------------------------- #
def length_series(recs: list[dict]) -> dict:
    """{(tag, kernel): {tokens: row}}, by what really ran."""
    out: dict = {}
    for r in latest(recs):
        if r.get("status") == "ok" and r.get("lengths"):
            out[(r["tag"], kernel(r))] = {x["tokens"]: x for x in r["lengths"]}
    return dict(sorted(out.items()))


def length_table(recs: list[dict]) -> str:
    series = length_series(recs)
    md = ["## Prompt speed by prompt length\n", "Prompt tokens read per second, one request at a time.\n"]
    md.append("| Prompt tokens | " + " | ".join(f"{t} · {k}" for t, k in series) + " |")
    md.append("|---:|" + "---:|" * len(series))
    for n in sorted({n for rows in series.values() for n in rows}):
        md.append(f"| {n:,} | " + " | ".join(fmt(rows[n]["tok_s"], 0) if n in rows else "-" for rows in series.values()) + " |")
    fails = [r for r in latest(recs) if r.get("status") != "ok"]
    md += [""] + [f"- `{r['tag']} {r['config']['label']}` failed: `{fail_reason(r)}`" for r in fails]
    return "\n".join(md) + "\n"


# --------------------------------------------------------------------------- #
# KV cache
# --------------------------------------------------------------------------- #
def kv_tables(recs: list[dict]) -> str:
    recs = latest(recs)
    md = ["## KV cache\n"]
    for tag in sorted({r["tag"] for r in recs}):
        rows = {r["config"]["label"]: r for r in recs if r["tag"] == tag}
        any_r = next(iter(rows.values()))
        md.append(f"### {tag} · {gpu_of(any_r)} · `{any_r['config']['model']}` ({any_r['config']['dtype']})\n")

        nc = rows.get("hf-nocache-vs-cache")
        if nc and nc.get("status") == "ok":
            by = {(x["use_cache"], x["new_tokens"]): x for x in nc["runs"]}
            md.append("**No KV cache vs KV cache** (HF transformers, batch 1, 128-token prompt)\n")
            md += ["| New tokens | With cache (ms/token) | Without cache (ms/token) | Slowdown |", "|---:|---:|---:|---:|"]
            for n in sorted({k[1] for k in by}):
                a, b = by.get((True, n)), by.get((False, n))
                ratio = f"{b['ms_per_token'] / a['ms_per_token']:.1f}×" if a and b else "-"
                md.append(f"| {n} | {fmt(a and a['ms_per_token'], 2)} | {fmt(b and b['ms_per_token'], 2)} | {ratio} |")
            md.append("")

        paged = [r for lab, r in rows.items() if lab.startswith(("hf-static", "vllm-paged"))]
        if paged:
            md.append("**Static batching + contiguous cache (HF) vs paged cache + continuous batching (vLLM)**  \n"
                      "128 requests, 256-token prompts, output lengths 16–512\n")
            md += ["| Setup | Useful tok/s | Wall (s) | Wasted decode work | Peak mem (GiB) | Status |",
                   "|---|---:|---:|---:|---:|---|"]
            order = sorted(paged, key=lambda r: (r["config"]["label"] != "vllm-paged", r["config"].get("hf_batch", 0)))
            for r in order:
                st = r.get("status")
                md.append(f"| {r['config']['label']} | {fmt_range(r, 'useful_tok_s', 0)} | {fmt(r.get('wall_s'))} | "
                          f"{fmt(r['wasted_fraction'] * 100, 0) + '%' if r.get('wasted_fraction') is not None else '-'} | "
                          f"{fmt(r.get('peak_mem_gib'), 2) if r.get('peak_mem_gib') else ('preallocated' if r['config']['label'] == 'vllm-paged' else '-')} | "
                          f"{'ok' if st == 'ok' else '✗ ' + str(st)} |")
            vl = rows.get("vllm-paged")
            if vl:
                caps = [h for h in vl.get("log_highlights", []) if "KV cache size" in h]
                md += [f"\nvLLM log: `{c}`" for c in caps[:2]]
            md.append("")

        on, off = rows.get("prefix-cache-on"), rows.get("prefix-cache-off")
        if on or off:
            md.append("**Prefix caching** (64 requests sharing a 2,048-token prefix)\n")
            md += ["| Prefix caching | Cold TTFT (ms) | Warm TTFT (ms) | Batch-64 wall (s) | Hit rate |",
                   "|---|---:|---:|---:|---:|"]
            for name, r in (("off", off), ("on", on)):
                if not r:
                    continue
                if r.get("status") != "ok":
                    md.append(f"| {name} | ✗ | | | |")
                    continue
                hr = r.get("prefix_cache_hit_rate")
                md.append(f"| {name} | {fmt_range(r, 'ttft_cold_ms')} | {fmt_range(r, 'ttft_warm_ms')} | "
                          f"{fmt_range(r, 'batch64_wall_s', 2)} | {fmt(hr * 100, 0) + '%' if hr is not None else '-'} |")
            md.append("")
    return "\n".join(md)


# --------------------------------------------------------------------------- #
# Speculative decoding
# --------------------------------------------------------------------------- #
def first_difference(base_runs: dict, r: dict) -> list[str]:
    """Show where the first changed answer splits off, with a little context."""
    for x in r["runs"]:
        b = base_runs.get((x["temperature"], x["category"], x["concurrency"])) or {}
        for new, old in zip(x.get("texts") or [], b.get("texts") or []):
            if new != old:
                i = next((i for i, (p, q) in enumerate(zip(new, old)) if p != q), min(len(new), len(old)))
                return [f"  - first split ({x['category']}, character {i}): baseline {old[max(0, i - 40):i + 40]!r}, "
                        f"this run {new[max(0, i - 40):i + 40]!r}"]
    return []


def spec_tables(recs: list[dict]) -> str:
    recs = latest(recs)
    by_tag = defaultdict(dict)
    for r in recs:
        by_tag[r["tag"]][r["config"]["label"]] = r
    md = ["## Speculative decoding\n"]
    suspicious = False
    for tag, methods in by_tag.items():
        base = methods.get("baseline")
        base_runs = {}
        if base and base.get("status") == "ok":
            base_runs = {(x["temperature"], x["category"], x["concurrency"]): x for x in base["runs"]}
        any_rec = next(iter(methods.values()))
        md.append(f"### {tag} · {gpu_of(any_rec)}  \nmodel `{any_rec['config']['model']}`, "
                  f"vLLM `{any_rec.get('env', {}).get('vllm')}`\n")
        md.append("Speedup = output tok/s relative to baseline at the same batch size. AL = mean acceptance length.\n")
        levels = sorted({x["concurrency"] for m in methods.values() if m.get("status") == "ok" for x in m["runs"]})
        cats = ["edit", "extract", "chat", "math"]
        md += ["| Method | Category | " + " | ".join(f"c={c}" for c in levels) + " | AL (c=1) |",
               "|---|---|" + "---:|" * (len(levels) + 1)]
        for name, r in methods.items():
            if name == "baseline":
                continue
            if r.get("status") != "ok":
                md.append(f"| {name} | ✗ {r.get('status')} | `{fail_reason(r)[:120]}` |" + " |" * len(levels))
                continue
            runs = {(x["temperature"], x["category"], x["concurrency"]): x for x in r["runs"]}
            temps = sorted({k[0] for k in runs})
            for t in temps:
                for cat in cats:
                    cells = []
                    for c in levels:
                        x, b = runs.get((t, cat, c)), base_runs.get((t, cat, c))
                        cells.append(f"{x['out_tok_s'] / b['out_tok_s']:.2f}×" if x and b else (fmt(x["out_tok_s"]) if x else "-"))
                    al = runs.get((t, cat, 1), {}).get("acceptance_len")
                    # One step yields at most `al` tokens and is never cheaper than a normal
                    # step, so a bigger speedup means the baseline itself was slow.
                    x, b = runs.get((t, cat, 1)), base_runs.get((t, cat, 1))
                    if x and b and al and x["out_tok_s"] / b["out_tok_s"] > al * 1.05:
                        cells[levels.index(1)] += " ⚠"
                        suspicious = True
                    tl = f" (T={t})" if len(temps) > 1 else ""
                    md.append(f"| {name}{tl} | {cat} | " + " | ".join(cells) + f" | {fmt(al, 2)} |")
        if base_runs:
            md.append("\n**Greedy output identical to baseline? (c=1, T=0)**\n")
            for name, r in methods.items():
                if name == "baseline" or r.get("status") != "ok":
                    continue
                same = total = 0
                for x in r["runs"]:
                    b = base_runs.get((x["temperature"], x["category"], x["concurrency"]))
                    if x.get("texts") and b and b.get("texts"):
                        for a, bb in zip(x["texts"], b["texts"]):
                            total += 1
                            same += a == bb
                if total:
                    md.append(f"- `{name}`: {same}/{total} prompts identical (full text)")
                    md += first_difference(base_runs, r)
        md.append("")
    if suspicious:
        md.append("⚠ Faster than the acceptance length allows. The baseline was unusually slow here, so don't quote "
                  "this speedup.\n")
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


def length_chart(plt, recs: list[dict], outdir: Path) -> str:
    """One panel per GPU, each with its own scale from zero: the GPUs are too far apart to share one."""
    series = length_series(recs)
    tags = sorted({t for t, _ in series})
    names = {"FLASH_ATTN (FA2)": "FA2", "FLASH_ATTN (FA3)": "FA3", "FLASH_ATTN (FA4)": "FA4"}
    fig, axes = plt.subplots(1, len(tags), figsize=(max(5.5, 4 * len(tags)), 3.8), dpi=150, squeeze=False)
    for ax, tag in zip(axes[0], tags):
        for (t, k), rows in series.items():
            if t != tag:
                continue
            name = names.get(k, k)
            xs = sorted(rows)
            ax.plot(xs, [rows[x]["tok_s"] for x in xs], color=COLOR.get(name, SERIES[-1]), linewidth=2, marker="o", markersize=4, label=name)
        _style(ax, tag, "prompt tokens per second" if tag == tags[0] else "")
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.set_xlabel("prompt length (tokens)", color=TEXT2)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = outdir / "prompt-length.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return str(p)


def charts(attn, length, kv, spec, outdir: Path) -> list[str]:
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

    if length_series(length):
        made.append(length_chart(plt, length, outdir))

    kv = latest(kv)
    for tag in sorted({r["tag"] for r in kv}):
        nc = next((r for r in kv if r["tag"] == tag and r["config"]["label"] == "hf-nocache-vs-cache"
                   and r.get("status") == "ok"), None)
        if nc:
            fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
            for i, flag in enumerate((True, False)):
                pts = sorted((x["new_tokens"], x["ms_per_token"]) for x in nc["runs"] if x["use_cache"] == flag)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[i], linewidth=2, marker="o",
                            markersize=5, label="with KV cache" if flag else "without KV cache")
                    ax.annotate("with KV cache" if flag else "without KV cache", pts[-1], color=TEXT2, fontsize=8,
                                xytext=(4, 0), textcoords="offset points", va="center")
            # Linear axes from zero: a log axis would make steady growth look explosive.
            ax.set_ylim(bottom=0)
            _style(ax, f"Cost per generated token, {tag}", "ms per token")
            ax.set_xlabel("tokens generated", color=TEXT2)
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            fig.tight_layout()
            p = outdir / f"kv-nocache-{tag.replace(' ', '_')}.png"
            fig.savefig(p, bbox_inches="tight")
            plt.close(fig)
            made.append(str(p))
        paged = [r for r in kv if r["tag"] == tag and r["config"]["label"].startswith(("hf-static", "vllm-paged"))
                 and r.get("status") == "ok"]
        if paged:
            paged.sort(key=lambda r: (r["config"]["label"] != "vllm-paged", r["config"].get("hf_batch", 0)))
            fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
            labs = [r["config"]["label"] for r in paged]
            vals = [r["useful_tok_s"] for r in paged]
            cols = [SERIES[0] if lab == "vllm-paged" else SERIES[1] for lab in labs]
            bars = ax.bar(range(len(labs)), vals, 0.7, color=cols)
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:,.0f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7,
                            color=TEXT2, xytext=(0, 2), textcoords="offset points")
            ax.set_xticks(range(len(labs)), labs, rotation=20)
            _style(ax, f"Useful output tokens/s, same 128 requests, {tag}", "tokens/s")
            fig.tight_layout()
            p = outdir / f"kv-paged-{tag.replace(' ', '_')}.png"
            fig.savefig(p, bbox_inches="tight")
            plt.close(fig)
            made.append(str(p))
    spec = latest(spec)
    for tag in sorted({r["tag"] for r in spec}):
        methods = {r["config"]["label"]: r for r in spec if r["tag"] == tag and r.get("status") == "ok"}
        base = methods.pop("baseline", None)
        if not base or not methods:
            continue
        b = {(x["category"], x["concurrency"]): x["out_tok_s"] for x in base["runs"] if x["temperature"] == 0.0}
        levels = sorted({k[1] for k in b})
        cats = ["edit", "extract", "chat", "math"]
        fig, axes = plt.subplots(1, len(levels), figsize=(4 * len(levels), 3.8), dpi=150, sharey=True)
        axes = axes if len(levels) > 1 else [axes]
        width = 0.8 / len(methods)
        for ax, c in zip(axes, levels):
            for i, (name, r) in enumerate(methods.items()):
                runs = {(x["category"], x["concurrency"]): x["out_tok_s"] for x in r["runs"] if x["temperature"] == 0.0}
                vals = [runs.get((cat, c), 0) / b[(cat, c)] if b.get((cat, c)) else 0 for cat in cats]
                ax.bar([j + i * width for j in range(len(cats))], vals, width * 0.92, color=SERIES[i % len(SERIES)], label=name)
            ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle="--")
            ax.set_xticks([j + 0.4 - width / 2 for j in range(len(cats))], cats)
            _style(ax, f"batch size {c}", "speedup vs no speculation" if c == levels[0] else "")
        axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=len(methods))
        fig.suptitle(f"Speculative decoding speedup, {tag}", x=0.02, ha="left", color=TEXT, fontsize=12)
        fig.tight_layout()
        p = outdir / f"spec-{tag.replace(' ', '_')}.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        made.append(str(p))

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
    length = load(res / "length.jsonl")
    if length:
        parts.append(length_table(length))
    kv = load(res / "kv.jsonl")
    if kv:
        parts.append(kv_tables(kv))
    spec = load(res / "spec.jsonl")
    if spec:
        parts.append(spec_tables(spec))
    report = "\n\n".join(parts) or "No results yet."
    (res / "report.md").write_text(report + "\n")
    print(report)
    made = charts(attn, length, kv, spec, out)
    for m in made:
        print("chart:", m)


if __name__ == "__main__":
    main()
