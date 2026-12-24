#!/usr/bin/env python3
"""Draw the charts in the blog posts from results/length.jsonl.

    uv run python bench/post_charts.py --out ../piyuple.dev/content/posts/vllm-in-the-trenches-1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import GRID, SERIES, SURFACE, TEXT, TEXT2, latest, load  # noqa: E402


def series(recs: list[dict], tag: str, label: str) -> tuple[list[int], list[float]]:
    rec = next(r for r in recs if r["tag"] == tag and r["config"]["label"] == label and r["status"] == "ok")
    return [x["tokens"] for x in rec["lengths"]], [x["seconds"] for x in rec["lengths"]]


def draw(path: Path, title: str, unit: str, lines: list[tuple], ends: list[tuple], xmax: int, ticks: list[int],
         ymax: float | None = None) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
    fig.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for name, xs, ys, colour in lines:
        ax.plot(xs, ys, color=colour, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=name, clip_on=False)
    for text, x, y in ends:
        ax.annotate(text, (x, y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=10, color=TEXT)
    ax.set_title(title, loc="left", fontsize=12.5, color=TEXT, pad=14)
    ax.set_ylabel(unit, color=TEXT2)
    ax.set_xlabel("prompt length in tokens", color=TEXT2)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.tick_params(colors=TEXT2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(facecolor=SURFACE, edgecolor="none", framealpha=1, fontsize=9.5, loc="upper left", labelcolor=TEXT2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/charts")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = latest(load(Path(args.results) / "length.jsonl"))

    t4x, t4y = series(recs, "kaggle-t4", "auto")
    l4x, l4y = series(recs, "modal-l4", "auto")
    keep = [i for i, x in enumerate(l4x) if x <= max(t4x)]
    l4x, l4y = [l4x[i] for i in keep], [l4y[i] for i in keep]
    draw(out / "prompt-length-t4-l4.png", "Time to read one prompt, Qwen3-1.7B", "seconds",
         [("Kaggle T4", t4x, t4y, SERIES[0]), ("Modal L4", l4x, l4y, SERIES[1])],
         [(f"T4: {t4y[-1]:.0f} s", t4x[-1], t4y[-1]), (f"L4: {l4y[-1]:.1f} s", l4x[-1], l4y[-1])],
         18200, [0, 4000, 8000, 12000, 16000])

    fa = {v: series(recs, "modal-h100", f"FLASH_ATTN-fa{v}") for v in (2, 3, 4)}
    ms = {v: [y * 1000 for y in ys] for v, (_, ys) in fa.items()}
    draw(out / "flashattention-h100.png", "Time to read one prompt on an H100, Qwen3-1.7B", "milliseconds",
         [(f"FlashAttention {v}", fa[v][0], ms[v], SERIES[i]) for i, v in enumerate((2, 3, 4))],
         [(f"FA2: {ms[2][-1]:.0f} ms", 32000, ms[2][-1]), (f"FA3, FA4:\n{ms[3][-1]:.0f}, {ms[4][-1]:.0f} ms", 32000, ms[3][-1])],
         37500, [0, 8000, 16000, 24000, 32000], ymax=600)

    # Same scale and colours as the H100 chart, so the two can be compared.
    fb = {v: series(recs, "modal-b200", f"FLASH_ATTN-fa{v}") for v in (2, 4)}
    msb = {v: [y * 1000 for y in ys] for v, (_, ys) in fb.items()}
    draw(out / "flashattention-b200.png", "Time to read one prompt on a B200, Qwen3-1.7B", "milliseconds",
         [("FlashAttention 2", fb[2][0], msb[2], SERIES[0]), ("FlashAttention 4", fb[4][0], msb[4], SERIES[2])],
         [(f"FA2: {msb[2][-1]:.0f} ms", 32000, msb[2][-1]), (f"FA4: {msb[4][-1]:.0f} ms", 32000, msb[4][-1])],
         37500, [0, 8000, 16000, 24000, 32000], ymax=600)


if __name__ == "__main__":
    main()
