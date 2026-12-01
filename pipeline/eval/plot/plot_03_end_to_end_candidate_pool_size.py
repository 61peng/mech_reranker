#!/usr/bin/env python3
"""Plot end-to-end metrics vs first-stage candidate pool size.

Reads: data/analysis/03_end_to_end_candidate_pool_size/candidate_pool_size_curve.json
Writes: results/images/03_end_to_end_candidate_pool_size.{pdf,png}

Run:
  python -u pipeline/eval/plot/plot_03_end_to_end_candidate_pool_size.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA_JSON = (
    REPO / "data/analysis/03_end_to_end_candidate_pool_size/candidate_pool_size_curve.json"
)
OUT_DIR = REPO / "results/images"
STEM = "03_end_to_end_candidate_pool_size"
PDF = OUT_DIR / f"{STEM}.pdf"
PNG = OUT_DIR / f"{STEM}.png"

MODEL_STYLE = (
    ("0.6B", "#F0A06A", "*", 10.0),
    ("4B", "#6BAED6", "o", 7.5),
    ("8B", "#7CB87A", "P", 8.0),
)


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, which="major", linestyle="--", linewidth=0.8, color="#C8C8C8", alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#4A4A4A")
        spine.set_linewidth(0.9)
    ax.tick_params(axis="both", labelsize=11, colors="#222222")


def plot_panels(runs: Sequence[dict], out_pdf: Path, out_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif", "serif"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    by_name: Dict[str, dict] = {r["name"]: r for r in runs}
    missing = [n for n, *_ in MODEL_STYLE if n not in by_name]
    if missing:
        raise SystemExit(f"missing runs for plot: {missing}")

    panels = (
        ("R-Precision", "R-Precision (%)"),
        ("nDCG@20", "nDCG@20 (%)"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharex=True)
    for ax, (metric, ylabel) in zip(axes, panels):
        for name, color, marker, msize in MODEL_STYLE:
            curve = by_name[name]["curve"]
            xs = [r["pool_size"] for r in curve]
            ys = np.array([r[f"{metric}_pct"] for r in curve], dtype=float)
            std = np.array([r[f"{metric}_boot_std_pct"] for r in curve], dtype=float)
            ax.fill_between(xs, ys - std, ys + std, color=color, alpha=0.18, linewidth=0)
            ax.plot(
                xs,
                ys,
                color=color,
                marker=marker,
                markersize=msize,
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=1.6,
                linewidth=2.0,
                label=name,
            )
        ax.set_ylabel(ylabel, fontsize=17)
        ax.set_xlabel("Size", fontsize=17)
        style_axes(ax)
        xs0 = [r["pool_size"] for r in by_name[MODEL_STYLE[0][0]]["curve"]]
        ax.set_xlim(min(xs0) - 5, max(xs0) + 5)
        ax.set_xticks(xs0[::2] if len(xs0) > 6 else xs0)

    handles, labels = axes[0].get_legend_handles_labels()
    leg = axes[0].legend(
        handles,
        labels,
        loc="lower right",
        frameon=True,
        fancybox=True,
        edgecolor="#C0C0C0",
        fontsize=12,
        borderpad=0.55,
        handlelength=2.2,
    )
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_alpha(0.5)

    fig.tight_layout(w_pad=1.4)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {out_pdf}", flush=True)
    print(f"wrote {out_png}", flush=True)


def main() -> None:
    if not DATA_JSON.is_file():
        raise FileNotFoundError(
            f"Missing {DATA_JSON}; run analyze_03_end_to_end_candidate_pool_size.py first"
        )
    payload = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    plot_panels(payload["runs"], PDF, PNG)


if __name__ == "__main__":
    main()
