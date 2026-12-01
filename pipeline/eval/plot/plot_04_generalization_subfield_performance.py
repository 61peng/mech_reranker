#!/usr/bin/env python3
"""Subfield (material-type) nDCG@20 bars + sample-count line.

Reads: data/analysis/04_generalization_subfield_performance/subfield_performance.json
Writes: results/images/04_generalization_subfield_performance.{pdf,png}

Run:
  python -u pipeline/eval/plot/plot_04_generalization_subfield_performance.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
JSON_PATH = ROOT / "data/analysis/04_generalization_subfield_performance/subfield_performance.json"
OUT_DIR = ROOT / "results/images"
STEM = "04_generalization_subfield_performance"
PDF_PATH = OUT_DIR / f"{STEM}.pdf"
PNG_PATH = OUT_DIR / f"{STEM}.png"

TARGET_TYPES = [
    "Composite Material",
    "Polymer",
    "Nanomaterial",
    "Coatings and Thin Films",
    "Ceramic",
    "Metals and Alloys",
    "Biomaterial",
]
CATEGORIES = [
    "Composite\nMaterial",
    "Polymer",
    "Nanomaterial",
    "Coatings &\nThin Films",
    "Ceramic",
    "Metals\n& Alloys",
    "Biomaterial",
]

# left → right: 8B, 4B, 0.6B (same order as the notebook)
SERIES = [
    ("8B", "Reranker-8B: nDCG@20", "#f4a582", "..."),
    ("4B", "Reranker-4B: nDCG@20", "#9970ab", "ooo"),
    ("0.6B", "Reranker-0.6B: nDCG@20", "#5aae61", "---"),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "serif"

    with open(JSON_PATH, encoding="utf-8") as f:
        data = json.load(f)

    counts = []
    series_vals = {m: [] for m, *_ in SERIES}
    for mat in TARGET_TYPES:
        counts.append(data["results"]["8B"][mat]["num_evaluated_queries"])
        for model, *_ in SERIES:
            series_vals[model].append(
                data["results"][model][mat]["metrics"].get("nDCG@20", 0.0) * 100.0
            )

    x = np.arange(len(CATEGORIES))
    width = 0.25
    offsets = (-width, 0.0, width)

    fig, ax1 = plt.subplots(figsize=(16, 8))
    ax2 = ax1.twinx()

    rects = []
    for (model, label, color, hatch), offset in zip(SERIES, offsets):
        bars = ax1.bar(
            x + offset,
            series_vals[model],
            width,
            label=label,
            facecolor="white",
            edgecolor=color,
            linewidth=1.4,
            hatch=hatch,
            zorder=3,
        )
        rects.append(bars)

    sample_color = "#1f77b4"
    ax2.plot(
        x,
        counts,
        color=sample_color,
        marker="o",
        markersize=9,
        linewidth=2.8,
        label="Sample Count",
        zorder=4,
        markeredgecolor=sample_color,
        markeredgewidth=1.2,
        markerfacecolor="white",
    )

    for bars in rects:
        for rect in bars:
            height = rect.get_height()
            if height > 0:
                ax1.annotate(
                    f"{height:.2f}",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                )

    ax1.set_xlabel("Domain", fontsize=18)
    ax1.set_ylabel("nDCG@20 (%)", fontsize=18)
    ax2.set_ylabel("Sample Count", fontsize=18, color=sample_color)
    ax1.set_xticks(x)
    ax1.set_xticklabels(CATEGORIES, fontsize=14, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=12)
    ax2.tick_params(axis="y", labelsize=12, colors=sample_color)

    ymin = min(min(v) for v in series_vals.values()) - 3.0
    ymax = max(max(v) for v in series_vals.values()) + 4.0
    ax1.set_ylim(max(0.0, ymin), ymax)
    ax2.set_ylim(0, max(counts) * 1.25)

    ax1.yaxis.grid(True, linestyle=":", linewidth=0.7, color="#bbbbbb", zorder=0)
    ax1.set_axisbelow(True)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    legend = ax1.legend(
        lines_1 + lines_2,
        labels_1 + labels_2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=2,
        fontsize=13,
        frameon=True,
        fancybox=True,
        framealpha=0.78,
        facecolor="white",
        edgecolor="#bdbdbd",
        borderpad=0.9,
        labelspacing=0.6,
        handlelength=2.2,
        columnspacing=1.5,
    )
    legend.set_zorder(10)
    legend.get_frame().set_linewidth(1.0)

    # Match id_ood_ndcg20: left+bottom only (no outer box); default spine thickness.
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("top", "left", "bottom"):
        ax2.spines[spine].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(sample_color)

    ax1.tick_params(axis="both", colors="black")
    ax2.tick_params(axis="y", colors=sample_color)

    plt.subplots_adjust(bottom=0.12)
    fig.savefig(PDF_PATH, dpi=300, bbox_inches="tight")
    fig.savefig(PNG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {PDF_PATH}")
    print(f"Wrote {PNG_PATH}")


if __name__ == "__main__":
    main()
