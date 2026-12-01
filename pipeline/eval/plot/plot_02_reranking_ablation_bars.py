#!/usr/bin/env python3
"""Ablation bars for Mech-Ranker (hardneg + samelink).

Two panels side-by-side (R-Precision | nDCG@20). X-axis groups are model
sizes (0.6B / 4B / 8B). Four bars per group: full method + three ablations.

Run:
  python -u pipeline/eval/analyze/analyze_02_reranking_ablation.py
  python -u pipeline/eval/plot/plot_02_reranking_ablation_bars.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = ROOT / "data/analysis/02_reranking_ablation/ablation_metrics_with_ci.csv"
OUT_DIR = ROOT / "results/images"
STEM = "02_reranking_ablation_bars"
PDF_PATH = OUT_DIR / f"{STEM}.pdf"
PNG_PATH = OUT_DIR / f"{STEM}.png"

SIZES = ("0.6B", "4B", "8B")
METRICS = (
    ("R-Precision_point", "R-Precision (%)"),
    ("nDCG@20_point", "nDCG@20 (%)"),
)

METHODS = (
    {
        "key": "hardneg_samelink",
        "label": "Mech-Ranker",
        "color": "#dc2624",
        "hatch": "+++",
        "smallcaps": True,
    },
    {
        "key": "hardneg_samelink_only",
        "label": "w/o Random",
        "color": "#646295",
        "hatch": "xxx",
        "smallcaps": False,
    },
    {
        "key": "random",
        "label": "w/o Link-aware",
        "color": "#2b83ba",
        "hatch": "///",
        "smallcaps": False,
    },
    {
        "key": "samelink",
        "label": "w/o Hard",
        "color": "#1b9e77",
        "hatch": "\\\\\\",
        "smallcaps": False,
    },
)


def load_table(path: Path) -> dict[tuple[str, str], dict[str, float]]:
    table: dict[tuple[str, str], dict[str, float]] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["size"], row["method_key"])
            table[key] = {
                "R-Precision_point": float(row["R-Precision_point"]),
                "nDCG@20_point": float(row["nDCG@20_point"]),
            }
    return table


def legend_label_box(method: dict, fontsize: float = 11):
    props = dict(family="serif", color="#222222")
    if method.get("smallcaps"):
        return HPacker(
            children=[
                TextArea("M", textprops={**props, "size": fontsize}),
                TextArea("ECH", textprops={**props, "size": fontsize * 0.62}),
                TextArea("-Ranker", textprops={**props, "size": fontsize}),
            ],
            align="baseline",
            pad=0,
            sep=0,
        )
    return TextArea(method["label"], textprops={**props, "size": fontsize})


def legend_swatch(method: dict, width: float = 18.0, height: float = 10.0):
    area = DrawingArea(width, height, 0, 0)
    patch = Rectangle(
        (0.5, 0.5),
        width - 1.0,
        height - 1.0,
        facecolor="white",
        edgecolor=method["color"],
        hatch=method["hatch"],
        linewidth=1.6,
    )
    area.add_artist(patch)
    return area


def add_custom_legend(fig, axes, fontsize: float = 11):
    items = []
    for method in METHODS:
        items.append(
            HPacker(
                children=[legend_swatch(method), legend_label_box(method, fontsize=fontsize)],
                align="center",
                pad=0,
                sep=5,
            )
        )
    row = HPacker(children=items, align="center", pad=0, sep=12)
    pos0 = axes[0].get_position()
    pos1 = axes[-1].get_position()
    cx = 0.5 * (pos0.x0 + pos1.x1)
    box = AnnotationBbox(
        row,
        (cx, 0.955),
        xycoords="figure fraction",
        box_alignment=(0.5, 1.0),
        frameon=True,
        pad=0.40,
        bboxprops=dict(
            edgecolor="#cccccc",
            facecolor="white",
            boxstyle="round,pad=0.30",
            linewidth=1.0,
        ),
    )
    fig.add_artist(box)
    return box


def main() -> None:
    if not CSV_PATH.is_file():
        raise FileNotFoundError(
            f"{CSV_PATH}\nRun: python -u pipeline/eval/analyze/analyze_02_reranking_ablation.py"
        )
    table = load_table(CSV_PATH)
    missing = [
        (size, method["key"])
        for size in SIZES
        for method in METHODS
        if (size, method["key"]) not in table
    ]
    if missing:
        print("Missing entries (will leave blank bars):")
        for size, key in missing:
            print(f"  {size} / {key}")

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["hatch.linewidth"] = 1.5
    plt.rcParams["font.size"] = 12

    n_methods = len(METHODS)
    group_gap = 0.55
    bar_width = 0.115
    x = np.arange(len(SIZES), dtype=float) * group_gap
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * bar_width
    half_cluster = 0.5 * (n_methods - 1) * bar_width + bar_width * 0.55

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), dpi=150)

    for ax, (metric_key, ylabel) in zip(axes, METRICS):
        for m_idx, method in enumerate(METHODS):
            values = []
            for size in SIZES:
                cell = table.get((size, method["key"]))
                values.append(cell[metric_key] if cell else np.nan)
            bars = ax.bar(
                x + offsets[m_idx],
                values,
                width=bar_width,
                facecolor="white",
                edgecolor=method["color"],
                hatch=method["hatch"],
                linewidth=2.0,
                zorder=3,
            )
            for bar, val in zip(bars, values):
                if not np.isfinite(val):
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.18,
                    f"{val:.2f}",
                    ha="left",
                    va="bottom",
                    color=method["color"],
                    fontsize=6.0,
                    fontweight="bold",
                    rotation=45,
                    rotation_mode="anchor",
                    zorder=4,
                    clip_on=False,
                )

        finite = [
            table[(size, method["key"])][metric_key]
            for size in SIZES
            for method in METHODS
            if (size, method["key"]) in table
        ]
        y_max = max(finite) if finite else 80.0
        y_min = min(finite) if finite else 50.0
        pad = max(1.2, 0.12 * (y_max - y_min))
        ax.set_ylim(max(0.0, y_min - 2.2 * pad), y_max + 3.2 * pad)
        ax.set_xlim(x[0] - half_cluster, x[-1] + half_cluster)
        ax.set_xticks(x)
        ax.set_xticklabels(SIZES, fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.12, top=0.80, wspace=0.32)
    add_custom_legend(fig, axes, fontsize=10.5)
    fig.savefig(PDF_PATH, dpi=150)
    fig.savefig(PNG_PATH, dpi=150)
    print(f"Saved {PDF_PATH}")
    print(f"Saved {PNG_PATH}")


if __name__ == "__main__":
    main()
