#!/usr/bin/env python3
"""Pairwise accuracy bars: Retrieval + Stage1/Stage2 by model size.

Retrieval stands alone; each size has a close S1/S2 pair (no overlap),
with a larger gap between size groups. Two-row x labels: S1/S2 then size.

Run:
  python -u pipeline/eval/plot/plot_02_reranking_semantic_misrank_pairwise_accuracy_bars.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = ROOT / "data/analysis/02_reranking_semantic_misrank/semantic_misrank_correction.csv"
OUT_DIR = ROOT / "results/images"
STEM = "02_reranking_semantic_misrank_pairwise_accuracy_bars"
PDF_PATH = OUT_DIR / f"{STEM}.pdf"
PNG_PATH = OUT_DIR / f"{STEM}.png"

SIZES = ("0.6B", "4B", "8B")

# Pale fills + soft edges; open circles / large grid / large stars.
STYLES = {
    "retrieval": {
        "face": "#eaf4fb",
        "edge": "#9ec3dd",
        "hatch": "O",
        "label": "Semantic similarity",
    },
    "stage1": {
        "face": "#fff1ea",
        "edge": "#e8b59a",
        "hatch": "+",
        "label": "Stage 1",
    },
    "stage2": {
        "face": "#eaf8f0",
        "edge": "#8fceb0",
        "hatch": "*",
        "label": "Stage 2",
    },
}

BAR_WIDTH = 0.32
# Within a size pair: small visible gap (not touching).
PAIR_GAP = 0.08
PAIR_STEP = BAR_WIDTH + PAIR_GAP
GROUP_GAP = 0.24  # between size groups / after semantic-sim bar


def load_csv(path: Path) -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            table[row["size"]] = {
                "emb": float(row["emb_acc"]),
                "s1": float(row["all_stage1"]),
                "s2": float(row["all_stage2"]),
            }
    return table


def draw_bar(ax, x, height, style):
    ax.bar(
        x,
        height,
        width=BAR_WIDTH,
        facecolor=style["face"],
        edgecolor=style["edge"],
        hatch=style["hatch"],
        linewidth=1.8,
        zorder=3,
    )
    ax.text(
        x,
        height + 0.20,
        f"{height:.2f}",
        ha="center",
        va="bottom",
        color=style["edge"],
        fontsize=9,
        fontweight="bold",
        zorder=4,
        clip_on=False,
    )


def main() -> None:
    table = load_csv(CSV_PATH)
    emb = table[SIZES[0]]["emb"]

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["hatch.linewidth"] = 1.35
    plt.rcParams["font.size"] = 12

    fig, ax = plt.subplots(figsize=(5.4, 4.3), dpi=150)

    # Compact layout: tight S1/S2 pairs, modest gaps between groups.
    ret_x = 0.0
    pair_width = PAIR_STEP + BAR_WIDTH  # span of one S1/S2 cluster
    first_center = ret_x + BAR_WIDTH / 2 + GROUP_GAP + pair_width / 2
    group_centers = first_center + np.arange(3) * (pair_width + GROUP_GAP)
    xs_s1 = group_centers - PAIR_STEP / 2
    xs_s2 = group_centers + PAIR_STEP / 2

    draw_bar(ax, ret_x, emb, STYLES["retrieval"])
    for i, size in enumerate(SIZES):
        draw_bar(ax, xs_s1[i], table[size]["s1"], STYLES["stage1"])
        draw_bar(ax, xs_s2[i], table[size]["s2"], STYLES["stage2"])

    tick_pos = [ret_x]
    tick_lab = [""]
    for i in range(len(SIZES)):
        tick_pos.extend([xs_s1[i], xs_s2[i]])
        tick_lab.extend(["S1", "S2"])
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lab, fontsize=10)

    ax.set_ylim(82.0, 96.0)
    # "similarity" shares the same baseline as "0.6B"/"4B"/"8B"; "Semantic" sits above.
    label_y = -0.13
    label_kw = dict(
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="baseline",
        fontweight="bold",
        clip_on=False,
    )
    for center, size in zip(group_centers, SIZES):
        ax.text(center, label_y, size, fontsize=12, **label_kw)
    ax.text(ret_x, label_y, "similarity", fontsize=10.5, **label_kw)
    ax.text(
        ret_x,
        label_y + 0.055,
        "Semantic",
        fontsize=10.5,
        **label_kw,
    )

    ax.set_ylabel("Pairwise accuracy (%)", fontsize=13, fontweight="bold")
    right = xs_s2[-1] + BAR_WIDTH / 2 + 0.15
    ax.set_xlim(ret_x - BAR_WIDTH / 2 - 0.12, right)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    legend = [
        Patch(
            facecolor=STYLES[k]["face"],
            edgecolor=STYLES[k]["edge"],
            hatch=STYLES[k]["hatch"],
            linewidth=1.6,
            label=STYLES[k]["label"],
        )
        for k in ("retrieval", "stage1", "stage2")
    ]
    leg = ax.legend(
        handles=legend,
        loc="upper left",
        frameon=True,
        fancybox=True,
        edgecolor="#d0d0d0",
        fontsize=11,
        framealpha=0.35,
    )
    leg.get_frame().set_linewidth(0.6)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)
    fig.savefig(PDF_PATH, bbox_inches="tight")
    fig.savefig(PNG_PATH, bbox_inches="tight")
    print(f"Saved {PDF_PATH}")
    print(f"Saved {PNG_PATH}")


if __name__ == "__main__":
    main()
