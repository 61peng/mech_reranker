#!/usr/bin/env python3
"""LIMA-style horizontal stacked win/tie/lose bars for Mech vs baselines.

Reads: valid_check/results_pairwise/
Writes: results/images/05_expert_evaluation_pairwise_winrate_bars.{pdf,png}
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Rectangle

ROOT = str(Path(__file__).resolve().parents[3])
RESULTS_DIR = os.path.join(ROOT, "valid_check/results_pairwise")
OUT_DIR = os.path.join(ROOT, "results/images")
STEM = "05_expert_evaluation_pairwise_winrate_bars"

BASELINES = [
    ("bm25", "BM25"),
    ("ctxl", "Contextual AI Reranker"),
    ("lft", "Qwen3-Reranker+LFT"),
]

# Sampled from the LIMA preference chart (dark → mid → light blue)
COLOR_WIN = "#2060F8"
COLOR_TIE = "#4890F8"
COLOR_LOSE = "#B0D0F8"


def load_counts():
    counts = defaultdict(Counter)
    for path in glob(os.path.join(RESULTS_DIR, "*.json")):
        blob = json.load(open(path, encoding="utf-8"))
        for ev in blob.get("evaluations", []):
            meta = ev.get("_meta") or {}
            cid = meta.get("comparison_id") or ev.get("comparison_id") or ""
            if "_vs_" not in cid:
                continue
            baseline = cid.split("_vs_")[-1]
            preferred = meta.get("preferred_system")
            if preferred is None:
                continue
            counts[baseline][preferred] += 1
    return counts


def mech_ranker_label(suffix: str = "", fontsize: float = 10):
    """MECH-Ranker: M larger; ECH flatter and slightly shorter than M."""
    props = dict(family="serif", color="#222222")
    children = [
        TextArea("M", textprops={**props, "size": fontsize * 1.12}),
        TextArea("ECH", textprops={**props, "size": fontsize * 0.90}),
        TextArea("-Ranker", textprops={**props, "size": fontsize}),
    ]
    if suffix:
        children.append(TextArea(suffix, textprops={**props, "size": fontsize}))
    return HPacker(children=children, align="baseline", pad=0, sep=0)


def legend_swatch(color: str, width: float = 16.0, height: float = 11.0):
    area = DrawingArea(width, height, 0, 0)
    area.add_artist(
        Rectangle(
            (0.5, 0.5),
            width - 1.0,
            height - 1.0,
            facecolor=color,
            edgecolor="white",
            linewidth=0.6,
        )
    )
    return area


def add_custom_legend(ax, fontsize: float = 11):
    items = [
        HPacker(
            children=[legend_swatch(COLOR_WIN), mech_ranker_label(" wins", fontsize)],
            align="center",
            pad=0,
            sep=5,
        ),
        HPacker(
            children=[
                legend_swatch(COLOR_TIE),
                TextArea(
                    "Tie", textprops=dict(family="serif", color="#222222", size=fontsize)
                ),
            ],
            align="center",
            pad=0,
            sep=5,
        ),
        HPacker(
            children=[legend_swatch(COLOR_LOSE), mech_ranker_label(" loses", fontsize)],
            align="center",
            pad=0,
            sep=5,
        ),
    ]
    row = HPacker(children=items, align="center", pad=0, sep=16)
    box = AnnotationBbox(
        row,
        (0.5, 1.06),
        xycoords="axes fraction",
        box_alignment=(0.5, 0.0),
        frameon=False,
        pad=0.15,
    )
    ax.add_artist(box)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    counts = load_counts()

    labels = []
    wins, ties, loses = [], [], []
    for key, name in BASELINES:
        c = counts[key]
        n = sum(c.values()) or 1
        labels.append(name)
        wins.append(c.get("mech", 0) / n * 100)
        ties.append(c.get("tie", 0) / n * 100)
        loses.append(c.get(key, 0) / n * 100)

    # Stronger baselines at bottom (like LIMA).
    labels = labels[::-1]
    wins = wins[::-1]
    ties = ties[::-1]
    loses = loses[::-1]

    # Match heatmap fonts; slightly longer bars than 7.0" (not stretching the combined panel)
    plt.rcParams["font.family"] = "serif"
    # ~same pixel height as heatmap so combined fonts stay matched
    fig, ax = plt.subplots(figsize=(10.0, 2.05))

    y = np.arange(len(labels), dtype=float)
    height = 0.62
    left_t = np.array(wins)
    left_l = np.array(wins) + np.array(ties)

    bars_w = ax.barh(
        y, wins, height=height, left=0, color=COLOR_WIN, edgecolor="white", linewidth=0.6
    )
    bars_t = ax.barh(
        y, ties, height=height, left=left_t, color=COLOR_TIE, edgecolor="white", linewidth=0.6
    )
    bars_l = ax.barh(
        y, loses, height=height, left=left_l, color=COLOR_LOSE, edgecolor="white", linewidth=0.6
    )

    def annotate(bars, values, light_bg=False):
        for bar, val in zip(bars, values):
            if val < 3.5:
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.0f}%",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="#111111" if light_bg else "white",
            )

    annotate(bars_w, wins, light_bg=False)
    annotate(bars_t, ties, light_bg=True)
    annotate(bars_l, loses, light_bg=True)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=12)
    ax.set_xlim(0, 100)
    ax.set_ylim(y[0] - 0.55, y[-1] + 0.55)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=12)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=4)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")

    # Match absolute heatmap domain titles (e.g. "Metals & Alloys", fontsize=13)
    add_custom_legend(ax, fontsize=13)

    fig.subplots_adjust(left=0.32, right=0.98, top=0.86, bottom=0.16)
    os.makedirs(OUT_DIR, exist_ok=True)
    png = os.path.join(OUT_DIR, f"{STEM}.png")
    pdf = os.path.join(OUT_DIR, f"{STEM}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved:\n  {png}\n  {pdf}")


if __name__ == "__main__":
    main()
