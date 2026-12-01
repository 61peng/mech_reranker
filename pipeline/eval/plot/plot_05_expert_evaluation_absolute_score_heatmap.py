#!/usr/bin/env python3
"""Absolute-score heatmaps: one panel per domain (rows=systems, cols=dimensions).

Reads: valid_check/results_absolute/
Writes: results/images/05_expert_evaluation_absolute_score_heatmap.{pdf,png}
"""

from __future__ import annotations

import json
import os
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

ROOT = str(Path(__file__).resolve().parents[3])
RESULTS_DIR = os.path.join(ROOT, "valid_check/results_absolute")
OUT_DIR = os.path.join(ROOT, "results/images")
STEM = "05_expert_evaluation_absolute_score_heatmap"

DIMS = [
    "causal_support",
    "mechanism_explanatory_power",
    "evidence_specificity",
    "evidence_sufficiency",
    "overall_usability",
]
DIM_DISPLAY = {
    "causal_support": "CS",
    "mechanism_explanatory_power": "ME",
    "evidence_specificity": "ES",
    "evidence_sufficiency": "EF",
    "overall_usability": "OU",
}

SYSTEMS = ["mech", "bm25", "ctxl", "lft"]
SYSTEM_DISPLAY = {
    "mech": "MECH-Ranker",  # rendered via mech_ranker_label
    "bm25": "BM25",
    "ctxl": "Contextual AI Reranker",
    "lft": "Qwen3-Reranker+LFT",
}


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

DOMAINS = [
    ("metals", "Metals & Alloys"),
    ("biomaterials", "Biomaterials"),
    ("nanomaterials", "Nanomaterials"),
    ("coatings", "Coatings"),
]

cmap_ice_blue = LinearSegmentedColormap.from_list(
    "ice_blue", ["#F4F9F9", "#D6EAF8", "#85C1E9"]
)


def load_domain_matrix(domain_slug: str) -> np.ndarray:
    """Return (n_systems, n_dims) mean scores for one domain (both experts pooled)."""
    mat = np.full((len(SYSTEMS), len(DIMS)), np.nan)
    for i, system in enumerate(SYSTEMS):
        scores = {d: [] for d in DIMS}
        for expert_id in (1, 2):
            path = os.path.join(
                RESULTS_DIR, system, f"{domain_slug}_expert_{expert_id}.json"
            )
            if not os.path.exists(path):
                continue
            blob = json.load(open(path, encoding="utf-8"))
            for ev in blob.get("evaluations", []):
                sc = ev.get("scores") or {}
                for dim in DIMS:
                    if dim in sc and sc[dim] is not None:
                        scores[dim].append(float(sc[dim]))
        for j, dim in enumerate(DIMS):
            if scores[dim]:
                mat[i, j] = float(np.mean(scores[dim]))
    return mat


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["xtick.labelsize"] = 11
    plt.rcParams["ytick.labelsize"] = 11

    matrices = [load_domain_matrix(slug) for slug, _ in DOMAINS]
    finite = np.concatenate([m[np.isfinite(m)] for m in matrices])
    vmin = max(1.2, float(np.min(finite)) - 0.05) if len(finite) else 1.2
    vmax = min(2.0, float(np.max(finite)) + 0.02) if len(finite) else 2.0

    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.2), sharey=True)
    im = None
    for ax, (slug, title), data in zip(axes, DOMAINS, matrices):
        im = ax.imshow(data, aspect="equal", cmap=cmap_ice_blue, vmin=vmin, vmax=vmax)
        ax.set_title(title, pad=6, fontsize=13)
        ax.set_xticks(np.arange(len(DIMS)))
        ax.set_xticklabels([DIM_DISPLAY[d] for d in DIMS], fontsize=11)
        ax.set_yticks(np.arange(len(SYSTEMS)))
        # Plain labels for non-MECH; MECH uses small-caps AnnotationBbox
        ylabels = ["" if s == "mech" else SYSTEM_DISPLAY[s] for s in SYSTEMS]
        ax.set_yticklabels(ylabels, fontsize=11)
        if ax is axes[0]:
            mech_i = SYSTEMS.index("mech")
            ax.add_artist(
                AnnotationBbox(
                    mech_ranker_label(fontsize=11),
                    (-0.02, mech_i),
                    xycoords=("axes fraction", "data"),
                    box_alignment=(1.0, 0.5),
                    frameon=False,
                    pad=0,
                    annotation_clip=False,
                )
            )

        ax.set_xticks(np.arange(-0.5, len(DIMS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(SYSTEMS), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(which="major", bottom=False, left=False, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                if not np.isfinite(val):
                    continue
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#2C3E50",
                )

    fig.subplots_adjust(left=0.20, right=0.88, top=0.90, bottom=0.10, wspace=0.12)
    # Match colorbar height to the aspect=equal heatmap cells (not the taller axes box)
    fig.canvas.draw()
    last = axes[-1]
    inv = fig.transFigure.inverted()
    _, y_lo = inv.transform(last.transData.transform((-0.5, len(SYSTEMS) - 0.5)))
    _, y_hi = inv.transform(last.transData.transform((-0.5, -0.5)))
    cax = fig.add_axes(
        [last.get_position().x1 + 0.012, min(y_lo, y_hi), 0.012, abs(y_hi - y_lo)]
    )
    cbar = fig.colorbar(im, cax=cax)
    cbar.outline.set_visible(False)
    cbar.set_label("Average score", fontsize=11)
    cbar.ax.tick_params(labelsize=10)

    os.makedirs(OUT_DIR, exist_ok=True)
    png_path = os.path.join(OUT_DIR, f"{STEM}.png")
    pdf_path = os.path.join(OUT_DIR, f"{STEM}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved:\n  {png_path}\n  {pdf_path}")


if __name__ == "__main__":
    main()
