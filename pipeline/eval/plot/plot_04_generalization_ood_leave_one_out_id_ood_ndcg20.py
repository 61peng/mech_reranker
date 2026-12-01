#!/usr/bin/env python3
"""Three-panel grouped bars: Stage1/Stage2 × ID/OOD (nDCG@20) for 0.6B/4B/8B.

Color encodes domain (ID vs OOD); hatch encodes stage (Stage1 vs Stage2).
Font/size follows ``valid_check/plot_absolute_heatmap.py``.

Run:
  python -u pipeline/eval/plot/plot_04_generalization_ood_leave_one_out_id_ood_ndcg20.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = ROOT / "data/analysis/04_generalization_ood_leave_one_out"
OUT_DIR = ROOT / "results/images"
STEM = "04_generalization_ood_leave_one_out_id_ood_ndcg20"
MODELS = ("0.6B", "4B", "8B")

SPLITS = [
    ("excl_journal_Acta_Materialia", "Acta\nMaterialia"),
    ("excl_journal_Nano_Letters", "Nano\nLetters"),
    ("excl_journal_Advanced_Energy_Materials", "Advanced Energy\nMaterials"),
    ("excl_material_Nanomaterial", "Nanomaterial"),
    ("excl_material_Coatings_and_Thin_Films", "Coatings and\nThin Films"),
    ("excl_year_2024_2025", "2024–2025"),
]

COLOR_ID = "#9970ab"
COLOR_OOD = "#5aae61"

SERIES = [
    ("stage1", "in_domain", "Stage1 → ID", COLOR_ID, "///"),
    ("stage1", "out_of_domain", "Stage1 → OOD", COLOR_OOD, "///"),
    ("stage2", "in_domain", "Stage2 → ID", COLOR_ID, "xxx"),
    ("stage2", "out_of_domain", "Stage2 → OOD", COLOR_OOD, "xxx"),
]


def darker(color: str, amount: float = 0.35) -> str:
    rgb = np.asarray(mcolors.to_rgb(color))
    return mcolors.to_hex(rgb * (1.0 - amount))


def load_ndcg20(path: Path) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["domain"] not in {"in_domain", "out_of_domain"}:
                continue
            key = (row["stage"], row["split"], row["domain"])
            out[key] = float(row["nDCG@20"]) * 100.0
    return out


def plot_panel(
    ax,
    data: dict[tuple[str, str, str], float],
    *,
    show_xlabel: bool,
    show_group_labels: bool,
) -> None:
    n_splits = len(SPLITS)
    n_series = len(SERIES)
    x = np.arange(n_splits, dtype=float)
    width = 0.18
    offsets = (np.arange(n_series) - (n_series - 1) / 2.0) * width

    for i, (stage, domain, _label, color, hatch) in enumerate(SERIES):
        vals = [data[(stage, split, domain)] for split, _ in SPLITS]
        bars = ax.bar(
            x + offsets[i],
            vals,
            width=width * 0.92,
            facecolor="white",
            edgecolor=color,
            linewidth=1.2,
            hatch=hatch,
            zorder=3,
        )
        label_color = darker(color, 0.28)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.10,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=label_color,
                fontfamily="serif",
                fontweight="semibold",
                zorder=4,
            )

    ax.set_ylabel("nDCG@20 (%)", fontsize=13)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_xticks(x)
    if show_xlabel:
        ax.set_xticklabels([lab for _, lab in SPLITS], rotation=0, ha="center", fontsize=12)
    else:
        ax.set_xticklabels([])

    ymin = min(data.values()) - 0.8
    ymax = max(data.values()) + 1.6
    ax.set_ylim(ymin, ymax)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.7, color="#bbbbbb", zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    for xpos in (2.5, 4.5):
        ax.axvline(xpos, color="#dddddd", linewidth=1.0, zorder=1)
    if show_group_labels:
        ax.text(1.0, ymax - 0.18, "Journal", ha="center", va="top", fontsize=11, color="#666666")
        ax.text(3.5, ymax - 0.18, "Material", ha="center", va="top", fontsize=11, color="#666666")
        ax.text(5.0, ymax - 0.18, "Temporal", ha="center", va="top", fontsize=11, color="#666666")


def main() -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 13
    plt.rcParams["xtick.labelsize"] = 12
    plt.rcParams["ytick.labelsize"] = 12
    plt.rcParams["legend.fontsize"] = 12

    model_data = {}
    for model in MODELS:
        csv_path = DATA_ROOT / f"eval_{model}" / "id_ood_metrics.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        model_data[model] = load_ndcg20(csv_path)

    # compact panels
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(12.0, 5.5),
        dpi=160,
        sharex=True,
    )

    for i, (ax, model) in enumerate(zip(axes, MODELS)):
        plot_panel(
            ax,
            model_data[model],
            show_xlabel=(model == MODELS[-1]),
            show_group_labels=(i == 0),
        )
        ax.set_title(model, loc="center", fontsize=14, pad=4)

    legend_handles = [
        Patch(
            facecolor="white",
            edgecolor=color,
            linewidth=1.2,
            hatch=hatch,
            label=label,
        )
        for _stage, _domain, label, color, hatch in SERIES
    ]
    fig.legend(
        handles=legend_handles,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        fontsize=12,
        handlelength=1.8,
        columnspacing=1.2,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUT_DIR / f"{STEM}.pdf"
    png = OUT_DIR / f"{STEM}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {pdf}")
    print(f"Wrote {png}")


if __name__ == "__main__":
    main()
