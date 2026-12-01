#!/usr/bin/env python3
"""Three-panel train vs test dataset statistics (one row).

Panels:
  (a) PSPP link counts — line chart (full link names; only panel with y-label)
  (b) journal counts — line chart
  (c) material subdomain counts — line chart (full names; no Paper/Wood)

Evidence length is reported separately as a table (see README / length TSV).

  python -u pipeline/eval/plot/plot_01_benchmark_dataset_stats_train_test.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data/analysis/01_benchmark_dataset_stats"
TRAIN_DIR = DATA_DIR / "train_step7"
TEST_DIR = DATA_DIR / "test_step7"
OUT_DIR = ROOT / "results/images"
STEM = "01_benchmark_dataset_stats_train_test"
PDF = OUT_DIR / f"{STEM}.pdf"
PNG = OUT_DIR / f"{STEM}.png"
LENGTH_MD = DATA_DIR / "evidence_length_table.md"
LENGTH_TSV = DATA_DIR / "evidence_length_table.tsv"

COLOR_A = "#2b83ba"  # PSPP
COLOR_B = "#1b9e77"  # Journal
COLOR_C = "#f4a582"  # Material

# Unified Times-like serif; tick labels & value labels share FONTSIZE_TICK
# (Times New Roman often missing on Linux; Nimbus Roman is the metric-compatible face)
FONT_FAMILY = "Nimbus Roman"
FONTSIZE_TICK = 11.0
FONTSIZE_AXIS = 20.0
FONTSIZE_TITLE = 20.0
FONTSIZE_LEGEND = 20.0

JOURNAL_SHORT = {
    "Acta_Materialia": "Acta Materialia",
    "Advanced_Materials": "Advanced Materials",
    "Biomaterials": "Biomaterials",
    "Advanced_Functional_Materials": "Adv. Funct. Materials",
    "Materials_Characterization": "Mat. Characterization",
    "Nano_Letters": "Nano Letters",
    "Progress_in_Organic_Coatings": "Prog. Organic Coatings",
    "Advanced_Energy_Materials": "Adv. Energy Materials",
    "Journal_of_Materials_Science_&_Technology": "JMST",
    "Rare_Metals": "Rare Metals",
    "Nature_Materials": "Nature Materials",
    "Advanced_Composites_and_Hybrid_Materials": "Adv. Comp. & Hybrid Mat.",
    "Bioactive_Materials": "Bioactive Materials",
    "Journal_of_Magnesium_and_Alloys": "J. Magnesium & Alloys",
    "Journal_of_Advanced_Ceramics": "J. Advanced Ceramics",
    "Progress_in_Materials_Science": "Prog. Materials Science",
}

MATERIAL_KEEP = [
    "Nanomaterial",
    "Composite Material",
    "Metals and Alloys",
    "Ceramic",
    "Coatings and Thin Films",
    "Polymer",
    "Biomaterial",
]


def load_summary(split_dir: Path) -> dict:
    return json.loads((split_dir / "summary.json").read_text(encoding="utf-8"))


def style_ax(ax, title: str):
    ax.set_title(title, fontsize=FONTSIZE_TITLE, pad=8, fontfamily="serif")
    ax.tick_params(labelsize=FONTSIZE_TICK)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontfamily(FONT_FAMILY)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.7, alpha=0.55, color="#9AA3AD")
    ax.set_axisbelow(True)


def line_handles(color: str) -> List[Line2D]:
    # Train = dashed, Test = solid (per request / reference style)
    kw = dict(color=color, lw=2.0, marker="o", ms=5.0, mfc="white", mew=1.3)
    return [
        Line2D([0], [0], ls="--", label="Train", **kw),
        Line2D([0], [0], ls="-", label="Test", **kw),
    ]


def add_corner_legend(ax, handles: Sequence) -> None:
    leg = ax.legend(
        handles=list(handles),
        loc="upper right",
        frameon=False,
        fontsize=FONTSIZE_LEGEND,
        handlelength=2.6,
        handletextpad=0.55,
        labelspacing=0.40,
        borderaxespad=0.15,
        markerscale=1.15,
        prop={"family": FONT_FAMILY, "size": FONTSIZE_LEGEND},
    )
    return leg


def annotate_points(
    ax,
    x,
    y,
    color: str,
    *,
    dy_sign: float,
    rotation: float = 0.0,
    fontsize: float = FONTSIZE_TICK,
    offset_frac: float = 0.028,
    offset_pts: Tuple[float, float] = (5.0, 7.0),
):
    """dy_sign > 0 → above point (Test); dy_sign < 0 → below point (Train).

    offset_frac: data-coord gap for upright labels (b/d).
    offset_pts: (dx, dy) in points for rotated labels (c); dy flipped for Train.
    """
    dx_pts, dy_pts = offset_pts
    for xi, yi in zip(x, y):
        if rotation:
            if dy_sign > 0:
                xytext = (dx_pts, dy_pts)
                ha, va = "left", "bottom"
            else:
                xytext = (-dx_pts, -dy_pts)
                ha, va = "right", "top"
            ax.annotate(
                f"{int(round(yi))}",
                xy=(xi, yi),
                xytext=xytext,
                textcoords="offset points",
                color=color,
                fontsize=fontsize,
                fontfamily=FONT_FAMILY,
                fontweight="normal",
                ha=ha,
                va=va,
                rotation=rotation,
                rotation_mode="anchor",
                clip_on=False,
            )
        else:
            ymax = max(y) if len(y) else 1.0
            offset = offset_frac * max(ymax, 1.0) * dy_sign
            ax.text(
                xi,
                yi + offset,
                f"{int(round(yi))}",
                color=color,
                fontsize=fontsize,
                fontfamily=FONT_FAMILY,
                fontweight="normal",
                ha="center",
                va="bottom" if dy_sign > 0 else "top",
                clip_on=False,
            )


def dist_counts(summary: dict, key: str) -> Dict[str, int]:
    return {r["name"]: int(r["count"]) for r in summary[key]["items"]}


def panel_count_lines(
    ax,
    train_map: Dict[str, int],
    test_map: Dict[str, int],
    names: Sequence[str],
    labels: Sequence[str],
    title: str,
    *,
    color: str,
    rotate: int = 28,
    value_rotation: float = 0.0,
    offset_frac: float = 0.038,
    offset_pts: Tuple[float, float] = (4.0, 5.5),
    ylabel: str | None = None,
):
    x = np.arange(len(names), dtype=float)
    tr = np.asarray([train_map.get(n, 0) for n in names], dtype=float)
    te = np.asarray([test_map.get(n, 0) for n in names], dtype=float)
    common = dict(color=color, lw=2.0, marker="o", ms=5.0, mfc="white", mew=1.3)
    ax.plot(x, tr, ls="--", **common)  # Train dashed
    ax.plot(x, te, ls="-", **common)  # Test solid
    # Test above, Train below; same font/size as xtick labels
    ann_kw = dict(
        rotation=value_rotation,
        fontsize=FONTSIZE_TICK,
        offset_frac=offset_frac,
        offset_pts=offset_pts,
    )
    annotate_points(ax, x, te, color, dy_sign=1.0, **ann_kw)
    annotate_points(ax, x, tr, color, dy_sign=-1.0, **ann_kw)
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=rotate,
        ha="right",
        fontsize=FONTSIZE_TICK,
        fontfamily=FONT_FAMILY,
    )
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONTSIZE_AXIS, fontfamily=FONT_FAMILY)
    ax.set_xlim(-0.35, len(names) - 0.65)
    y_top = max(tr.max(initial=0), te.max(initial=0))
    # Extra headroom when value labels are rotated
    head = 1.22 if value_rotation else 1.20
    ax.set_ylim(0, y_top * head if y_top > 0 else 1.0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    style_ax(ax, title)
    add_corner_legend(ax, line_handles(color))


def _summary_row(name: str, s: dict, keys: Sequence[str]) -> List[str]:
    cells = []
    for k in keys:
        v = s[k]
        if k == "n":
            cells.append(str(int(v)))
        else:
            cells.append(f"{float(v):.1f}")
    return [name] + cells


def _hist_table(
    lines: List[str],
    train_hist: Dict[str, int],
    test_hist: Dict[str, int],
) -> None:
    lines.append("| bin | Train count | Train % | Test count | Test % |")
    lines.append("|---|---:|---:|---:|---:|")
    tn = sum(train_hist.values()) or 1
    en = sum(test_hist.values()) or 1
    for bin_lab in train_hist:
        tc = int(train_hist[bin_lab])
        ec = int(test_hist.get(bin_lab, 0))
        lines.append(
            f"| {bin_lab} | {tc} | {100 * tc / tn:.2f} | {ec} | {100 * ec / en:.2f} |"
        )


def _pos_hist(values: np.ndarray) -> Dict[str, int]:
    bins = [0, 5, 10, 15, 20, 30, 40, 50, 80, 200]
    labels = [
        "[0, 5)",
        "[5, 10)",
        "[10, 15)",
        "[15, 20)",
        "[20, 30)",
        "[30, 40)",
        "[40, 50)",
        "[50, 80)",
        "[80, +inf)",
    ]
    hist, _ = np.histogram(values, bins=bins)
    return {lab: int(c) for lab, c in zip(labels, hist)}


def write_length_table(train: dict, test: dict) -> None:
    """Evidence-length + positives-per-relation tables (not plotted)."""
    keys = ["n", "mean", "p25", "p50", "p75", "p90", "p95", "p99", "min", "max"]
    lines = [
        "# Evidence length (tokens)",
        "",
        "Qwen3-Reranker-8B tokenizer, `add_special_tokens=False`.",
        "Reported as a table (coarse power-of-two bins are too coarse for a density panel).",
        "",
        "| Split | n | mean | p25 | p50 | p75 | p90 | p95 | p99 | min | max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tsv = ["metric\tsplit\t" + "\t".join(keys)]
    for name, block in [
        ("Train", train["evidence_length_tokens"]),
        ("Test", test["evidence_length_tokens"]),
    ]:
        row = _summary_row(name, block["summary"], keys)
        lines.append("| " + " | ".join(row) + " |")
        tsv.append("evidence_length_tokens\t" + "\t".join(row))

    lines.extend(["", "## Histogram (power-of-two bins)", ""])
    _hist_table(
        lines,
        train["evidence_length_tokens"]["histogram"],
        test["evidence_length_tokens"]["histogram"],
    )

    # Positives per relation (step7 gold positives / query)
    train_pos = np.load(TRAIN_DIR / "n_pos_per_query.npy")
    test_pos = np.load(TEST_DIR / "n_pos_per_query.npy")
    lines.extend(
        [
            "",
            "# Positives per relation",
            "",
            "Number of positive evidences per causal relation (query) in revision step7.",
            "",
            "| Split | n | mean | p25 | p50 | p75 | p90 | p95 | p99 | min | max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, block in [
        ("Train", train["evidences_per_relation"]["positives"]),
        ("Test", test["evidences_per_relation"]["positives"]),
    ]:
        row = _summary_row(name, block["summary"], keys)
        lines.append("| " + " | ".join(row) + " |")
        tsv.append("positives_per_relation\t" + "\t".join(row))

    lines.extend(["", "## Histogram (positives / relation)", ""])
    _hist_table(lines, _pos_hist(train_pos), _pos_hist(test_pos))

    LENGTH_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LENGTH_TSV.write_text("\n".join(tsv) + "\n", encoding="utf-8")


def main() -> None:
    train = load_summary(TRAIN_DIR)
    test = load_summary(TEST_DIR)

    write_length_table(train, test)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [FONT_FAMILY, "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
            "axes.labelsize": FONTSIZE_AXIS,
            "xtick.labelsize": FONTSIZE_TICK,
            "ytick.labelsize": FONTSIZE_TICK,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4), constrained_layout=True)

    pspp_train = dist_counts(train, "pspp_link_distribution")
    pspp_test = dist_counts(test, "pspp_link_distribution")
    pspp_names = [
        n
        for n, _ in sorted(pspp_train.items(), key=lambda kv: -kv[1])
        if n != "Material → Shape Efficiency"
    ]
    panel_count_lines(
        axes[0],
        pspp_train,
        pspp_test,
        pspp_names,
        pspp_names,
        "(a) PSPP link",
        color=COLOR_A,
        rotate=28,
        offset_frac=0.055,
        ylabel="Count",
    )

    journal_train = dist_counts(train, "journal_distribution")
    journal_test = dist_counts(test, "journal_distribution")
    journal_names = [n for n, _ in sorted(journal_train.items(), key=lambda kv: -kv[1])]
    journal_labels = [JOURNAL_SHORT.get(n, n.replace("_", " ")) for n in journal_names]
    panel_count_lines(
        axes[1],
        journal_train,
        journal_test,
        journal_names,
        journal_labels,
        "(b) Journal",
        color=COLOR_B,
        rotate=32,
        value_rotation=30.0,
        offset_pts=(3.5, 4.5),
    )

    mat_train = {
        r["name"]: int(r["count"])
        for r in train["material_subdomain_distribution"]["multi_label"]["items"]
    }
    mat_test = {
        r["name"]: int(r["count"])
        for r in test["material_subdomain_distribution"]["multi_label"]["items"]
    }
    panel_count_lines(
        axes[2],
        mat_train,
        mat_test,
        MATERIAL_KEEP,
        MATERIAL_KEEP,
        "(c) Material subdomain",
        color=COLOR_C,
        rotate=28,
        offset_frac=0.055,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF, bbox_inches="tight", dpi=300)
    fig.savefig(PNG, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {PDF}")
    print(f"Saved {PNG}")
    print(f"Saved {LENGTH_MD}")
    print(f"Saved {LENGTH_TSV}")


if __name__ == "__main__":
    main()
