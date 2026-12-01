#!/usr/bin/env python3
"""Gold+ mean mechanism_support (bars) & P(=2) (curve) by rank window=5; one panel per system.

Reads: valid_check/meta/expert_assignments.csv, valid_check/results_item/
Writes figures: results/images/05_expert_evaluation_pos_mech_by_rank_window.{pdf,png}
Writes stats JSON: valid_check/summary_all/pos_mech_by_rank_window_stats.json
"""

from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import Patch

ROOT = str(Path(__file__).resolve().parents[3])
ASSIGN_CSV = os.path.join(ROOT, "valid_check/meta/expert_assignments.csv")
RESULTS_DIR = os.path.join(ROOT, "valid_check/results_item")
OUT_DIR = os.path.join(ROOT, "results/images")
STATS_DIR = os.path.join(ROOT, "valid_check/summary_all")
STEM = "05_expert_evaluation_pos_mech_by_rank_window"

SYSTEMS = [
    ("mech", "MECH-Ranker", "#5B9BD5"),
    ("ctxl", "Contextual AI Reranker", "#5B9BD5"),
    ("bm25", "BM25", "#5B9BD5"),
]
WINDOWS = [(1, 5), (6, 10), (11, 15), (16, 20)]
BAR_COLOR = "#9DC3E6"
BAR_TEXT = "#1F4E79"  # deeper blue for bar value labels
LINE_COLOR = "#C45911"
LINE_TEXT = "#843C0C"  # deeper red/orange for proportion labels


def mech_ranker_label(fontsize: float = 12):
    """MECH-Ranker: M larger; ECH flatter and slightly shorter than M."""
    props = dict(family="serif", color="#222222")
    return HPacker(
        children=[
            TextArea("M", textprops={**props, "size": fontsize * 1.12}),
            TextArea("ECH", textprops={**props, "size": fontsize * 0.90}),
            TextArea("-Ranker", textprops={**props, "size": fontsize}),
        ],
        align="baseline",
        pad=0,
        sep=0,
    )


def load_overlap_ids() -> set:
    ids = set()
    with open(ASSIGN_CSV, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("is_overlap") == "1":
                ids.add(row["pair_id"])
    return ids


def collect_gold_pos_rows(overlap: set) -> List[Dict[str, Any]]:
    """Overlap items with both experts; keep gold+ with dual-expert mean mech."""
    by_key: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for sys_key, _, _ in SYSTEMS:
        for path in sorted(glob.glob(os.path.join(RESULTS_DIR, sys_key, "*.json"))):
            expert = "expert_1" if "expert_1" in os.path.basename(path) else "expert_2"
            blob = json.load(open(path, encoding="utf-8"))
            for ev in blob.get("evaluations", []):
                qid = ev["query_id"]
                if qid not in overlap:
                    continue
                for it in ev.get("item_scores", []):
                    if it.get("mechanism_support") not in (0, 1, 2):
                        continue
                    gold = it.get("gold_label")
                    if gold is not True and gold is not False:
                        continue
                    eid = str(it.get("evidence_id", it["rank"]))
                    by_key[(sys_key, qid, eid)][expert] = {
                        "mech": int(it["mechanism_support"]),
                        "gold": bool(gold),
                        "rank": int(it["rank"]),
                    }

    rows: List[Dict[str, Any]] = []
    for (sys_key, qid, eid), experts in by_key.items():
        if "expert_1" not in experts or "expert_2" not in experts:
            continue
        a, b = experts["expert_1"], experts["expert_2"]
        if a["gold"] != b["gold"] or not a["gold"]:
            continue
        rows.append(
            {
                "system": sys_key,
                "qid": qid,
                "eid": eid,
                "rank": a["rank"],
                "mech_mean": 0.5 * (a["mech"] + b["mech"]),
            }
        )
    return rows


def per_window_stats(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, List[float]]]:
    out: Dict[str, Dict[str, List[float]]] = {}
    for sys_key, _, _ in SYSTEMS:
        means, p2, ns = [], [], []
        sys_rows = [r for r in rows if r["system"] == sys_key]
        for lo, hi in WINDOWS:
            sel = [r["mech_mean"] for r in sys_rows if lo <= r["rank"] <= hi]
            ns.append(float(len(sel)))
            means.append(float(np.mean(sel)) if sel else float("nan"))
            p2.append(float(np.mean([v == 2.0 for v in sel])) if sel else float("nan"))
        out[sys_key] = {"mean": means, "p2": p2, "n": ns}
    return out


def plot(stats: Dict[str, Dict[str, List[float]]], out_prefix: str) -> None:
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2), sharey=False)

    # Shared axis limits for fair comparison
    all_means = [v for s in stats.values() for v in s["mean"] if np.isfinite(v)]
    all_p2 = [v for s in stats.values() for v in s["p2"] if np.isfinite(v)]
    mean_lo = max(0.0, float(np.min(all_means)) - 0.10)
    mean_hi = min(2.05, float(np.max(all_means)) + 0.10)
    p2_lo = max(0.0, float(np.min(all_p2)) - 0.04)
    p2_hi = min(1.0, float(np.max(all_p2)) + 0.08)

    x = np.arange(len(WINDOWS), dtype=float)
    xlabels = [f"{lo}–{hi}" for lo, hi in WINDOWS]
    twin_axes = []
    for ax, (sys_key, title, _) in zip(axes, SYSTEMS):
        means = np.array(stats[sys_key]["mean"], dtype=float)
        p2 = np.array(stats[sys_key]["p2"], dtype=float)

        ax.bar(
            x,
            means,
            width=0.55,
            color=BAR_COLOR,
            edgecolor="white",
            linewidth=0.5,
            alpha=0.9,
            zorder=2,
            label="Mean score",
        )
        # Mean values at bottom of bars (deeper blue)
        for xi, m in zip(x, means):
            if not np.isfinite(m):
                continue
            ax.text(
                xi,
                mean_lo + 0.025 * (mean_hi - mean_lo),
                f"{m:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=BAR_TEXT,
                fontweight="bold",
                zorder=5,
            )
        ax.set_ylim(mean_lo, mean_hi)
        ax.set_xlim(-0.6, len(WINDOWS) - 0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=10)
        ax.set_xlabel("Rank window", fontsize=11)
        if sys_key == "mech":
            ax.set_title("", fontsize=12, pad=6)
            ax.add_artist(
                AnnotationBbox(
                    mech_ranker_label(fontsize=12),
                    (0.5, 1.06),
                    xycoords="axes fraction",
                    box_alignment=(0.5, 0.0),
                    frameon=False,
                    pad=0,
                    annotation_clip=False,
                )
            )
        else:
            ax.set_title(title, fontsize=12, pad=6)
        ax.tick_params(axis="both", labelsize=9)
        ax.grid(True, axis="y", color="#D0D0D0", lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)

        ax2 = ax.twinx()
        twin_axes.append(ax2)
        ax2.plot(
            x,
            p2,
            color=LINE_COLOR,
            lw=2.0,
            marker="o",
            markersize=5.5,
            markerfacecolor="white",
            markeredgewidth=1.4,
            zorder=4,
            label=r"$P(=2)$",
        )
        # Proportion values above the line (deeper red)
        for xi, p in zip(x, p2):
            if not np.isfinite(p):
                continue
            ax2.text(
                xi,
                p + 0.018,
                f"{p:.0%}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=LINE_TEXT,
                fontweight="bold",
                zorder=5,
            )
        ax2.set_ylim(p2_lo, p2_hi)
        ax2.tick_params(axis="y", labelsize=9, colors=LINE_COLOR)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color(LINE_COLOR)

    axes[0].set_ylabel("Mean mechanism support", fontsize=11)
    twin_axes[-1].set_ylabel(r"$P(=2)$", fontsize=11, color=LINE_COLOR)
    for ax2 in twin_axes[:-1]:
        ax2.set_ylabel("")

    legend_handles = [
        Patch(facecolor=BAR_COLOR, edgecolor="white", label="Mean score"),
        Line2D(
            [0],
            [0],
            color=LINE_COLOR,
            lw=2.0,
            marker="o",
            markersize=4,
            markerfacecolor="white",
            label=r"$P(=2)$",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 1.08),
    )

    fig.subplots_adjust(left=0.07, right=0.93, top=0.82, bottom=0.16, wspace=0.28)
    for ext in ("pdf", "png"):
        path = f"{out_prefix}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        print(f"wrote {path}")
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)
    overlap = load_overlap_ids()
    rows = collect_gold_pos_rows(overlap)
    stats = per_window_stats(rows)
    out_prefix = os.path.join(OUT_DIR, STEM)
    plot(stats, out_prefix)

    summary = {
        "n_overlap_queries": len(overlap),
        "window_size": 5,
        "windows": [f"{lo}-{hi}" for lo, hi in WINDOWS],
        "n_gold_pos_items": {
            lab: int(sum(1 for r in rows if r["system"] == key))
            for key, lab, _ in SYSTEMS
        },
        "stats": {
            lab: {
                "n": stats[key]["n"],
                "mean": [round(v, 4) if np.isfinite(v) else None for v in stats[key]["mean"]],
                "p_eq_2": [round(v, 4) if np.isfinite(v) else None for v in stats[key]["p2"]],
            }
            for key, lab, _ in SYSTEMS
        },
        "figure_prefix": out_prefix,
    }
    stats_prefix = os.path.join(STATS_DIR, "pos_mech_by_rank_window")
    with open(f"{stats_prefix}_stats.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
