#!/usr/bin/env python3
"""Overlap item scores: dual-expert mean by system (Positive/Negative).

Reads: valid_check/results_item/
Writes figures: results/images/05_expert_evaluation_item_gold_validation_mech.{pdf,png}
Writes stats JSON: valid_check/summary_all/item_gold_validation_mech_stats.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

_REPO = Path(__file__).resolve().parents[3]
_DEFAULT_FIG_PREFIX = str(
    _REPO / "results/images/05_expert_evaluation_item_gold_validation_mech"
)
_DEFAULT_STATS_PREFIX = str(
    _REPO / "valid_check/summary_all/item_gold_validation_mech"
)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

# Deeper fills so points stay readable at moderate alpha
POS_FILL = "#6FBF73"
POS_EDGE = "#2F7D32"
NEG_FILL = "#E89A7A"
NEG_EDGE = "#C45C38"
MU_COLOR = "#222222"

SYSTEMS = [
    ("mech", "MECH-Ranker"),  # rendered via mech_ranker_label
    ("lft", "Qwen3-Reranker+LFT"),
    ("ctxl", "Contextual AI Reranker"),
    ("bm25", "BM25"),
]
# Within each system tick, rank 1→20 spreads across this half-width
RANK_HALF_WIDTH = 0.38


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


def collect_overlap_rows(results_dir: str) -> List[Dict[str, Any]]:
    """Overlap queries × 4 systems × Top-20; y = mean of two experts."""
    # (system, query_id, evidence_id, rank) → expert → fields
    by_key: Dict[Tuple[str, str, str, int], Dict[str, Dict[str, Any]]] = defaultdict(
        dict
    )
    for sys_key, _ in SYSTEMS:
        for path in sorted(glob.glob(os.path.join(results_dir, sys_key, "*.json"))):
            expert = "expert_1" if "expert_1" in os.path.basename(path) else "expert_2"
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            for ev in data.get("evaluations", []):
                qid = ev["query_id"]
                for it in ev.get("item_scores", []):
                    gold = it.get("gold_label")
                    if gold is not True and gold is not False:
                        continue
                    rank = int(it["rank"])
                    eid = str(it.get("evidence_id", rank))
                    by_key[(sys_key, qid, eid, rank)][expert] = {
                        "rel": int(it["relevance"]),
                        "mech": int(it["mechanism_support"]),
                        "positive": bool(gold),
                        "rank": rank,
                    }

    # Only keep queries that are overlap for ALL systems (both experts present)
    # First find queries with both experts on mech, then require all systems
    sys_keys = [k for k, _ in SYSTEMS]
    q_ok = None
    for sys_key in sys_keys:
        qs = set()
        for (sk, qid, eid, rank), experts in by_key.items():
            if sk != sys_key:
                continue
            if "expert_1" in experts and "expert_2" in experts:
                qs.add(qid)
        q_ok = qs if q_ok is None else (q_ok & qs)

    rows: List[Dict[str, Any]] = []
    sys_index = {k: i for i, (k, _) in enumerate(SYSTEMS)}
    for (sys_key, qid, eid, rank), experts in by_key.items():
        if qid not in q_ok:
            continue
        if "expert_1" not in experts or "expert_2" not in experts:
            continue
        a, b = experts["expert_1"], experts["expert_2"]
        if a["positive"] != b["positive"]:
            continue
        rows.append(
            {
                "system": sys_key,
                "system_idx": sys_index[sys_key],
                "query_id": qid,
                "evidence_id": eid,
                "rank": rank,
                "rel": 0.5 * (a["rel"] + b["rel"]),
                "mech": 0.5 * (a["mech"] + b["mech"]),
                "positive": a["positive"],
            }
        )
    return rows


def rank_to_x(system_idx: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    """Map (system, rank) → x; rank 1..20 spreads left→right within the system tick."""
    # rank 1 at left edge, rank 20 at right edge of the system slot
    frac = (ranks.astype(float) - 1.0) / 19.0  # 0..1
    return system_idx.astype(float) + (frac - 0.5) * 2.0 * RANK_HALF_WIDTH


def draw_system_scatter(
    ax,
    system_idx: np.ndarray,
    ranks: np.ndarray,
    scores: np.ndarray,
    positive: np.ndarray,
    ylabel: str,
    title: str,
    rng: np.random.Generator,
) -> None:
    """X = 4 systems; within each, rank 1–20 spreads L→R; color = Pos/Neg."""
    xx_base = rank_to_x(system_idx, ranks)
    legend_done = set()
    for is_pos, fill, edge, label in [
        (True, POS_FILL, POS_EDGE, "Positive"),
        (False, NEG_FILL, NEG_EDGE, "Negative"),
    ]:
        mask = positive == is_pos
        if not mask.any():
            continue
        xx = xx_base[mask] + rng.uniform(-0.012, 0.012, size=int(mask.sum()))
        yy = scores[mask].astype(float) + rng.normal(0, 0.03, size=int(mask.sum()))
        ax.scatter(
            xx,
            yy,
            s=14,
            alpha=0.55,
            c=fill,
            edgecolors=edge,
            linewidths=0.35,
            label=label if label not in legend_done else None,
            rasterized=True,
            zorder=2,
        )
        legend_done.add(label)

    # Per-system: black overall-μ line + green Pos% near y=1.75
    for i, (_, lab) in enumerate(SYSTEMS):
        mask = system_idx == i
        n = int(mask.sum())
        if n == 0:
            continue
        x0 = i - RANK_HALF_WIDTH
        x1 = i + RANK_HALF_WIDTH
        mean_all = float(scores[mask].mean())
        ax.hlines(mean_all, x0, x1, colors=MU_COLOR, linewidths=2.2, zorder=5)
        ax.text(
            i,
            mean_all + 0.08,
            f"μ={mean_all:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=MU_COLOR,
            fontweight="bold",
            zorder=6,
        )
        frac_pos = int((mask & positive).sum()) / n
        ax.text(
            i,
            1.75,
            f"{frac_pos:.0%} Pos",
            ha="center",
            va="center",
            fontsize=8.5,
            color=POS_EDGE,
            fontweight="bold",
            zorder=6,
        )

    for i in range(len(SYSTEMS) - 1):
        ax.axvline(i + 0.5, color="#E8E8E8", lw=0.8, zorder=1)
    for y in (0, 1, 2):
        ax.axhline(y, color="#EEEEEE", lw=0.7, zorder=1)

    # Minor: within-system ranks 1→20; major system names drawn as top-aligned boxes
    ax.set_xticks(list(range(len(SYSTEMS))))
    ax.set_xticklabels([""] * len(SYSTEMS))
    ax.tick_params(axis="x", which="major", pad=2, length=0)
    minor_pos: List[float] = []
    minor_labs: List[str] = []
    for i in range(len(SYSTEMS)):
        for r in range(1, 21):
            minor_pos.append(float(rank_to_x(np.array([i]), np.array([r]))[0]))
            # Label every 5th rank so L→R order is readable without clutter
            minor_labs.append(str(r) if r in (1, 5, 10, 15, 20) else "")
    ax.set_xticks(minor_pos, minor=True)
    ax.set_xticklabels(minor_labs, minor=True)
    ax.tick_params(axis="x", which="minor", labelsize=7, length=2.0, pad=0.5, colors="#666666")

    # All system labels share the same top y so MECH aligns with multi-line names
    # Font sizes match plot_absolute_heatmap.py (system labels=11)
    label_top = -0.055  # axes fraction, tight under rank ticks
    plain_props = dict(family="serif", color="#222222", size=11, multialignment="center")
    for i, (key, lab) in enumerate(SYSTEMS):
        if key == "mech":
            content = mech_ranker_label(fontsize=11)
        elif key == "lft":
            content = TextArea("Qwen3-Reranker\n+LFT", textprops=plain_props)
        elif key == "ctxl":
            content = TextArea("Contextual AI\nReranker", textprops=plain_props)
        else:
            content = TextArea(lab, textprops=plain_props)
        ax.add_artist(
            AnnotationBbox(
                content,
                (i, label_top),
                xycoords=("data", "axes fraction"),
                box_alignment=(0.5, 1.0),  # top-center → tops align
                frameon=False,
                pad=0,
                annotation_clip=False,
            )
        )

    ax.set_xlabel("")
    ax.set_xlim(-0.65, len(SYSTEMS) - 0.35)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_ylim(-0.25, 2.35)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_title(title, fontsize=13)
    leg = ax.legend(
        frameon=True,
        fontsize=8,
        loc="upper right",
        ncol=1,
        fancybox=True,  # rounded rectangle
        edgecolor="none",
        borderpad=0.3,
        labelspacing=0.3,
        handletextpad=0.35,
        markerscale=0.7,
    )
    frame = leg.get_frame()
    frame.set_facecolor("white")
    frame.set_alpha(0.75)
    frame.set_boxstyle("round", pad=0.35, rounding_size=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot(rows: List[Dict[str, Any]], out_prefix: str, stats_prefix: str) -> None:
    system_idx = np.array([r["system_idx"] for r in rows], dtype=int)
    ranks = np.array([r["rank"] for r in rows], dtype=int)
    rel = np.array([r["rel"] for r in rows], dtype=float)
    mech = np.array([r["mech"] for r in rows], dtype=float)
    positive = np.array([r["positive"] for r in rows], dtype=bool)
    n_q = len({r["query_id"] for r in rows})

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["xtick.labelsize"] = 11
    plt.rcParams["ytick.labelsize"] = 11

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), constrained_layout=True)
    rng = np.random.default_rng(42)

    draw_system_scatter(
        axes[0],
        system_idx,
        ranks,
        rel,
        positive,
        ylabel="Expert Score",
        title="Relevance",
        rng=rng,
    )
    draw_system_scatter(
        axes[1],
        system_idx,
        ranks,
        mech,
        positive,
        ylabel="Expert Score",
        title="Mechanism",
        rng=rng,
    )

    for ext in ("pdf", "png"):
        path = f"{out_prefix}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)

    per_sys = {}
    for i, (_, lab) in enumerate(SYSTEMS):
        m = system_idx == i
        per_sys[lab] = {
            "n": int(m.sum()),
            "n_positive": int((m & positive).sum()),
            "mean_rel": round(float(rel[m].mean()), 4) if m.any() else None,
            "mean_mech": round(float(mech[m].mean()), 4) if m.any() else None,
        }

    summary = {
        "n_queries": n_q,
        "n_evidences": len(rows),
        "colors": {"positive": POS_FILL, "negative": NEG_FILL},
        "encoding": {
            "x": "4 systems; within each tick rank 1→20 left to right",
            "y": "mean of expert_1 and expert_2 scores",
            "color": "Positive=green, Negative=coral (deeper fills, alpha=0.55)",
            "mu_lines": "black per-system overall mean",
            "pos_pct": "green text near y=1.75",
        },
        "per_system": per_sys,
        "relevance_by_system": {
            lab: {
                "mean_positive": round(
                    float(rel[(system_idx == i) & positive].mean()), 4
                )
                if ((system_idx == i) & positive).any()
                else None,
                "mean_negative": round(
                    float(rel[(system_idx == i) & ~positive].mean()), 4
                )
                if ((system_idx == i) & ~positive).any()
                else None,
            }
            for i, (_, lab) in enumerate(SYSTEMS)
        },
        "mechanism_by_system": {
            lab: {
                "mean_positive": round(
                    float(mech[(system_idx == i) & positive].mean()), 4
                )
                if ((system_idx == i) & positive).any()
                else None,
                "mean_negative": round(
                    float(mech[(system_idx == i) & ~positive].mean()), 4
                )
                if ((system_idx == i) & ~positive).any()
                else None,
            }
            for i, (_, lab) in enumerate(SYSTEMS)
        },
    }
    os.makedirs(os.path.dirname(stats_prefix) or ".", exist_ok=True)
    with open(f"{stats_prefix}_stats.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results_dir",
        default=str(_REPO / "valid_check/results_item"),
    )
    parser.add_argument("--output_prefix", default=_DEFAULT_FIG_PREFIX)
    parser.add_argument("--stats_prefix", default=_DEFAULT_STATS_PREFIX)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)
    rows = collect_overlap_rows(args.results_dir)
    expected = 40 * 4 * 20
    if len(rows) != expected:
        print(f"warning: expected {expected} evidences, got {len(rows)}")
    if not rows:
        raise SystemExit(f"No overlap rows under {args.results_dir}")
    plot(rows, args.output_prefix, args.stats_prefix)


if __name__ == "__main__":
    main()
