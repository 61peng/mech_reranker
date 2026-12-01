#!/usr/bin/env python3
"""Broken-axis scatter: reranking time / query vs nDCG@20.

Reads: data/analysis/03_end_to_end_reranker_time_ndcg/reranker_time_ndcg.json
Writes: results/images/03_end_to_end_reranker_time_ndcg.{pdf,png}

Run:
  .venv/bin/python -u pipeline/eval/plot/plot_03_end_to_end_reranker_time_ndcg.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

_REPO = Path(__file__).resolve().parents[3]
DATA_JSON = _REPO / "data/analysis/03_end_to_end_reranker_time_ndcg/reranker_time_ndcg.json"
OUT_DIR = _REPO / "results/images"
OUT_PDF = OUT_DIR / "03_end_to_end_reranker_time_ndcg.pdf"
OUT_PNG = OUT_DIR / "03_end_to_end_reranker_time_ndcg.png"

STYLE_BY_MODEL = {
    "monot5-base-msmarco": ("h", "#7fc97f"),
    "RankT5-base": ("v", "#fdc086"),
    "jina-reranker-v3": ("o", "#ff99cc"),
    "zerank-2": ("p", "#ffb347"),
    "ctxl-rerank-v2-instruct-multilingual-6b": ("D", "#beaed4"),
    "Matroyshka-ReRanker-passage_quality_cr1_clnone_cut4to32_score32": ("s", "#666666"),
    "rankllama-v1-7b-lora-passage": ("<", "#a6cee3"),
    "bge-reranker-v2.5-gemma2-lightweight": (">", "#386cb0"),
    "ERank-14B_direct": ("^", "#e377c2"),
    "Qwen3-Reranker-0.6B": ("X", "#66c2a5"),
    "Qwen3-Reranker-4B": ("P", "#e78ac3"),
    "Qwen3-Reranker-8B": ("8", "#bf5b17"),
}
# Break just after the main cluster (~3s); slow models on the right panel.
XBREAK = (3.0, 25.0)


def parse_tqdm_sec_per_query(path: Path) -> Optional[float]:
    """Last tqdm rate on a completed 2000/2000 bar → seconds / query."""
    text = path.read_bytes().decode("utf-8", "replace")
    frames = re.split(r"[\r\n]+", text)
    last = None
    for fr in frames:
        if not re.search(r"\d+%\|", fr):
            continue
        m = re.search(r"([0-9]*\.?[0-9]+)(s/it|it/s)", fr)
        if not m:
            continue
        val = float(m.group(1))
        unit = m.group(2)
        sec = val if unit == "s/it" else (1.0 / val if val > 0 else None)
        prog = re.search(r"(\d+)/(\d+)", fr)
        done = int(prog.group(1)) if prog else None
        total = int(prog.group(2)) if prog else None
        last = (sec, done, total)
    if last is None or last[0] is None:
        return None
    return float(last[0])


def parse_rank_eval_sec_per_query(path: Path, step: int, n_queries: int = 2000) -> float:
    text = path.read_text(encoding="utf-8", errors="replace")
    pat = rf"\[rank-eval\] step={step} n_queries={n_queries} seconds=([0-9.]+)"
    matches = re.findall(pat, text)
    if not matches:
        raise RuntimeError(f"no rank-eval seconds for step={step} in {path}")
    return float(matches[-1]) / float(n_queries)


def load_csv_metrics(path: Path) -> Dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["model"]] = row
    return out


def collect_points() -> Tuple[List[dict], List[dict]]:
    metrics = load_csv_metrics(CSV_PATH)
    baselines: List[dict] = []
    for log_name, model_key in LOG_TO_MODEL.items():
        log_path = LOG_DIR / log_name
        if model_key not in metrics:
            print(f"[skip] {model_key}: not in CSV")
            continue
        if not log_path.is_file():
            print(f"[skip] {model_key}: missing log {log_path}")
            continue
        sec = parse_tqdm_sec_per_query(log_path)
        if sec is None:
            print(f"[skip] {model_key}: no tqdm rate in {log_path.name}")
            continue
        row = metrics[model_key]
        baselines.append(
            {
                "model": model_key,
                "display": DISPLAY_NAME.get(model_key, row["display"]),
                "method": row["method"],
                "size": row.get("size") or "",
                "time_s": round(sec, 4),
                "ndcg20": float(row["nDCG@20_point"]),
                "log": str(log_path),
            }
        )

    ours: List[dict] = []
    ours_rows = [r for r in metrics.values() if r["method"] == "ours"]
    # keep CSV order 0.6 / 4 / 8
    ours_rows = sorted(
        ours_rows,
        key=lambda r: {"0.6B": 0, "4B": 1, "8B": 2}.get(r.get("size") or "", 9),
    )
    for (label, log_path, step), row in zip(OURS_TIME_LOGS, ours_rows):
        sec = parse_rank_eval_sec_per_query(log_path, step=step)
        ours.append(
            {
                "model": row["model"],
                "display": row["display"],
                "label": label,
                "method": "ours",
                "size": row.get("size") or label,
                "time_s": round(sec, 4),
                "ndcg20": float(row["nDCG@20_point"]),
                "log": str(log_path),
            }
        )
    return baselines, ours


def plot(baselines: List[dict], ours: List[dict], out_pdf: Path, out_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif", "serif"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    baselines_sorted = sorted(baselines, key=lambda r: r["time_s"])
    all_x = [r["time_s"] for r in baselines_sorted] + [r["time_s"] for r in ours]
    use_break = max(all_x) > XBREAK[1]

    # Plot starts lower; after measuring the legend we raise its top so the
    # main axes grow into the freed top margin (legend style unchanged).
    fig = plt.figure(figsize=(9.2, 5.55))
    if use_break:
        gs = GridSpec(
            1,
            2,
            figure=fig,
            width_ratios=[3.4, 1.05],
            wspace=0.05,
            left=0.11,
            right=0.97,
            top=0.70,
            bottom=0.085,
        )
        ax_l = fig.add_subplot(gs[0, 0])
        ax_r = fig.add_subplot(gs[0, 1], sharey=ax_l)
        axes = (ax_l, ax_r)
    else:
        gs = GridSpec(1, 1, figure=fig, left=0.11, right=0.97, top=0.70, bottom=0.085)
        ax_l = fig.add_subplot(gs[0, 0])
        axes = (ax_l,)

    legend_labels: List[str] = []

    def draw_on(ax, collect_legend: bool) -> None:
        for row in baselines_sorted:
            marker, color = STYLE_BY_MODEL.get(row["model"], ("o", "#888888"))
            ax.scatter(
                row["time_s"],
                row["ndcg20"],
                marker=marker,
                color=color,
                edgecolors="gray",
                s=170,
                alpha=0.95,
                zorder=2,
            )
            if collect_legend:
                legend_labels.append(row["display"])

        xs = [r["time_s"] for r in ours]
        ys = [r["ndcg20"] for r in ours]
        ax.plot(xs, ys, linestyle="--", color="gray", linewidth=1.5, zorder=1)
        ax.scatter(
            xs,
            ys,
            marker="*",
            s=420,
            edgecolors="#cc0000",
            facecolors="#ff6666",
            linewidth=1.5,
            zorder=3,
        )
        if collect_legend:
            legend_labels.append("MECH-Ranker (Ours)")
        if ax is axes[0]:
            for row in ours:
                ax.annotate(
                    row["label"],
                    (row["time_s"], row["ndcg20"]),
                    textcoords="offset points",
                    xytext=(12, -12),
                    ha="left",
                    fontsize=11,
                    fontweight="bold",
                    color="#cc0000",
                    zorder=4,
                )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.tick_params(axis="both", which="major", labelsize=12)

    for i, ax in enumerate(axes):
        draw_on(ax, collect_legend=(i == 0))

    if use_break:
        ax_l.set_xlim(0.0, XBREAK[0])
        ax_r.set_xlim(XBREAK[1], max(all_x) * 1.06)
        ax_l.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        ax_r.set_xticks([30, 40] if max(all_x) < 45 else [30, 40, 50])
        ax_l.spines["right"].set_visible(False)
        ax_r.spines["left"].set_visible(False)
        ax_r.tick_params(axis="y", which="both", left=False, labelleft=False)
        d = 0.015
        kwargs = dict(transform=ax_l.transAxes, color="k", clip_on=False, linewidth=1.0)
        ax_l.plot((1 - d, 1 + d), (-d, +d), **kwargs)
        ax_l.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)
        kwargs.update(transform=ax_r.transAxes)
        ax_r.plot((-d, +d), (-d, +d), **kwargs)
        ax_r.plot((-d, +d), (1 - d, 1 + d), **kwargs)
        ax_l.set_ylabel("nDCG@20", fontsize=17)
        # x-label placed after final axes layout (see below) so it cannot
        # overlap ticks or get clipped by a bad figure-fraction y.
    else:
        ax_l.set_ylabel("nDCG@20", fontsize=17)

    assert legend_labels[-1].startswith("MECH"), legend_labels[-1]
    baseline_l = legend_labels[:-1]
    # Placeholder; replaced with fake small-caps overlay after layout.
    ours_l = "MECH-Ranker (Ours)"
    baseline_proxies = []
    for row in baselines_sorted:
        marker, color = STYLE_BY_MODEL.get(row["model"], ("o", "#888888"))
        baseline_proxies.append(
            Line2D(
                [],
                [],
                linestyle="None",
                marker=marker,
                markersize=12.5,
                markerfacecolor=color,
                markeredgecolor="gray",
                markeredgewidth=0.8,
            )
        )
    ours_proxy = Line2D(
        [],
        [],
        linestyle="None",
        marker="*",
        markersize=18,
        markeredgecolor="#cc0000",
        markerfacecolor="#ff6666",
        markeredgewidth=1.3,
    )
    # Matplotlib packs legends column-major. Build a 4×4 visual grid
    # (rows 0–2: 12 baselines; row 3: [pad, MECH, pad, pad]), then flatten
    # column-major so the on-screen layout matches.
    pad = Line2D([], [], linestyle="None", marker="None", color="none", alpha=0.0)
    zw = "\u200b"
    nrows, ncols = 4, 4
    grid: List[List[Tuple[object, str]]] = [[(pad, zw)] * ncols for _ in range(nrows)]
    for i, (h, lab) in enumerate(zip(baseline_proxies, baseline_l)):
        r, c = divmod(i, ncols)
        grid[r][c] = (h, lab)
    grid[3][0] = (ours_proxy, ours_l)  # MECH alone on last row (left-aligned)
    handles_4x4 = [grid[r][c][0] for c in range(ncols) for r in range(nrows)]
    labels_4x4 = [grid[r][c][1] for c in range(ncols) for r in range(nrows)]

    fig.canvas.draw()
    pos_l = axes[0].get_position()
    pos_r = axes[-1].get_position()
    # Legend keeps the previous wider span; plot is slightly narrower below it.
    leg_left, leg_right = 0.10, 0.98
    leg_width = leg_right - leg_left
    # Same legend style as before. 4-tuple bbox is (x0, y0, w, h) with y0=bottom;
    # put the box under the figure top so loc="upper left" pins the legend there.
    leg_top = 0.992
    leg_box_h = 0.28
    leg = fig.legend(
        handles_4x4,
        labels_4x4,
        loc="upper left",
        bbox_to_anchor=(leg_left, leg_top - leg_box_h, leg_width, leg_box_h),
        bbox_transform=fig.transFigure,
        mode="expand",
        ncol=ncols,
        frameon=True,
        fontsize=11,
        borderpad=0.45,
        columnspacing=1.0,
        handletextpad=0.4,
        labelspacing=0.72,
        handlelength=1.5,
        framealpha=1.0,
        edgecolor="0.45",
    )
    fig.canvas.draw()
    leg_bb = leg.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted()
    )
    # Leave enough bottom room for tick labels + a snug x-label (not clipped).
    gap = 0.035  # tiny extra space under legend (= plot top moves down a bit)
    new_top = leg_bb.y0 - gap
    new_bottom = 0.125
    # Slightly narrower than the legend, centered under it.
    inset = 0.012
    plot_left = leg_left + inset
    plot_right = leg_right - inset
    plot_width = plot_right - plot_left
    plot_h = new_top - new_bottom
    if len(axes) == 1:
        axes[0].set_position([plot_left, new_bottom, plot_width, plot_h])
    else:
        # Match GridSpec width_ratios [3.4, 1.05] and a small inter-panel gap.
        wr = (3.4, 1.05)
        gap_x = 0.012
        usable = plot_width - gap_x
        left_w = usable * wr[0] / sum(wr)
        right_w = usable * wr[1] / sum(wr)
        axes[0].set_position([plot_left, new_bottom, left_w, plot_h])
        axes[1].set_position([plot_left + left_w + gap_x, new_bottom, right_w, plot_h])

    # X-label: fixed offset below axes spine. Tick labels hang ~0.04 below the
    # spine; put the label top ~0.025 under that → clear, not distant, not clipped.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    # Spine at new_bottom; ticks ~0.04 below; keep a clear ~0.03 gap under ticks.
    xlabel_y = new_bottom - 0.072
    fig.text(
        0.5 * (plot_left + plot_right),
        xlabel_y,
        "Reranking Time (s)",
        fontsize=17,
        fontfamily="serif",
        ha="center",
        va="top",
        transform=fig.transFigure,
        clip_on=False,
    )

    # Fake small-caps Mech (M + smaller ECH), same as plot_ablation_bars.py.
    fontsize_leg = 11
    for txt in leg.get_texts():
        if txt.get_text() != "MECH-Ranker (Ours)":
            continue
        bb = txt.get_window_extent(renderer)
        fx, fy = inv.transform((bb.x0, 0.5 * (bb.y0 + bb.y1)))
        txt.set_text("")  # keep slot; overlay draws the styled label
        props = dict(family="serif", color="#222222")
        mech_box = HPacker(
            children=[
                TextArea("M", textprops={**props, "size": fontsize_leg}),
                TextArea("ECH", textprops={**props, "size": fontsize_leg * 0.62}),
                TextArea("-Ranker (Ours)", textprops={**props, "size": fontsize_leg}),
            ],
            align="baseline",
            pad=0,
            sep=0,
        )
        fig.add_artist(
            AnnotationBbox(
                mech_box,
                (fx, fy),
                xycoords="figure fraction",
                box_alignment=(0.0, 0.5),
                frameon=False,
                pad=0,
                annotation_clip=False,
                zorder=10,
            )
        )
        break

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    # Avoid bbox_inches="tight" — it re-expands the legend beyond the plot width.
    fig.savefig(out_pdf, dpi=600, pad_inches=0.08)
    fig.savefig(out_png, dpi=300, pad_inches=0.08)
    plt.close(fig)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")


def main() -> None:
    if not DATA_JSON.is_file():
        raise FileNotFoundError(
            f"Missing {DATA_JSON}; run analyze_03_end_to_end_reranker_time_ndcg.py first"
        )
    payload = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    baselines = payload["baselines"]
    ours = payload["ours"]
    if not baselines or not ours:
        raise RuntimeError(f"Need baselines and ours; got {len(baselines)} / {len(ours)}")
    plot(baselines, ours, OUT_PDF, OUT_PNG)


if __name__ == "__main__":
    main()
