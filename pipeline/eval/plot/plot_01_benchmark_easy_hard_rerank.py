#!/usr/bin/env python3
"""Overlapping horizontal bars: easy vs hard rerank metrics.

Two panels (R-Precision, nDCG@20). Only models present on the easy set.
Easy sits in dark red, hard in light red, and the two bars overlap.

Reads: data/analysis/01_benchmark_easy_hard_rerank/easy_hard_rerank.csv
Writes: results/images/01_benchmark_easy_hard_rerank.{pdf,png}

Run:
  python -u pipeline/eval/analyze/analyze_01_benchmark_easy_hard_rerank.py
  python -u pipeline/eval/plot/plot_01_benchmark_easy_hard_rerank.py
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pymupdf
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = ROOT / "data/analysis/01_benchmark_easy_hard_rerank/easy_hard_rerank.csv"
OUT_DIR = ROOT / "results/images"
STEM = "01_benchmark_easy_hard_rerank"
PDF = OUT_DIR / f"{STEM}.pdf"
PNG = OUT_DIR / f"{STEM}.png"

MODEL_ORDER = (
    "jina-reranker-v3",
    "bge-reranker-v2.5-gemma2-lightweight",
    "zerank-2",
    "ctxl-rerank-v2-instruct-multilingual-6b",
    "Qwen3-Reranker-0.6B",
    "Qwen3-Reranker-4B",
    "Qwen3-Reranker-8B",
)

PANELS = (
    {
        "key": "R-Precision",
        "xlabel": "R-Precision",
        "xmin": 30.0,
        "xmax": 108.0,
        "xticks": (30, 40, 50, 60, 70, 80, 90, 100),
    },
    {
        "key": "nDCG@20",
        "xlabel": "nDCG@20",
        "xmin": 30.0,
        "xmax": 108.0,
        "xticks": (30, 40, 50, 60, 70, 80, 90, 100),
    },
)

INK = colors.HexColor("#283342")
GRID = colors.HexColor("#D5D5D5")
LIGHT = colors.HexColor("#FBB4AE")
LIGHT_TEXT = colors.HexColor("#F07480")
DARK = colors.HexColor("#EB4A59")
TICK_SIZE = 16.0
PANEL_TITLE_SIZE = 16.0

BADGE_SIZE = 12.0
BAR_VALUE_SIZE = 11.0


def register_fonts() -> Tuple[str, str]:
    candidates = [
        (
            Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf"),
            Path("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"),
        ),
        (
            Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"),
        ),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
        ),
    ]
    for reg, bold in candidates:
        if reg.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont("SplitTimes", str(reg)))
            pdfmetrics.registerFont(TTFont("SplitTimesBold", str(bold)))
            return "SplitTimes", "SplitTimesBold"
    return "Times-Roman", "Times-Bold"


FONT, BOLD_FONT = register_fonts()


def label(c, x, y, string, *, size=8, color=INK, bold=False, align="left"):
    c.setFillColor(color)
    c.setFont(BOLD_FONT if bold else FONT, size)
    if align == "center":
        c.drawCentredString(x, y, string)
    elif align == "right":
        c.drawRightString(x, y, string)
    else:
        c.drawString(x, y, string)


def load_rows() -> List[dict]:
    """Easy-set models in paper order, with the matching hard score."""
    if not CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {CSV_PATH}; run analyze_01_benchmark_easy_hard_rerank.py first"
        )
    by_key: Dict[Tuple[str, str], dict] = {}
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            by_key[(row["dataset"], row["model"])] = row
    rows = []
    for model in MODEL_ORDER:
        easy = by_key.get(("easy", model))
        if easy is None:
            raise KeyError(f"easy set is missing {model}")
        hard = by_key.get(("hard", model))
        item = {"model": easy["display"], "easy": {}, "hard": {}}
        for panel in PANELS:
            metric = panel["key"]
            item["easy"][metric] = float(easy[metric])
            item["hard"][metric] = float(hard[metric]) if hard is not None else None
            values = [item["easy"][metric]]
            if item["hard"][metric] is not None:
                values.append(item["hard"][metric])
            lo, hi = min(values), max(values)
            if not (panel["xmin"] < lo and hi < panel["xmax"] - 3):
                raise ValueError(
                    f"{model} {metric}={lo:.2f}/{hi:.2f} outside "
                    f"{panel['xmin']:.0f}-{panel['xmax']:.0f}"
                )
        rows.append(item)
    return rows


def x_at(value: float, x0: float, x1: float, xmin: float, xmax: float) -> float:
    return x0 + (value - xmin) / (xmax - xmin) * (x1 - x0)


def group_stats(rows: Sequence[dict], metric: str) -> Dict[str, float]:
    """Unweighted mean across the plotted models."""
    stats = {}
    for key in ("easy", "hard"):
        vals = [row[key][metric] for row in rows if row[key][metric] is not None]
        stats[key] = sum(vals) / len(vals)
    return stats


def stats_badge_box(x1: float, y1: float) -> Tuple[float, float, float, float]:
    line_h = 15.0
    header_h = 14.0
    pad_x, pad_y = 6.0, 5.0
    num_w = pdfmetrics.stringWidth("00.00", FONT, BADGE_SIZE)
    box_w = 12 + num_w + 2 * pad_x
    box_h = header_h + 2 * line_h + 2 * pad_y
    return (x1 - box_w - 3.0, y1 - box_h - 3.0, box_w, box_h)


def label_hits_badge(text_x: float, text_y: float, box: Tuple[float, float, float, float]) -> bool:
    bx, by, bw, bh = box
    text_w = 32.0
    text_h = 11.0
    if text_x + text_w < bx or text_x > bx + bw:
        return False
    if text_y + text_h < by or text_y > by + bh:
        return False
    return True


def draw_stats_badge(
    c: canvas.Canvas,
    x1: float,
    y1: float,
    stats: Dict[str, float],
) -> None:
    """Light-gray translucent card in the top-right, inside the axes."""
    keys = ("easy", "hard")
    colors_for = {"easy": DARK, "hard": LIGHT}
    line_h = 15.0
    header_h = 14.0
    pad_x, pad_y = 6.0, 5.0
    box_x, box_y, box_w, box_h = stats_badge_box(x1, y1)
    c.setFillColor(colors.Color(1, 1, 1, alpha=0.80))
    c.roundRect(box_x, box_y, box_w, box_h, 2.5, stroke=0, fill=1)

    mean_x = box_x + pad_x + 12
    header_y = box_y + box_h - pad_y - 11.0
    label(c, mean_x, header_y, "mean", size=11, color=colors.HexColor("#666666"))
    for i, key in enumerate(keys):
        baseline = box_y + box_h - pad_y - header_h - (i + 0.75) * line_h
        c.setFillColor(colors_for[key])
        c.circle(box_x + pad_x + 3.2, baseline + 2.6, 2.8, stroke=0, fill=1)
        label(c, mean_x, baseline, f"{stats[key]:.2f}", size=BADGE_SIZE, color=INK)


def draw_panel(
    c: canvas.Canvas,
    *,
    x_name: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    rows: Sequence[dict],
    metric: str,
    xlabel: str,
    stats: Dict[str, float],
    xmin: float,
    xmax: float,
    xticks: Sequence[int],
    show_names: bool,
) -> None:
    c.setStrokeColor(GRID)
    c.setDash(1.1, 1.6)
    c.setLineWidth(0.55)
    for tick in xticks:
        xx = x_at(tick, x0, x1, xmin, xmax)
        c.line(xx, y0, xx, y1)
    c.setDash()

    n = len(rows)
    span = y1 - y0
    row_h = span / n
    bar_h = row_h * 0.40
    shift = row_h * 0.16
    badge = stats_badge_box(x1, y1)
    for i, row in enumerate(rows):
        mid = y1 - (i + 0.5) * row_h
        easy_cy = mid - shift
        hard_cy = mid + shift
        easy_v = row["easy"][metric]
        hard_v: Optional[float] = row["hard"][metric]
        xe = x_at(easy_v, x0, x1, xmin, xmax)

        c.setFillColor(DARK)
        c.rect(x0, easy_cy - bar_h / 2, xe - x0, bar_h, stroke=0, fill=1)
        if hard_v is not None:
            xh = x_at(hard_v, x0, x1, xmin, xmax)
            c.setFillColor(LIGHT)
            c.rect(x0, hard_cy - bar_h / 2, xh - x0, bar_h, stroke=0, fill=1)
            if not label_hits_badge(xh + 3.0, hard_cy - 3.4, badge):
                label(
                    c,
                    xh + 3.0,
                    hard_cy - 3.4,
                    f"{hard_v:.1f}",
                    size=BAR_VALUE_SIZE,
                    color=LIGHT_TEXT,
                )
        if not label_hits_badge(xe + 3.0, easy_cy - 3.4, badge):
            label(
                c,
                xe + 3.0,
                easy_cy - 3.4,
                f"{easy_v:.1f}",
                size=BAR_VALUE_SIZE,
                color=DARK,
            )
        if show_names:
            label(c, x_name, mid - 5.0, row["model"], size=TICK_SIZE, color=INK, align="right")

    draw_stats_badge(c, x1, y1, stats)

    c.setStrokeColor(INK)
    c.setLineWidth(1.0)
    c.line(x0, y0, x1, y0)
    c.line(x0, y0, x0, y1)
    for tick in xticks:
        xx = x_at(tick, x0, x1, xmin, xmax)
        c.line(xx, y0, xx, y0 - 5)
        label(c, xx, y0 - 20, str(tick), size=TICK_SIZE, color=INK, align="center")
    label(c, (x0 + x1) / 2, y0 - 40, xlabel, size=18, color=INK, align="center")


def draw_legend(c: canvas.Canvas, page_w: float, top: float) -> float:
    items = (("Easy", DARK), ("Hard", LIGHT))
    swatch_w, swatch_h = 18.0, 12.0
    gap = 18.0
    pad_x, pad_y = 9.0, 7.0
    text_size = 16
    widths = []
    for text, _color in items:
        widths.append(swatch_w + 6 + pdfmetrics.stringWidth(text, FONT, text_size))
    inner_w = sum(widths) + gap * (len(items) - 1)
    box_w = inner_w + 2 * pad_x
    box_h = swatch_h + 2 * pad_y
    box_x = (page_w - box_w) / 2
    box_y = top - box_h
    c.setStrokeColor(colors.HexColor("#B5B5B5"))
    c.setFillColor(colors.white)
    c.setLineWidth(0.8)
    c.roundRect(box_x, box_y, box_w, box_h, 3.5, stroke=1, fill=1)
    x = box_x + pad_x
    swatch_y = box_y + pad_y
    for (text, color), width in zip(items, widths):
        c.setFillColor(color)
        c.rect(x, swatch_y, swatch_w, swatch_h, stroke=0, fill=1)
        label(c, x + swatch_w + 6, swatch_y + 1.4, text, size=text_size, color=INK)
        x += width + gap
    return box_y


def main() -> None:
    rows = load_rows()
    name_w = max(pdfmetrics.stringWidth(row["model"], FONT, TICK_SIZE) for row in rows)

    n_rows = len(rows)
    row_h = 36.0
    plot_h = n_rows * row_h
    plot_w = 200.0
    name_gap = 8.0
    col_gap = 22.0
    left = 14.0
    right = 16.0
    page_w = left + name_w + name_gap + 2 * plot_w + col_gap + right

    legend_top = 10.0
    legend_block = 34.0
    bot_axis_h = 48.0
    bottom = 8.0
    page_h = legend_top + legend_block + 8.0 + plot_h + bot_axis_h + bottom

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(PDF), pagesize=(page_w, page_h))
    legend_bottom = draw_legend(c, page_w, page_h - legend_top)
    y1 = legend_bottom - 8.0
    y0 = y1 - plot_h

    x_name = left + name_w
    x0 = x_name + name_gap
    for panel in PANELS:
        x1 = x0 + plot_w
        draw_panel(
            c,
            x_name=x_name,
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            rows=rows,
            metric=panel["key"],
            xlabel=panel["xlabel"],
            stats=group_stats(rows, panel["key"]),
            xmin=panel["xmin"],
            xmax=panel["xmax"],
            xticks=panel["xticks"],
            show_names=panel["key"] == "R-Precision",
        )
        x0 = x1 + col_gap

    c.showPage()
    c.save()

    document = pymupdf.open(PDF)
    pix = document[0].get_pixmap(matrix=pymupdf.Matrix(220 / 72, 220 / 72), alpha=False)
    pix.save(str(PNG))
    document.close()
    print(f"Saved {PDF}")
    print(f"Saved {PNG}")


if __name__ == "__main__":
    main()
