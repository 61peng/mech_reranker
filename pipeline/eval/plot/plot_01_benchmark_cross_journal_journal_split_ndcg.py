#!/usr/bin/env python3
"""Overlapping horizontal bars: query-level vs journal-level nDCG@20.

Original draft methods / original test (no relabel). Reviewer Q1 leakage/split
control — not leave-one-out OOD (section 04).

Reads: data/analysis/01_benchmark_cross_journal/*/summary.json
Writes: results/images/01_benchmark_cross_journal_journal_split_ndcg.{pdf,png}

Run:
  .venv/bin/python -u pipeline/eval/plot/plot_01_benchmark_cross_journal_journal_split_ndcg.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pymupdf
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[3]
SUMMARY_DIR = ROOT / "data/analysis/01_benchmark_cross_journal"
OUT_DIR = ROOT / "results/images"
STEM = "01_benchmark_cross_journal_journal_split_ndcg"
PDF = OUT_DIR / f"{STEM}.pdf"
PNG = OUT_DIR / f"{STEM}.png"

METRIC = "nDCG@20"
XMIN = 64.0
XMAX = 94.0
XTICKS = (65, 70, 75, 80, 85, 90)

MODELS: Sequence[Tuple[str, str]] = (
    ("0.6B", "test_Qwen3-Reranker-0.6B"),
    ("4B", "test_Qwen3-Reranker-4B"),
    ("8B", "test_Qwen3-Reranker-8B"),
)

SHORT = {
    "Acta_Materialia": "Acta Mater.",
    "Advanced_Materials": "Adv. Mater.",
    "Biomaterials": "Biomaterials",
    "Advanced_Functional_Materials": "Adv. Funct. Mater.",
    "Nano_Letters": "Nano Lett.",
    "Materials_Characterization": "Mater. Charact.",
    "Advanced_Energy_Materials": "Adv. Energy Mater.",
    "Nature_Materials": "Nat. Mater.",
    "Advanced_Composites_and_Hybrid_Materials": "Adv. Compos. Hybrid Mater.",
    "Bioactive_Materials": "Bioact. Mater.",
    "Journal_of_Advanced_Ceramics": "J. Adv. Ceram.",
    "Journal_of_Magnesium_and_Alloys": "J. Magnes. Alloys",
    "Journal_of_Materials_Science_&_Technology": "J. Mater. Sci. Technol.",
    "Progress_in_Materials_Science": "Prog. Mater. Sci.",
    "Progress_in_Organic_Coatings": "Prog. Org. Coat.",
    "Rare_Metals": "Rare Met.",
}

INK = colors.HexColor("#283342")
MUTED = colors.HexColor("#637486")
GRID = colors.HexColor("#D5D5D5")
LIGHT = colors.HexColor("#FBB4AE")
LIGHT_TEXT = colors.HexColor("#F07480")
DARK = colors.HexColor("#EB4A59")
# Match plot_leakage_nn_cdf.py: y ticks 16, x ticks 16, axis title 22, panel title 16 bold.
TICK_SIZE = 16.0
AXIS_TITLE_SIZE = 22.0
PANEL_TITLE_SIZE = 16.0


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


def summary_file(stem: str, infix: str) -> Path:
    return (
        SUMMARY_DIR
        / f"{stem}{infix}_query_link_classifier_gate_best"
        / "summary.json"
    )


def load_groups(stem: str) -> Dict[str, List[dict]]:
    query = json.loads(summary_file(stem, "").read_text(encoding="utf-8"))
    journal = json.loads(summary_file(stem, "_journal_level").read_text(encoding="utf-8"))
    groups = {"in_domain": [], "out_of_domain": []}
    for name, info in journal["per_journal"].items():
        if name not in SHORT:
            raise KeyError(f"missing short name for {name}")
        other = query["per_journal"][name]
        if other["domain"] != info["domain"] or other["n_queries"] != info["n_queries"]:
            raise ValueError(f"{stem} mismatch for {name}")
        qv = other["metrics"][METRIC] * 100
        jv = info["metrics"][METRIC] * 100
        if not (XMIN < min(qv, jv) and max(qv, jv) < XMAX - 3):
            raise ValueError(f"{stem} {name} outside axis: {qv:.2f}, {jv:.2f}")
        groups[info["domain"]].append(
            {
                "name": name,
                "short": SHORT[name],
                "n": info["n_queries"],
                "query": qv,
                "journal": jv,
            }
        )
    n = sum(row["n"] for rows in groups.values() for row in rows)
    if n != 2000 or sum(len(v) for v in groups.values()) != 16:
        raise ValueError(f"{stem}: expected 16 journals / 2000 queries, got n={n}")
    if len(groups["in_domain"]) != 8 or len(groups["out_of_domain"]) != 8:
        raise ValueError(f"{stem}: expected 8/8 domain split")
    return groups


def x_at(value: float, x0: float, x1: float, xmax: float) -> float:
    return x0 + (value - XMIN) / (xmax - XMIN) * (x1 - x0)


def group_stats(rows: Sequence[dict]) -> Dict[str, Tuple[float, float]]:
    """Query-weighted mean and variance of per-journal nDCG@20."""
    total = sum(row["n"] for row in rows)
    stats = {}
    for key in ("query", "journal"):
        mu = sum(row["n"] * row[key] for row in rows) / total
        var = sum(row["n"] * (row[key] - mu) ** 2 for row in rows) / total
        stats[key] = (mu, var)
    return stats


BADGE_SIZE = 12.0
BAR_VALUE_SIZE = 11.0


def stats_badge_box(x1: float, y1: float) -> Tuple[float, float, float, float]:
    line_h = 15.0
    header_h = 14.0
    pad_x, pad_y = 6.0, 5.0
    num_w = pdfmetrics.stringWidth("00.00", FONT, BADGE_SIZE)
    box_w = 12 + num_w + 10 + num_w + 2 * pad_x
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
    stats: Dict[str, Tuple[float, float]],
) -> None:
    """Light-gray translucent card in the top-right, inside the axes."""
    keys = ("query", "journal")
    colors_for = {"query": DARK, "journal": LIGHT}
    line_h = 15.0
    header_h = 14.0
    pad_x, pad_y = 6.0, 5.0
    box_x, box_y, box_w, box_h = stats_badge_box(x1, y1)
    c.setFillColor(colors.Color(1, 1, 1, alpha=0.80))
    c.roundRect(box_x, box_y, box_w, box_h, 2.5, stroke=0, fill=1)

    mean_x = box_x + pad_x + 12
    var_x = box_x + box_w - pad_x
    header_y = box_y + box_h - pad_y - 11.0
    label(c, mean_x, header_y, "mean", size=11, color=colors.HexColor("#666666"))
    label(c, var_x, header_y, "var", size=11, color=colors.HexColor("#666666"), align="right")
    for i, key in enumerate(keys):
        mu, var = stats[key]
        baseline = box_y + box_h - pad_y - header_h - (i + 0.75) * line_h
        c.setFillColor(colors_for[key])
        c.circle(box_x + pad_x + 3.2, baseline + 2.6, 2.8, stroke=0, fill=1)
        label(c, mean_x, baseline, f"{mu:.2f}", size=BADGE_SIZE, color=INK)
        label(c, var_x, baseline, f"{var:.2f}", size=BADGE_SIZE, color=colors.HexColor("#4A4A4A"), align="right")


def draw_panel(
    c: canvas.Canvas,
    *,
    x_name: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    rows: Sequence[dict],
    title: str,
    stats: Dict[str, Tuple[float, float]],
    xmax: float,
    xticks: Sequence[int],
    show_names: bool,
    show_xlabel: bool,
) -> None:
    label(c, (x0 + x1) / 2, y1 + 8, title, size=PANEL_TITLE_SIZE, bold=True, align="center")

    c.setStrokeColor(GRID)
    c.setDash(1.1, 1.6)
    c.setLineWidth(0.55)
    for tick in xticks:
        xx = x_at(tick, x0, x1, xmax)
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
        query_cy = mid - shift
        journal_cy = mid + shift
        xq = x_at(row["query"], x0, x1, xmax)
        xj = x_at(row["journal"], x0, x1, xmax)

        c.setFillColor(DARK)
        c.rect(x0, query_cy - bar_h / 2, xq - x0, bar_h, stroke=0, fill=1)
        c.setFillColor(LIGHT)
        c.rect(x0, journal_cy - bar_h / 2, xj - x0, bar_h, stroke=0, fill=1)

        if not label_hits_badge(xq + 3.0, query_cy - 3.4, badge):
            label(
                c,
                xq + 3.0,
                query_cy - 3.4,
                f"{row['query']:.1f}",
                size=BAR_VALUE_SIZE,
                color=DARK,
            )
        if not label_hits_badge(xj + 3.0, journal_cy - 3.4, badge):
            label(
                c,
                xj + 3.0,
                journal_cy - 3.4,
                f"{row['journal']:.1f}",
                size=BAR_VALUE_SIZE,
                color=LIGHT_TEXT,
            )
        if show_names:
            label(c, x_name, mid - 5.0, row["short"], size=TICK_SIZE, color=INK, align="right")

    draw_stats_badge(c, x1, y1, stats)

    c.setStrokeColor(INK)
    c.setLineWidth(1.0)
    c.line(x0, y0, x1, y0)
    c.line(x0, y0, x0, y1)
    for tick in xticks:
        xx = x_at(tick, x0, x1, xmax)
        c.line(xx, y0, xx, y0 - 5)
        label(c, xx, y0 - 20, str(tick), size=TICK_SIZE, color=INK, align="center")
    if show_xlabel:
        label(c, (x0 + x1) / 2, y0 - 40, "nDCG@20", size=18, color=INK, align="center")


def draw_legend(c: canvas.Canvas, page_w: float, top: float) -> float:
    items = (("Query-level", DARK), ("Journal-level", LIGHT))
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
    panels = []
    order = None
    for title, stem in MODELS:
        groups = load_groups(stem)
        names = [row["name"] for row in groups["in_domain"] + groups["out_of_domain"]]
        if order is None:
            order = names
        elif names != order:
            raise ValueError(f"{stem} journal order differs from 0.6B")
        panels.append({"title": title, "groups": groups})

    sample_names = [row["short"] for row in panels[0]["groups"]["in_domain"]]
    sample_names += [row["short"] for row in panels[0]["groups"]["out_of_domain"]]
    name_w = max(pdfmetrics.stringWidth(name, FONT, TICK_SIZE) for name in sample_names)

    n_rows = 8
    row_h = 36.0
    plot_h = n_rows * row_h
    plot_w = 200.0
    name_gap = 8.0
    col_gap = 22.0
    left = 14.0
    right = 16.0
    page_w = left + name_w + name_gap + 3 * plot_w + 2 * col_gap + right

    legend_top = 10.0
    legend_block = 34.0
    model_title_h = 24.0
    panel_title_h = 26.0
    top_axis_h = 30.0
    bot_axis_h = 48.0
    row_gap = 8.0
    bottom = 8.0
    page_h = (
        legend_top
        + legend_block
        + model_title_h
        + 2 * panel_title_h
        + 2 * plot_h
        + top_axis_h
        + bot_axis_h
        + row_gap
        + bottom
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(PDF), pagesize=(page_w, page_h))
    legend_bottom = draw_legend(c, page_w, page_h - legend_top)

    top_plot_top = legend_bottom - model_title_h - panel_title_h - 2
    splits = (("in_domain", "In-domain"), ("out_of_domain", "Out-of-domain"))
    x_cursor = left
    for col, panel in enumerate(panels):
        show_names = col == 0
        xmax = 85.0 if col == 0 else XMAX
        xticks = (65, 70, 75, 80, 85) if col == 0 else XTICKS
        if show_names:
            x_name = x_cursor + name_w
            x0 = x_name + name_gap
        else:
            x_name = x_cursor
            x0 = x_cursor
        x1 = x0 + plot_w
        for rows in panel["groups"].values():
            hi = max(max(row["query"], row["journal"]) for row in rows)
            if hi >= xmax:
                raise ValueError(f"{panel['title']} value {hi:.2f} exceeds axis {xmax:.0f}")
        label(
            c,
            (x0 + x1) / 2,
            legend_bottom - 20,
            f"({chr(ord('a') + col)}) {panel['title']}",
            size=PANEL_TITLE_SIZE,
            bold=True,
            align="center",
        )
        y1 = top_plot_top
        for s_i, (split, split_title) in enumerate(splits):
            show_xlabel = s_i == 1
            y0 = y1 - plot_h
            draw_panel(
                c,
                x_name=x_name,
                x0=x0,
                x1=x1,
                y0=y0,
                y1=y1,
                rows=panel["groups"][split],
                title=split_title,
                stats=group_stats(panel["groups"][split]),
                xmax=xmax,
                xticks=xticks,
                show_names=show_names,
                show_xlabel=show_xlabel,
            )
            y1 = y0 - (bot_axis_h if show_xlabel else top_axis_h) - row_gap - panel_title_h
        x_cursor = x1 + col_gap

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
