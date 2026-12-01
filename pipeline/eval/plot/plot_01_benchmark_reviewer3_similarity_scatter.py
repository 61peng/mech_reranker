#!/usr/bin/env python3
"""Plot evidence-level similarity against query index using model labels.

Run:
  python -u pipeline/eval/plot/plot_01_benchmark_reviewer3_similarity_scatter.py

The raw labels are Gemma and Qwen predictions. This script does not relabel
them as expert judgments. It creates one vector PDF and one 300 dpi preview.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pymupdf
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[3]
# Stratified 100-query sample; evidences already restricted to sorted top-200.
INPUT = ROOT / "data/analysis/01_benchmark_reviewer3_similarity/evidence_detail.jsonl"
OUT_DIR = ROOT / "results/images"
STEM = "01_benchmark_reviewer3_similarity_scatter"
PDF = OUT_DIR / f"{STEM}.pdf"
PNG = OUT_DIR / f"{STEM}.png"
SIM_MIN = 0.75  # match panel (a) x-axis; drop lower-sim points from the scatter

INK = colors.HexColor("#283342")
MUTED = colors.HexColor("#637486")
GRID = colors.HexColor("#DCE3EA")
NEGATIVE = colors.HexColor("#BFC8D2")
POSITIVE = colors.HexColor("#CB5947")
THRESHOLD = colors.HexColor("#B65A3A")
SHADE = colors.HexColor("#FAECE7")
ZOOM_FRAME = colors.HexColor("#386F96")


def register_fonts():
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
            pdfmetrics.registerFont(TTFont("ScatterTimes", str(reg)))
            pdfmetrics.registerFont(TTFont("ScatterTimesBold", str(bold)))
            return "ScatterTimes", "ScatterTimesBold"
    return "Times-Roman", "Times-Bold"


FONT, BOLD_FONT = register_fonts()


def label(c, x, y, string, *, size=9, color=INK, bold=False, align="left"):
    c.setFillColor(color)
    c.setFont(BOLD_FONT if bold else FONT, size)
    if align == "center":
        c.drawCentredString(x, y, string)
    elif align == "right":
        c.drawRightString(x, y, string)
    else:
        c.drawString(x, y, string)


def load():
    raw = [json.loads(row) for row in INPUT.read_text(encoding="utf-8").splitlines()]
    # Positive = both models Support (uncertain/null already mapped to not_supports
    # in evidence_detail via gemma_supports / qwen_supports / both_supports).
    records = [
        r
        for r in raw
        if r.get("max_pos_similarity") is not None
        and float(r["max_pos_similarity"]) >= SIM_MIN
    ]
    query_journals = {r["pair_id"]: r["journal"] for r in records}
    queries = sorted(query_journals, key=lambda q: (query_journals[q], q))
    q_index = {q: i + 1 for i, q in enumerate(queries)}
    assert len(queries) == 100
    assert len(set(query_journals.values())) == 16
    assert len(records) == len({(r["pair_id"], r["evidence_id"]) for r in records})
    rng = random.Random(20261010)
    points = {"negative": [], "positive": []}
    for r in records:
        sim = float(r["max_pos_similarity"])
        assert SIM_MIN <= sim <= 1.00001
        sim = min(sim, 1.0)  # numerical overshoot
        gemma = int(r["gemma_supports"])
        qwen = int(r["qwen_supports"])
        both = int(r["both_supports"])
        assert gemma in (0, 1) and qwen in (0, 1) and both == gemma * qwen
        category = "positive" if both else "negative"
        points[category].append((sim, q_index[r["pair_id"]] + rng.uniform(-0.32, 0.32)))
    assert sum(map(len, points.values())) == len(records)
    return points, len(queries), len(set(query_journals.values()))


def draw_legend(c, x, y):
    w, h = 139, 23
    c.setFillColor(colors.white)
    c.setStrokeColor(colors.HexColor("#C9D2DC"))
    c.setLineWidth(0.55)
    c.roundRect(x, y, w, h, 2.5, stroke=1, fill=1)
    entries = [("Negative", NEGATIVE, 13), ("Positive", POSITIVE, 83)]
    for name, color, dx in entries:
        c.setFillColor(color)
        c.circle(x + dx, y + 11.5, 2.8, stroke=0, fill=1)
        label(c, x + dx + 8, y + 8.4, name, size=8.2)


def panel(c, *, x0, x1, y0, y1, xmin, xmax, xticks, show_y):
    xmap = lambda value: x0 + (x1 - x0) * (value - xmin) / (xmax - xmin)
    ymap = lambda value: y0 + (y1 - y0) * (value - 0.5) / 100
    c.setFillColor(SHADE)
    c.rect(xmap(0.99), y0, x1 - xmap(0.99), y1 - y0, stroke=0, fill=1)
    c.setStrokeColor(GRID)
    c.setLineWidth(0.55)
    c.setDash(2, 2)
    for q in [1, 25, 50, 75, 100]:
        yy = ymap(q)
        c.line(x0, yy, x1, yy)
        if show_y:
            if x0 < 100:
                label(c, x0 - 5, yy - 3, str(q), size=7.9, color=MUTED, align="right")
            else:
                label(c, x1 + 5, yy - 3, str(q), size=7.9, color=MUTED)
    for tick in xticks:
        xx = xmap(tick)
        c.line(xx, y0, xx, y1)
    c.setDash()
    c.setStrokeColor(INK)
    c.setLineWidth(0.7)
    c.line(x0, y0, x1, y0)
    c.line(x0, y0, x0, y1)
    if show_y and x0 < 100:
        c.saveState()
        # Sit just left of the y-tick numbers (ticks at ~x0-5).
        c.translate(x0 - 24, (y0 + y1) / 2)
        c.rotate(90)
        label(c, 0, 0, "Query index", size=9.1, align="center")
        c.restoreState()
    for tick in xticks:
        xx = xmap(tick)
        c.setStrokeColor(INK)
        c.line(xx, y0, xx, y0 - 3)
        label(c, xx, y0 - 11, f"{tick:.2f}", size=8.1, align="center")
    c.setStrokeColor(THRESHOLD)
    c.setLineWidth(1.2)
    c.setDash(3, 2)
    xx = xmap(0.99)
    c.line(xx, y0, xx, y1)
    c.setDash()
    return xmap, ymap


def draw_points(c, points, xmap, ymap, xmin, xmax):
    zoom = xmin >= 0.97
    c.saveState()
    plot_clip = c.beginPath()
    plot_clip.rect(xmap(xmin), ymap(0.5),
                   xmap(xmax) - xmap(xmin), ymap(100.5) - ymap(0.5))
    c.clipPath(plot_clip, stroke=0, fill=0)
    styles = [
        ("negative", NEGATIVE, 0.87 if zoom else 0.47),
        ("positive", POSITIVE, 1.40 if zoom else 0.87),
    ]
    for name, color, radius in styles:
        c.setFillColor(color)
        for similarity, q_index in points[name]:
            if xmin <= similarity <= xmax:
                xx, yy = xmap(similarity), ymap(q_index)
                c.circle(xx, yy, radius, fill=1, stroke=0)
    c.restoreState()


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(f"Missing input: {INPUT}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    points, queries, journals = load()
    n_both = len(points["positive"])
    n_all = sum(len(group) for group in points.values())
    selected = [p for group in points.values() for p in group if p[0] >= 0.99]
    selected_both = [p for p in points["positive"] if p[0] >= 0.99]
    below_both = n_both - len(selected_both)
    below_all = n_all - len(selected)

    # Tight page crop: keep panel geometry, cut outer whitespace.
    ax0, ax1 = 34, 328          # panel (a)
    bx0, bx1 = 368, 508         # panel (b), same width 140
    left_y0, left_y1 = 36, 188  # panel (a) vertical
    right_y0, right_y1 = 28, 196
    width = bx1 + 22            # room for right-side y ticks
    height = right_y1 + 22      # room for (b) title / ≥0.99 bar
    c = canvas.Canvas(str(PDF), pagesize=(width, height), pageCompression=1)
    c.setTitle("Evidence similarity and support judgments across 100 queries")
    c.setAuthor("Revision dual-model FN labels (Support = Gemma ∧ Qwen)")
    full = panel(c, x0=ax0, x1=ax1, y0=left_y0, y1=left_y1,
                 xmin=0.75, xmax=1.0,
                 xticks=[0.75, 0.80, 0.85, 0.90, 0.95, 1.0],
                 show_y=True)
    zoom = panel(c, x0=bx0, x1=bx1, y0=right_y0, y1=right_y1,
                 xmin=0.97, xmax=1.0,
                 xticks=[0.97, 0.98, 0.99, 1.00],
                 show_y=True)
    draw_points(c, points, *full, 0.75, 1.0)
    draw_points(c, points, *zoom, 0.97, 1.0)
    draw_legend(c, ax0 + 8, left_y1 - 30)

    # Both frames have exactly the same data limits: x in [0.97, 1.00]
    # and query index in [0.5, 100.5]. The lines connect corresponding corners.
    zoom_left = full[0](0.97)
    c.setStrokeColor(ZOOM_FRAME)
    c.setLineWidth(1.0)
    c.rect(zoom_left, left_y0, ax1 - zoom_left, left_y1 - left_y0, stroke=1, fill=0)
    c.line(ax1, left_y1, bx0, right_y1)
    c.line(ax1, left_y0, bx0, right_y0)
    c.rect(bx0, right_y0, bx1 - bx0, right_y1 - right_y0, stroke=1, fill=0)
    c.setFillColor(colors.white)
    c.roundRect(zoom_left + 2.2, left_y1 - 17, 13, 14, 2, stroke=1, fill=1)
    label(c, zoom_left + 8.7, left_y1 - 13, "b", size=9,
          color=ZOOM_FRAME, bold=True, align="center")

    label(c, ax0, left_y1 + 6, "(a)", size=9.1, bold=True)
    label(c, bx0, right_y1 + 10, "(b)", size=9.1, bold=True)
    threshold_left = zoom[0](0.99)
    bar_y = right_y1 + 6
    c.setStrokeColor(THRESHOLD)
    c.setLineWidth(0.75)
    c.line(threshold_left, bar_y, bx1, bar_y)
    c.line(threshold_left, bar_y - 3, threshold_left, bar_y + 2)
    c.line(bx1, bar_y - 3, bx1, bar_y + 2)
    label(c, (threshold_left + bx1) / 2, bar_y + 7, "Similarity ≥ 0.99", size=8.1,
          color=THRESHOLD, bold=True, align="center")

    # Center under panel (a); sit just below the x-tick numbers (ticks at y0-11).
    label(c, (ax0 + ax1) / 2, left_y0 - 24, "Similarity",
          size=9.1, align="center")
    c.showPage()
    c.save()

    document = pymupdf.open(PDF)
    document[0].get_pixmap(
        matrix=pymupdf.Matrix(300 / 72, 300 / 72), alpha=False
    ).save(str(PNG))
    document.close()
    print(f"Saved {PDF} and {PNG}")
    print(f"queries={queries}, journals={journals}")
    print(f"Negative={len(points['negative'])}, positive={n_both}")
    print(f">=0.99: {len(selected_both)}/{len(selected)} = {len(selected_both) / len(selected):.2%} both support")
    print(f"<0.99: {below_both}/{below_all} = {below_both / below_all:.2%} both support")
    print(f"All both-support candidates captured at 0.99: {len(selected_both)}/{n_both} = {len(selected_both) / n_both:.2%}")


if __name__ == "__main__":
    main()
