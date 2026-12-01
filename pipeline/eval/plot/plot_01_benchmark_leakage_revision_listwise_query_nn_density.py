#!/usr/bin/env python3
"""Plot query NN cosine density for revision listwise train/test leakage.

Panel (a): paper-level split (revision train/test).
Panel (b): overlay vs query-level split (draft leakage).

Reads:
  data/analysis/01_benchmark_leakage_revision_listwise/test_query_nn_to_train.csv
  data/analysis/01_benchmark_leakage/test_query_nn_to_train.csv  (overlay)

Writes: results/images/01_benchmark_leakage_revision_listwise_query_nn_density.{{pdf,png}}

Run:
  .venv/bin/python -u pipeline/eval/plot/plot_01_benchmark_leakage_revision_listwise_query_nn_density.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Callable, Sequence, Tuple

import numpy as np
import pymupdf
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[3]
QUERY_CSV = ROOT / "data/analysis/01_benchmark_leakage_revision_listwise/test_query_nn_to_train.csv"
DRAFT_CSV = ROOT / "data/analysis/01_benchmark_leakage/test_query_nn_to_train.csv"
OUT_DIR = ROOT / "results/images"
STEM = "01_benchmark_leakage_revision_listwise_query_nn_density"
PDF = OUT_DIR / f"{STEM}.pdf"
PNG = OUT_DIR / f"{STEM}.png"

QUERY_HIGH = 0.90

INK = colors.HexColor("#283342")
MUTED = colors.HexColor("#637486")
GRID = colors.HexColor("#DCE3EA")
BLUE = colors.HexColor("#386F96")
# Very light fills so both series remain visible when overlaid.
BLUE_FILL = colors.Color(56 / 255, 111 / 255, 150 / 255, alpha=0.06)
RED = colors.HexColor("#CB5947")
RED_LINE = colors.HexColor("#E07A6A")
RED_FILL = colors.Color(224 / 255, 122 / 255, 106 / 255, alpha=0.08)
RED_TAIL_FILL = colors.Color(203 / 255, 89 / 255, 71 / 255, alpha=0.07)


def register_fonts():
    candidates = [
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
            pdfmetrics.registerFont(TTFont("LeakTimes", str(reg)))
            pdfmetrics.registerFont(TTFont("LeakTimesBold", str(bold)))
            return "LeakTimes", "LeakTimesBold"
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


def load_sims(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    values = np.array([float(row["max_cosine_sim"]) for row in rows], dtype=np.float64)
    assert len(values) == 2000
    assert np.all(np.isfinite(values))
    return values


def kde(
    values: np.ndarray, xmin: float, xmax: float, n_grid: int = 901
) -> Tuple[np.ndarray, np.ndarray, float]:
    bandwidth = 1.06 * values.std(ddof=1) * len(values) ** (-1 / 5)
    bandwidth = max(float(bandwidth), 1e-4)
    grid = np.linspace(xmin, xmax, n_grid)
    density = np.exp(-0.5 * ((grid[:, None] - values) / bandwidth) ** 2)
    density = density.mean(axis=1) / (bandwidth * math.sqrt(2 * math.pi))
    return grid, density, bandwidth


def filled_curve(c, xs, ys, xmap, ymap, color) -> None:
    path = c.beginPath()
    path.moveTo(xmap(float(xs[0])), ymap(0))
    for x, y in zip(xs, ys):
        path.lineTo(xmap(float(x)), ymap(float(y)))
    path.lineTo(xmap(float(xs[-1])), ymap(0))
    path.close()
    c.setFillColor(color)
    c.drawPath(path, fill=1, stroke=0)


def draw_query_panel(
    c: canvas.Canvas,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    values: np.ndarray,
    xmin: float,
    xmax: float,
    ymax: float,
    xticks: Sequence[float],
    yticks: Sequence[float],
    high_thr: float,
    title: str,
    xlabel: str,
    ylab: bool,
) -> None:
    xmap = lambda x: x0 + (x - xmin) * (x1 - x0) / (xmax - xmin)
    ymap = lambda y: y0 + y * (y1 - y0) / ymax
    grid, density, _ = kde(values, xmin, xmax)
    dens_plot = np.minimum(density, ymax)
    cut = int(np.searchsorted(grid, high_thr))
    cut = min(max(cut, 0), len(grid) - 1)

    n_high = int(np.count_nonzero(values >= high_thr))
    pct = 100.0 * n_high / len(values)

    c.setStrokeColor(GRID)
    c.setLineWidth(0.55)
    c.setDash(2.2, 2.2)
    for y in yticks:
        c.line(x0, ymap(y), x1, ymap(y))
        if ylab:
            label(c, x0 - 8, ymap(y) - 4.5, f"{y:g}", size=16.0, color=MUTED, align="right")
    for x in xticks:
        c.line(xmap(x), y0, xmap(x), y1)
    c.setDash()

    filled_curve(c, grid[: cut + 1], dens_plot[: cut + 1], xmap, ymap, BLUE_FILL)
    filled_curve(c, grid[cut:], dens_plot[cut:], xmap, ymap, RED_TAIL_FILL)

    curve = c.beginPath()
    curve.moveTo(xmap(float(grid[0])), ymap(float(dens_plot[0])))
    for x, y in zip(grid[1:], dens_plot[1:]):
        curve.lineTo(xmap(float(x)), ymap(float(y)))
    c.setStrokeColor(BLUE)
    c.setLineWidth(2.0)
    c.drawPath(curve, stroke=1, fill=0)

    thr_x = xmap(high_thr)
    c.setStrokeColor(RED)
    c.setLineWidth(1.05)
    c.setDash(3, 2.5)
    c.line(thr_x, y0, thr_x, y1)
    c.setDash()
    c.setLineWidth(2.3)
    c.line(thr_x, y0, x1, y0)

    # Keep callout in the empty right band, away from the dashed threshold.
    cx = thr_x + 0.62 * (x1 - thr_x)
    label(
        c,
        cx,
        y0 + 0.82 * (y1 - y0),
        f"P(sim ≥ {high_thr:.2f}) = {pct:.1f}%",
        size=16.0,
        color=RED,
        bold=True,
        align="center",
    )
    label(
        c,
        cx,
        y0 + 0.68 * (y1 - y0),
        f"({n_high}/{len(values)})",
        size=14.0,
        color=RED,
        align="center",
    )

    c.setStrokeColor(INK)
    c.setLineWidth(1.0)
    c.line(x0, y0, x1, y0)
    c.line(x0, y0, x0, y1)
    for tick in xticks:
        xx = xmap(tick)
        c.line(xx, y0, xx, y0 - 5)
        label(c, xx, y0 - 20, f"{tick:.1f}", size=16.0, align="center")
    label(c, (x0 + x1) / 2, y0 - 42, xlabel, size=20, align="center")
    label(c, x0, y1 + 10, title, size=16.0, bold=True)

    if ylab:
        c.saveState()
        c.translate(x0 - 38, (y0 + y1) / 2)
        c.rotate(90)
        label(c, 0, 0, "Probability density", size=20, align="center")
        c.restoreState()


def _pct_ge(values: np.ndarray, thr: float) -> Tuple[float, int]:
    n = int(np.count_nonzero(values >= thr))
    return 100.0 * n / len(values), n


def draw_overlay_panel(
    c: canvas.Canvas,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    paper: np.ndarray,
    query: np.ndarray,
    xmin: float,
    xmax: float,
    ymax: float,
    xticks: Sequence[float],
    yticks: Sequence[float],
) -> None:
    xmap = lambda x: x0 + (x - xmin) * (x1 - x0) / (xmax - xmin)
    ymap = lambda y: y0 + y * (y1 - y0) / ymax

    c.setStrokeColor(GRID)
    c.setLineWidth(0.55)
    c.setDash(2.2, 2.2)
    for y in yticks:
        c.line(x0, ymap(y), x1, ymap(y))
    for x in xticks:
        c.line(xmap(x), y0, xmap(x), y1)
    c.setDash()

    # Draw blue first, red on top (query-level above paper-level).
    series = (
        (paper, BLUE_FILL, BLUE, 2.0),
        (query, RED_FILL, RED_LINE, 2.0),
    )
    for values, fill, stroke, width in series:
        grid, dens, _ = kde(values, xmin, xmax)
        dens = np.minimum(dens, ymax)
        filled_curve(c, grid, dens, xmap, ymap, fill)
        curve = c.beginPath()
        curve.moveTo(xmap(float(grid[0])), ymap(float(dens[0])))
        for x, y in zip(grid[1:], dens[1:]):
            curve.lineTo(xmap(float(x)), ymap(float(y)))
        c.setStrokeColor(stroke)
        c.setLineWidth(width)
        c.drawPath(curve, stroke=1, fill=0)

    # Legend — color swatches + labels (upper-left), matching reference style.
    legend_items = (
        ("paper-level split", BLUE, BLUE_FILL),
        ("query-level split", RED_LINE, RED_FILL),
    )
    lx, ly = x0 + 12, y1 - 10
    sw, sh, gap = 18, 10, 18
    for i, (name, stroke, fill) in enumerate(legend_items):
        yy = ly - i * gap
        c.setFillColor(fill)
        c.setStrokeColor(stroke)
        c.setLineWidth(1.2)
        c.rect(lx, yy - sh + 2, sw, sh, fill=1, stroke=1)
        label(c, lx + sw + 6, yy - 5, name, size=12.5, color=INK)

    # Vertical comparison table in the empty right tail (x≳0.90),
    # so it does not overlap the density peaks. Compact column spacing.
    # paper-level → BLUE (curve color); query-level → RED_LINE.
    thrs = (0.90, 0.95, 0.99)
    paper_cells = [_pct_ge(paper, t) for t in thrs]
    query_cells = [_pct_ge(query, t) for t in thrs]
    # Inside panel (b), upper-right. Left-aligned columns with enough gap
    # that headers/values never collide (no backdrop; transparent over curves).
    col_label = x1 - 200
    col_paper = x1 - 145
    col_query = x1 - 52
    row0 = y1 - 6
    row_h = 18.5
    fs = 13.5
    label(c, col_paper, row0, "paper-level", size=fs, color=BLUE, bold=True, align="left")
    label(c, col_query, row0, "query-level", size=fs, color=RED_LINE, bold=True, align="left")
    for i, thr in enumerate(thrs):
        yy = row0 - (i + 1) * row_h
        label(c, col_label, yy, f"≥{thr:.2f}", size=fs, color=MUTED, bold=True, align="left")
        pp, pn = paper_cells[i]
        qp, qn = query_cells[i]
        label(
            c,
            col_paper,
            yy,
            f"{pp:.1f}% ({pn})",
            size=fs,
            color=BLUE,
            bold=True,
            align="left",
        )
        label(
            c,
            col_query,
            yy,
            f"{qp:.1f}% ({qn})",
            size=fs,
            color=RED_LINE,
            bold=True,
            align="left",
        )

    c.setStrokeColor(INK)
    c.setLineWidth(1.0)
    c.line(x0, y0, x1, y0)
    c.line(x0, y0, x0, y1)
    for tick in xticks:
        xx = xmap(tick)
        c.line(xx, y0, xx, y0 - 5)
        label(c, xx, y0 - 20, f"{tick:.1f}", size=16.0, align="center")
    label(
        c,
        (x0 + x1) / 2,
        y0 - 42,
        "Maximum similarity to training queries",
        size=20,
        align="center",
    )
    label(c, x0, y1 + 10, "(b) vs query-level split", size=16.0, bold=True)


def main() -> None:
    if not QUERY_CSV.is_file():
        raise FileNotFoundError(QUERY_CSV)
    rev = load_sims(QUERY_CSV)
    draft = load_sims(DRAFT_CSV) if DRAFT_CSV.is_file() else None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    width, height = 1080, 360
    ax0, ax1 = 80, 505
    bx0, bx1 = 565, 1010
    y0, y1 = 74, 280
    ymax = 9.0
    xticks = (0.6, 0.7, 0.8, 0.9, 1.0)
    yticks = (0, 2, 4, 6, 8)

    c = canvas.Canvas(str(PDF), pagesize=(width, height), pageCompression=1)
    c.setTitle("Paper-level vs query-level train/test query NN density")
    c.setAuthor("01_benchmark_leakage_revision_listwise")

    draw_query_panel(
        c,
        x0=ax0,
        x1=ax1,
        y0=y0,
        y1=y1,
        values=rev,
        xmin=0.55,
        xmax=1.0,
        ymax=ymax,
        xticks=xticks,
        yticks=yticks,
        high_thr=QUERY_HIGH,
        title="(a) paper-level split",
        xlabel="Maximum similarity to training queries",
        ylab=True,
    )
    if draft is not None:
        draw_overlay_panel(
            c,
            x0=bx0,
            x1=bx1,
            y0=y0,
            y1=y1,
            paper=rev,
            query=draft,
            xmin=0.55,
            xmax=1.0,
            ymax=ymax,
            xticks=xticks,
            yticks=yticks,
        )
    c.showPage()
    c.save()

    document = pymupdf.open(PDF)
    pix = document[0].get_pixmap(
        matrix=pymupdf.Matrix(300 / 72, 300 / 72), alpha=False
    )
    pix.save(str(PNG))
    document.close()
    print(f"Saved {PDF}")
    print(f"Saved {PNG}")
    n_high = int(np.count_nonzero(rev >= QUERY_HIGH))
    print(
        f"revision: mean={rev.mean():.4f} p50={np.median(rev):.4f} "
        f"P(≥{QUERY_HIGH})={100*n_high/len(rev):.2f}% ({n_high}/{len(rev)})"
    )


if __name__ == "__main__":
    main()
