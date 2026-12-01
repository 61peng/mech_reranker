#!/usr/bin/env python3
"""Plot train/test leakage densities: (a) query cosine NN, (b) positive-evidence literal NN.

  (a) test-query → train-query max cosine (embedding)
  (b) test-positive-evidence → train-positive-evidence max literal ratio
      (rapidfuzz ratio; exact normalized overlap annotated at 1.5%)

The smooth curves are Gaussian KDEs. Highlighted percentages are counted from
the original observations, not inferred from the KDE.

Run:
  python -u pipeline/eval/plot/plot_01_benchmark_leakage_nn_similarity_density.py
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
DATA_DIR = ROOT / "data/analysis/01_benchmark_leakage"
QUERY_CSV = DATA_DIR / "test_query_nn_to_train.csv"
EVID_POS_CSV = DATA_DIR / "test_positive_evidence_literal_nn_to_train.csv"
OUT_DIR = ROOT / "results/images"
STEM = "01_benchmark_leakage_nn_similarity_density"
PDF = OUT_DIR / f"{STEM}.pdf"
PNG = OUT_DIR / f"{STEM}.png"

QUERY_HIGH = 0.90
# Panel (b): shade near-exact tail; callout uses exact pos–pos literal overlap.
EVID_SHADE_THR = 0.99

INK = colors.HexColor("#283342")
MUTED = colors.HexColor("#637486")
GRID = colors.HexColor("#DCE3EA")
BLUE = colors.HexColor("#386F96")
BLUE_FILL = colors.HexColor("#DDEBF3")
RED = colors.HexColor("#CB5947")
RED_FILL = colors.HexColor("#E47A65")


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


def load_query_sims() -> np.ndarray:
    with QUERY_CSV.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["test_pair_id"] for row in rows]
    assert len(rows) == 2000 and len(set(ids)) == len(ids)
    values = np.array([float(row["max_cosine_sim"]) for row in rows])
    assert np.all(np.isfinite(values)) and np.all((-1 <= values) & (values <= 1))
    return values


def load_evid_pos_sims() -> Tuple[np.ndarray, int]:
    """Return (max_literal_ratio array, n_exact)."""
    with EVID_POS_CSV.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    values = np.array([float(row["max_literal_ratio"]) for row in rows])
    n_exact = sum(int(row["exact_in_train_positives"]) for row in rows)
    assert np.all(np.isfinite(values)) and np.all((0 <= values) & (values <= 1 + 1e-9))
    return values, n_exact


def kde(
    values: np.ndarray, xmin: float, xmax: float, n_grid: int = 901
) -> Tuple[np.ndarray, np.ndarray, float]:
    bandwidth = 1.06 * values.std(ddof=1) * len(values) ** (-1 / 5)
    bandwidth = max(float(bandwidth), 1e-4)
    grid = np.linspace(xmin, xmax, n_grid)
    density = np.exp(-0.5 * ((grid[:, None] - values) / bandwidth) ** 2)
    density = density.mean(axis=1) / (bandwidth * math.sqrt(2 * math.pi))
    return grid, density, bandwidth


def filled_curve(
    c: canvas.Canvas,
    xs: np.ndarray,
    ys: np.ndarray,
    xmap: Callable[[float], float],
    ymap: Callable[[float], float],
    color,
) -> None:
    path = c.beginPath()
    path.moveTo(xmap(float(xs[0])), ymap(0))
    for x, y in zip(xs, ys):
        path.lineTo(xmap(float(x)), ymap(float(y)))
    path.lineTo(xmap(float(xs[-1])), ymap(0))
    path.close()
    c.setFillColor(color)
    c.drawPath(path, fill=1, stroke=0)


def draw_panel(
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
    callout_main: str,
    callout_sub: str,
    xlabel: str,
    title: str,
    ylab: bool,
) -> None:
    xmap = lambda x: x0 + (x - xmin) * (x1 - x0) / (xmax - xmin)
    ymap = lambda y: y0 + y * (y1 - y0) / ymax

    grid, density, _ = kde(values, xmin, xmax)
    # clip density display to ymax
    dens_plot = np.minimum(density, ymax)
    cut_index = int(np.searchsorted(grid, high_thr))
    cut_index = min(max(cut_index, 0), len(grid) - 1)

    c.setStrokeColor(GRID)
    c.setLineWidth(0.55)
    c.setDash(2.2, 2.2)
    for y in yticks:
        c.line(x0, ymap(y), x1, ymap(y))
        if ylab:
            label(
                c,
                x0 - 8,
                ymap(y) - 4.5,
                f"{y:g}",
                size=16.0,
                color=MUTED,
                align="right",
            )
    for x in xticks:
        c.line(xmap(x), y0, xmap(x), y1)
    c.setDash()

    filled_curve(
        c, grid[: cut_index + 1], dens_plot[: cut_index + 1], xmap, ymap, BLUE_FILL
    )
    filled_curve(c, grid[cut_index:], dens_plot[cut_index:], xmap, ymap, RED_FILL)

    curve = c.beginPath()
    curve.moveTo(xmap(float(grid[0])), ymap(float(dens_plot[0])))
    for x, y in zip(grid[1:], dens_plot[1:]):
        curve.lineTo(xmap(float(x)), ymap(float(y)))
    c.setStrokeColor(BLUE)
    c.setLineWidth(2.0)
    c.drawPath(curve, stroke=1, fill=0)

    threshold_x = xmap(high_thr)
    c.setStrokeColor(RED)
    c.setLineWidth(1.05)
    c.setDash(3, 2.5)
    c.line(threshold_x, y0, threshold_x, y1)
    c.setDash()
    c.setLineWidth(2.3)
    c.line(threshold_x, y0, x1, y0)

    # Prefer mid-tail for callout; if the shaded band is too narrow (e.g. thr≈1),
    # park the text in the empty upper-right instead of crushing it into the edge.
    band = x1 - threshold_x
    if band >= 55:
        cx = threshold_x + 0.55 * band
    else:
        cx = x0 + 0.78 * (x1 - x0)
    label(
        c,
        cx,
        y0 + 0.82 * (y1 - y0),
        callout_main,
        size=16.0,
        color=RED,
        bold=True,
        align="center",
    )
    label(
        c,
        cx,
        y0 + 0.68 * (y1 - y0),
        callout_sub,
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
    label(c, (x0 + x1) / 2, y0 - 42, xlabel, size=22, align="center")
    label(c, x0, y1 + 10, title, size=16.0, bold=True)

    if ylab:
        c.saveState()
        c.translate(x0 - 38, (y0 + y1) / 2)
        c.rotate(90)
        label(c, 0, 0, "Probability density", size=22, align="center")
        c.restoreState()


def main() -> None:
    if not QUERY_CSV.is_file():
        raise FileNotFoundError(QUERY_CSV)
    if not EVID_POS_CSV.is_file():
        raise FileNotFoundError(
            f"{EVID_POS_CSV}\n"
            "Build it first (pos–pos literal NN). See analyze script / prior run."
        )

    q = load_query_sims()
    e, n_exact = load_evid_pos_sims()
    n_q_high = int(np.count_nonzero(q >= QUERY_HIGH))
    pct_q = 100.0 * n_q_high / len(q)
    pct_exact = 100.0 * n_exact / len(e)

    # Independent y-limits from KDE peaks.
    _, _, q_bw = kde(q, 0.55, 1.0)
    _, e_dens, e_bw = kde(e, 0.0, 1.0)
    q_ymax = 9.0
    e_peak = float(e_dens.max())
    # Round up to a clean tick ceiling.
    e_ymax = max(math.ceil(e_peak * 1.2), 4)

    def nice_yticks(ymax: float, n: int = 5) -> Tuple[float, ...]:
        step = max(1, int(math.ceil(ymax / (n - 1))))
        ticks = list(range(0, int(ymax) + 1, step))
        if ticks[-1] < ymax:
            ticks.append(int(ymax))
        return tuple(float(t) for t in ticks)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Extra margin for larger axis / callout fonts (readable in paper response).
    width, height = 1080, 360
    ax0, ax1 = 80, 505
    bx0, bx1 = 565, 1010
    y0, y1 = 74, 280

    c = canvas.Canvas(str(PDF), pagesize=(width, height), pageCompression=1)
    c.setTitle("Train/test leakage similarity densities")
    c.setAuthor("01_benchmark leakage analysis")

    draw_panel(
        c,
        x0=ax0,
        x1=ax1,
        y0=y0,
        y1=y1,
        values=q,
        xmin=0.55,
        xmax=1.0,
        ymax=q_ymax,
        xticks=(0.6, 0.7, 0.8, 0.9, 1.0),
        yticks=(0, 2, 4, 6, 8),
        high_thr=QUERY_HIGH,
        callout_main=f"P(sim ≥ {QUERY_HIGH:.2f}) = {pct_q:.1f}%",
        callout_sub=f"({n_q_high}/{len(q)})",
        xlabel="Maximum similarity to training queries",
        title="(a)",
        ylab=True,
    )
    draw_panel(
        c,
        x0=bx0,
        x1=bx1,
        y0=y0,
        y1=y1,
        values=e,
        xmin=0.0,
        xmax=1.0,
        ymax=float(e_ymax),
        xticks=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        yticks=nice_yticks(float(e_ymax)),
        high_thr=EVID_SHADE_THR,
        callout_main=f"P(exact overlap) = {pct_exact:.1f}%",
        callout_sub=f"({n_exact}/{len(e)})",
        xlabel="Max similarity to training evidences",
        title="(b)",
        ylab=False,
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
    print(f"(a) query  P(sim≥{QUERY_HIGH:.2f})={pct_q:.2f}%  KDE bw={q_bw:.5f}")
    print(
        f"(b) evid+  P(exact)={pct_exact:.2f}% ({n_exact}/{len(e)})  "
        f"shade≥{EVID_SHADE_THR:.2f}  KDE bw={e_bw:.5f}  ymax={e_ymax}"
    )


if __name__ == "__main__":
    main()
