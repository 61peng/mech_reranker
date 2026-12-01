#!/usr/bin/env python3
"""Stack absolute heatmap (a) and pairwise winrate (b); left-aligned, matched height.

Reads:
  results/images/05_expert_evaluation_absolute_score_heatmap.png
  results/images/05_expert_evaluation_pairwise_winrate_bars.png
Writes:
  results/images/05_expert_evaluation_absolute_and_pairwise.{pdf,png}
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops

ROOT = str(Path(__file__).resolve().parents[3])
IMG_DIR = os.path.join(ROOT, "results/images")

HEATMAP = os.path.join(IMG_DIR, "05_expert_evaluation_absolute_score_heatmap.png")
WINRATE = os.path.join(IMG_DIR, "05_expert_evaluation_pairwise_winrate_bars.png")
OUT_PREFIX = os.path.join(IMG_DIR, "05_expert_evaluation_absolute_and_pairwise")


def load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def trim_whitespace(arr: np.ndarray, pad: int = 4) -> np.ndarray:
    """Crop near-white borders so panel content fills its axes."""
    img = Image.fromarray(arr)
    bg = Image.new("RGB", img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg)
    bbox = diff.getbbox()
    if bbox is None:
        return arr
    left, top, right, bottom = bbox
    left = max(0, left - pad)
    top = max(0, top - pad)
    right = min(img.width, right + pad)
    bottom = min(img.height, bottom + pad)
    return np.asarray(img.crop((left, top, right, bottom)))


def main() -> None:
    top = trim_whitespace(load_rgb(HEATMAP))
    bot = trim_whitespace(load_rgb(WINRATE))

    fig_w = 10.8
    dpi = 300

    # Same display height as (a); width from pairwise aspect (do not stretch panel)
    top_h_px = top.shape[0]
    bot_disp_h = top_h_px
    bot_disp_w = int(round(bot.shape[1] * bot_disp_h / bot.shape[0]))
    bot = np.asarray(
        Image.fromarray(bot).resize((bot_disp_w, bot_disp_h), Image.Resampling.LANCZOS)
    )

    gap_in = 0.12
    label_in = 0.20
    margin_in = 0.03
    panel_h_in = top_h_px / dpi
    fig_h = margin_in * 2 + panel_h_in + label_in + gap_in + panel_h_in + label_in

    plt.rcParams["font.family"] = "serif"
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)

    left, right = 0.03, 0.97
    panel_w = right - left
    # Axes width follows image aspect at matched height (no forced stretch)
    w_b = panel_h_in / fig_w * (bot_disp_w / bot_disp_h)
    w_b = min(w_b, panel_w)
    # Keep (b) size; center it under (a)
    left_b = left + 0.5 * (panel_w - w_b)

    y_b = margin_in / fig_h
    h_panel = panel_h_in / fig_h
    y_a = y_b + h_panel + (label_in + gap_in) / fig_h

    ax_a = fig.add_axes([left, y_a, panel_w, h_panel])
    ax_a.imshow(top, aspect="auto")
    ax_a.axis("off")

    ax_b = fig.add_axes([left_b, y_b, w_b, h_panel])
    ax_b.imshow(bot, aspect="auto")
    ax_b.axis("off")

    # (a)/(b) tags stay on the common left edge
    for label, y0 in (("(a)", y_a), ("(b)", y_b)):
        fig.text(
            left,
            y0 + h_panel + 0.004,
            label,
            ha="left",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    os.makedirs(IMG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        path = f"{OUT_PREFIX}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
