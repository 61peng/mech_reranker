#!/usr/bin/env python3
"""Extract Mech-Ranker hardneg/samelink ablation rows from bootstrap metrics.

Writes a focused table under data/analysis/02_reranking_ablation/.

Run:
  python -u pipeline/eval/analyze/analyze_02_reranking_ablation.py
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "data/analysis/rerank_eval/rerank_bootstrap_metrics.csv"
OUT_DIR = REPO / "data/analysis/02_reranking_ablation"
OUT_CSV = OUT_DIR / "ablation_metrics_with_ci.csv"

METHODS = (
    {
        "key": "hardneg_samelink",
        "label": "Mech-Ranker",
        "match": re.compile(r"listwise_lora_hardneg_samelink_\d+$"),
    },
    {
        "key": "hardneg_samelink_only",
        "label": "w/o Random",
        "match": re.compile(r"listwise_lora_hardneg_samelink_only_\d+$"),
    },
    {
        "key": "random",
        "label": "w/o Link-aware",
        "match": re.compile(r"listwise_lora_random_\d+$"),
    },
    {
        "key": "samelink",
        "label": "w/o Hard",
        # Includes historical 8B sametype filename aliased as samelink in CSV.
        "match": re.compile(r"listwise_lora_(?:samelink|sametype)_\d+$"),
    },
)

METRIC_NAMES = [
    "Hit@1",
    "Hit@5",
    "Hit@10",
    "Hit@20",
    "P@1",
    "P@5",
    "P@10",
    "P@20",
    "Recall@5",
    "Recall@10",
    "Recall@20",
    "Recall@100",
    "MRR",
    "MAP",
    "R-Precision",
    "nDCG@10",
    "nDCG@20",
]
STAT_SUFFIXES = ("point", "boot_mean", "boot_std", "ci95_low", "ci95_high")


def size_of(model: str) -> str | None:
    if "0.6B" in model:
        return "0.6B"
    if "4B" in model:
        return "4B"
    if "8B" in model:
        return "8B"
    return None


def metric_fields() -> list[str]:
    return [f"{m}_{s}" for m in METRIC_NAMES for s in STAT_SUFFIXES]


def main() -> None:
    if not SRC.is_file():
        raise FileNotFoundError(SRC)

    rows_out: list[dict] = []
    with SRC.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("dataset") != "hard":
                continue
            model = row["model"]
            size = size_of(model)
            if size is None:
                continue
            matched = None
            for method in METHODS:
                if method["match"].search(model):
                    matched = method
                    break
            if matched is None:
                continue
            out = {
                "group": "ablation",
                "method_key": matched["key"],
                "method": matched["label"],
                "size": size,
                "bootstrap_type": row["type"],
                "bootstrap_model": model,
                "n_queries": row["n_queries"],
                "n_boot": row["n_boot"],
                "seed": row["seed"],
                "score_key": row.get("score_key", "auto"),
                "pred_path": row.get("jsonl_path", ""),
            }
            for field in metric_fields():
                out[field] = row.get(field, "")
            rows_out.append(out)

    # Stable order: size then method order in METHODS.
    method_order = {m["key"]: i for i, m in enumerate(METHODS)}
    size_order = {"0.6B": 0, "4B": 1, "8B": 2}
    rows_out.sort(key=lambda r: (size_order[r["size"]], method_order[r["method_key"]]))

    expected = 3 * len(METHODS)
    if len(rows_out) != expected:
        raise SystemExit(
            f"Expected {expected} ablation rows, got {len(rows_out)}. "
            f"Keys: {[(r['size'], r['method_key']) for r in rows_out]}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "group",
        "method_key",
        "method",
        "size",
        "bootstrap_type",
        "bootstrap_model",
        "n_queries",
        "n_boot",
        "seed",
        "score_key",
        "pred_path",
    ] + metric_fields()
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_out)

    # Compact reviewer twin under results/revision/02_reranking/
    review_dir = REPO / "results/revision/02_reranking"
    review_dir.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# Mech-Ranker ablation (hardneg + samelink)",
        "",
        r"Hard test. Cells are **point ± bootstrap std [95% CI]** (%; \(B{=}1000\)).",
        "",
        "Figure: [`../../images/02_reranking_ablation_bars.pdf`](../../images/02_reranking_ablation_bars.pdf).",
        "",
        "Full table: `data/analysis/02_reranking_ablation/ablation_metrics_with_ci.csv`.",
        "",
        "| Size | Method | R-Precision | nDCG@20 |",
        "|---|---|---:|---:|",
    ]
    for row in rows_out:
        def cell(metric: str) -> str:
            return (
                f"{float(row[f'{metric}_point']):.2f} ± "
                f"{float(row[f'{metric}_boot_std']):.2f} "
                f"[{float(row[f'{metric}_ci95_low']):.2f}, "
                f"{float(row[f'{metric}_ci95_high']):.2f}]"
            )

        md_lines.append(
            f"| {row['size']} | {row['method']} | "
            f"{cell('R-Precision')} | {cell('nDCG@20')} |"
        )
    md_lines.append("")
    (review_dir / "ablation_metrics_with_ci.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )

    print(f"Wrote {OUT_CSV} ({len(rows_out)} rows)")
    print(f"Wrote {review_dir / 'ablation_metrics_with_ci.md'}")


if __name__ == "__main__":
    main()
