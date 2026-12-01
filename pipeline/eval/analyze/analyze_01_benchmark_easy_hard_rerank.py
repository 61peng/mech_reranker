#!/usr/bin/env python3
"""Extract easy vs hard rerank metrics for the paper figure models.

Source: data/analysis/rerank_eval/rerank_metrics.csv
Writes:
  data/analysis/01_benchmark_easy_hard_rerank/easy_hard_rerank.csv
  results/revision/01_benchmark/easy_hard_rerank.md

Run:
  python -u pipeline/eval/analyze/analyze_01_benchmark_easy_hard_rerank.py
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "data/analysis/rerank_eval/rerank_metrics.csv"
OUT_DIR = REPO / "data/analysis/01_benchmark_easy_hard_rerank"
OUT_CSV = OUT_DIR / "easy_hard_rerank.csv"
REVIEW_MD = REPO / "results/revision/01_benchmark/easy_hard_rerank.md"

# Display names follow the paper figure. Matryoshka is not on the easy set.
MODEL_ORDER = (
    "jina-reranker-v3",
    "bge-reranker-v2.5-gemma2-lightweight",
    "zerank-2",
    "ctxl-rerank-v2-instruct-multilingual-6b",
    "Qwen3-Reranker-0.6B",
    "Qwen3-Reranker-4B",
    "Qwen3-Reranker-8B",
)
DISPLAY = {
    "jina-reranker-v3": "Jina Reranker v3",
    "bge-reranker-v2.5-gemma2-lightweight": "BGE-Reranker-v2.5-Gemma2",
    "zerank-2": "ZeRank-2",
    "ctxl-rerank-v2-instruct-multilingual-6b": "Contextual AI Reranker v2",
    "Qwen3-Reranker-0.6B": "Qwen3-Reranker-0.6B",
    "Qwen3-Reranker-4B": "Qwen3-Reranker-4B",
    "Qwen3-Reranker-8B": "Qwen3-Reranker-8B",
}
METRICS = ("R-Precision", "nDCG@20")


def load_by_key(path: Path) -> Dict[Tuple[str, str], dict]:
    by_key: Dict[Tuple[str, str], dict] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            by_key[(row["dataset"], row["model"])] = row
    return by_key


def collect_rows(by_key: Dict[Tuple[str, str], dict]) -> List[dict]:
    rows: List[dict] = []
    for model in MODEL_ORDER:
        easy = by_key.get(("easy", model))
        if easy is None:
            raise KeyError(f"easy set is missing {model}")
        hard = by_key.get(("hard", model))
        for dataset, src in (("easy", easy), ("hard", hard)):
            if src is None:
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "display": DISPLAY[model],
                    "type": src.get("type", ""),
                    "n_queries": src.get("n_queries", ""),
                    "R-Precision": float(src["R-Precision"]),
                    "nDCG@20": float(src["nDCG@20"]),
                    "jsonl_path": src.get("jsonl_path", ""),
                }
            )
    return rows


def mean_for(rows: List[dict], dataset: str, metric: str) -> float:
    vals = [r[metric] for r in rows if r["dataset"] == dataset]
    return sum(vals) / len(vals)


def main() -> None:
    if not SRC.is_file():
        raise FileNotFoundError(SRC)
    rows = collect_rows(load_by_key(SRC))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_MD.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "dataset",
        "model",
        "display",
        "type",
        "n_queries",
        "R-Precision",
        "nDCG@20",
        "jsonl_path",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# Easy vs hard rerank (baseline models on both splits)",
        "",
        "Figure: [`../../images/01_benchmark_easy_hard_rerank.pdf`](../../images/01_benchmark_easy_hard_rerank.pdf).",
        "",
        "Full table: `data/analysis/01_benchmark_easy_hard_rerank/easy_hard_rerank.csv`.",
        "",
        "| Model | Easy R-Prec | Hard R-Prec | Easy nDCG@20 | Hard nDCG@20 |",
        "|---|---:|---:|---:|---:|",
    ]
    by_model = {m: {} for m in MODEL_ORDER}
    for row in rows:
        by_model[row["model"]][row["dataset"]] = row
    for model in MODEL_ORDER:
        easy = by_model[model]["easy"]
        hard = by_model[model].get("hard")
        hard_rp = f"{hard['R-Precision']:.2f}" if hard else "—"
        hard_nd = f"{hard['nDCG@20']:.2f}" if hard else "—"
        md.append(
            f"| {easy['display']} | {easy['R-Precision']:.2f} | {hard_rp} | "
            f"{easy['nDCG@20']:.2f} | {hard_nd} |"
        )
    md.extend(
        [
            "",
            f"Mean across plotted models — R-Precision: easy {mean_for(rows, 'easy', 'R-Precision'):.2f}, "
            f"hard {mean_for(rows, 'hard', 'R-Precision'):.2f}; "
            f"nDCG@20: easy {mean_for(rows, 'easy', 'nDCG@20'):.2f}, "
            f"hard {mean_for(rows, 'hard', 'nDCG@20'):.2f}.",
            "",
        ]
    )
    REVIEW_MD.write_text("\n".join(md), encoding="utf-8")

    print(f"Wrote {OUT_CSV} ({len(rows)} rows)")
    print(f"Wrote {REVIEW_MD}")


if __name__ == "__main__":
    main()
