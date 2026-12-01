#!/usr/bin/env python3
"""Export slim main-results tables into results/revision/06_main_results/.

Only writes result tables (CSV + optional paper-style MD). No manifests,
scoring docs, or figure copies.

Upstream:
  - data/analysis/rerank_eval/rerank_bootstrap_metrics.csv
  - data/analysis/06_main_results_paired_bootstrap/paired_improvement_ci.csv

  python -u pipeline/eval/eval/export_06_main_results_tables.py
"""

from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BOOTSTRAP_CSV = REPO / "data/analysis/rerank_eval/rerank_bootstrap_metrics.csv"
PAIRED_CSV = (
    REPO / "data/analysis/06_main_results_paired_bootstrap/paired_improvement_ci.csv"
)
OUT_DIR = REPO / "results/revision/06_main_results"

# All ranking metrics present in the bootstrap dump.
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

# Paper Table-3 rows: baselines + Ours (display order).
TABLE_ROWS: list[dict] = [
    {"group": "lexical", "display": "BM25", "size": "—", "type": "baseline", "model": "bm25"},
    {"group": "lexical", "display": "TF-IDF", "size": "—", "type": "baseline", "model": "tfidf"},
    {"group": "lexical", "display": "QLM-Dirichlet", "size": "—", "type": "baseline", "model": "qlm_dirichlet_mu1000"},
    {"group": "dense", "display": "SPLADE-v3", "size": "0.1B", "type": "baseline", "model": "splade-v3"},
    {"group": "dense", "display": "MatSciBERT", "size": "0.1B", "type": "baseline", "model": "matscibert_pointwise"},
    {"group": "dense", "display": "SPECTER2", "size": "0.1B", "type": "baseline", "model": "specter2_listwise"},
    {"group": "dense", "display": "ColBERTv2", "size": "0.1B", "type": "baseline", "model": "colbertv2.0"},
    {"group": "dense", "display": "E5-large-v2", "size": "0.3B", "type": "baseline", "model": "e5-large-v2"},
    {"group": "dense", "display": "BGE-large-en-v1.5", "size": "0.3B", "type": "baseline", "model": "bge-large-en-v1.5"},
    {"group": "dense", "display": "GTE-large-en-v1.5", "size": "0.4B", "type": "baseline", "model": "gte-large-en-v1.5"},
    {"group": "reranker", "display": "monoT5", "size": "0.2B", "type": "baseline", "model": "monot5-base-msmarco"},
    {"group": "reranker", "display": "RankT5", "size": "0.2B", "type": "baseline", "model": "RankT5-base"},
    {"group": "reranker", "display": "Jina Reranker v3", "size": "0.6B", "type": "baseline", "model": "jina-reranker-v3"},
    {"group": "reranker", "display": "ZeRank-2", "size": "4B", "type": "baseline", "model": "zerank-2"},
    {"group": "reranker", "display": "Contextual AI Reranker v2", "size": "6B", "type": "baseline", "model": "ctxl-rerank-v2-instruct-multilingual-6b"},
    {"group": "reranker", "display": "Matryoshka Re-Ranker", "size": "7B", "type": "baseline", "model": "Matroyshka-ReRanker-passage_quality_cr1_clnone_cut4to32_score32"},
    {"group": "reranker", "display": "RankLLaMA-v1-7B", "size": "7B", "type": "baseline", "model": "rankllama-v1-7b-lora-passage"},
    {"group": "reranker", "display": "BGE-Reranker-v2.5-Gemma2", "size": "9B", "type": "baseline", "model": "bge-reranker-v2.5-gemma2-lightweight"},
    {"group": "reranker", "display": "ERank", "size": "14B", "type": "baseline", "model": "ERank-14B_direct"},
    {"group": "reranker", "display": "Qwen3-Reranker", "size": "8B", "type": "baseline", "model": "Qwen3-Reranker-8B"},
    {"group": "reranker", "display": "Qwen3-Reranker + PFT", "size": "8B", "type": "ablation", "model": "Qwen3-Reranker-8B_pointwise_full_150"},
    {"group": "reranker", "display": "Qwen3-Reranker + LFT", "size": "8B", "type": "ablation", "model": "Qwen3-Reranker-8B_listwise_full_150"},
    {"group": "ours", "display": "MECH-Ranker (Ours)", "size": "0.6B", "type": "ours", "model": "Qwen3-Reranker-0.6B_listwise_lora_hardneg_samelink_250"},
    {"group": "ours", "display": "MECH-Ranker (Ours)", "size": "4B", "type": "ours", "model": "Qwen3-Reranker-4B_listwise_lora_hardneg_samelink_224"},
    {"group": "ours", "display": "MECH-Ranker (Ours)", "size": "8B", "type": "ours", "model": "Qwen3-Reranker-8B_listwise_lora_hardneg_samelink_224"},
]

PATH_FIX = {
    "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl": "data/pipeline_output/rerank/revision/ablation/test_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl",
    "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-4B_listwise_lora_735.jsonl": "data/pipeline_output/rerank/revision/ablation/test_Qwen3-Reranker-4B_listwise_lora_735.jsonl",
    "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-8B_listwise_lora_369.jsonl": "data/pipeline_output/rerank/revision/ablation/test_Qwen3-Reranker-8B_listwise_lora_369.jsonl",
    "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-8B_pointwise_full_150.jsonl": "data/pipeline_output/rerank/revision/ablation/test_Qwen3-Reranker-8B_pointwise_full_150.jsonl",
    "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-8B_listwise_full_150.jsonl": "data/pipeline_output/rerank/revision/ablation/test_Qwen3-Reranker-8B_listwise_full_150.jsonl",
}


def load_bootstrap_index(path: Path) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("dataset") != "hard":
                continue
            out[(row["type"], row["model"])] = row
    return out


def metric_fields() -> list[str]:
    fields: list[str] = []
    for metric in METRIC_NAMES:
        for suffix in STAT_SUFFIXES:
            fields.append(f"{metric}_{suffix}")
    return fields


def write_ranking_csv(index: dict[tuple[str, str], dict], out_path: Path) -> None:
    meta = ["group", "model", "size", "n_queries", "n_boot", "seed", "score_key", "pred_path"]
    fields = meta + metric_fields()
    rows_out = []
    for spec in TABLE_ROWS:
        key = (spec["type"], spec["model"])
        if key not in index:
            raise KeyError(f"Missing bootstrap row for {key}")
        src = index[key]
        pred = PATH_FIX.get(src.get("jsonl_path", ""), src.get("jsonl_path", ""))
        row = {
            "group": spec["group"],
            "model": spec["display"],
            "size": spec["size"],
            "n_queries": src["n_queries"],
            "n_boot": src["n_boot"],
            "seed": src["seed"],
            "score_key": src.get("score_key", "auto"),
            "pred_path": pred,
        }
        for field in metric_fields():
            row[field] = src.get(field, "")
        rows_out.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)


def write_ranking_md(index: dict[tuple[str, str], dict], out_path: Path) -> None:
    """Render the five manuscript metrics and intervals for the two primary metrics."""
    lines = [
        "# Ranking results on the hard test set",
        "",
        "All systems rank the same 200 candidates for each of 2,000 test queries. "
        "The table reports query-averaged percentages. PFT and LFT denote pointwise "
        "and listwise full fine-tuning.",
        "",
        "| Model | Size | Recall@20 | MRR | MAP | R-Precision | nDCG@20 |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    metrics = ["Recall@20", "MRR", "MAP", "R-Precision", "nDCG@20"]
    intervals = []
    for spec in TABLE_ROWS:
        src = index[(spec["type"], spec["model"])]
        name = "Mech-Ranker" if spec["group"] == "ours" else spec["display"]
        prefix = f"| {name} | {spec['size']} | "
        estimates = [f"{float(src[f'{metric}_point']):.2f}" for metric in metrics]
        lines.append(prefix + " | ".join(estimates) + " |")
        bounds = [
            f"[{float(src[f'{metric}_ci95_low']):.2f}, {float(src[f'{metric}_ci95_high']):.2f}]"
            for metric in ("R-Precision", "nDCG@20")
        ]
        intervals.append(prefix + " | ".join(bounds) + " |")

    lines += [
        "",
        "Intervals use the 2.5th and 97.5th percentiles of 1,000 query-level bootstrap samples (seed 0). "
        "[All metrics, bootstrap standard deviations and intervals (CSV)](ranking_metrics_with_ci.csv) "
        "· [Paired differences between training stages (CSV)](paired_differences_with_ci.csv)",
        "",
        "<details>",
        "<summary>95% confidence intervals for R-Precision and nDCG@20</summary>",
        "",
        "| Model | Size | R-Precision | nDCG@20 |",
        "|:---|---:|---:|---:|",
        *intervals,
        "",
        "</details>",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_paired_csv(out_path: Path) -> None:
    with open(PAIRED_CSV, encoding="utf-8") as f:
        src_rows = list(csv.DictReader(f))

    fields = [
        "setting",
        "size",
        "metric",
        "n_queries",
        "n_boot",
        "seed",
        "delta_point",
        "delta_boot_mean",
        "delta_boot_std",
        "ci95_low",
        "ci95_high",
        "excludes_zero",
        "base_label",
        "new_label",
        "base",
        "new",
    ]
    out_rows = []
    for row in src_rows:
        base = PATH_FIX.get(row["base"], row["base"])
        new = PATH_FIX.get(row["new"], row["new"])
        size = row["size"]
        out_rows.append(
            {
                "setting": row["setting"],
                "size": size,
                "metric": row["metric"],
                "n_queries": row["n_queries"],
                "n_boot": row["n_boot"],
                "seed": row["seed"],
                "delta_point": row["delta_point"],
                "delta_boot_mean": row["delta_boot_mean"],
                "delta_boot_std": row["delta_boot_std"],
                "ci95_low": row["ci95_low"],
                "ci95_high": row["ci95_high"],
                "excludes_zero": row["excludes_zero"],
                "base_label": f"MECH-Ranker stage1 listwise LoRA ({size})",
                "new_label": f"MECH-Ranker + hardneg_samelink ({size})",
                "base": base,
                "new": new,
            }
        )

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)


def main() -> None:
    index = load_bootstrap_index(BOOTSTRAP_CSV)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (REPO / "results/images").mkdir(parents=True, exist_ok=True)

    ranking_csv = OUT_DIR / "ranking_metrics_with_ci.csv"
    ranking_md = OUT_DIR / "ranking_metrics_with_ci.md"
    paired_csv = OUT_DIR / "paired_differences_with_ci.csv"

    write_ranking_csv(index, ranking_csv)
    write_ranking_md(index, ranking_md)
    write_paired_csv(paired_csv)

    # Remove previous over-structured docs if present.
    for stale in (
        "README.md",
        "SOURCE.md",
        "baseline_scoring.md",
        "pred_manifest.csv",
    ):
        path = OUT_DIR / stale
        if path.is_file():
            path.unlink()

    print(f"Wrote {ranking_csv}")
    print(f"Wrote {ranking_md}")
    print(f"Wrote {paired_csv}")


if __name__ == "__main__":
    main()
