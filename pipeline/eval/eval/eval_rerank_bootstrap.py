#!/usr/bin/env python3
"""Percentile bootstrap confidence intervals for full-pool rerank metrics.

The ranking itself is fixed (stable score order). Each replicate resamples
queries with replacement and recomputes the macro-average.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.rerank_metrics import (  # noqa: E402
    RUN_TYPES,
    bootstrap_csv_fields,
    bootstrap_metric_summary,
    bootstrap_result_row,
    default_model_name,
    load_metric_matrix,
    print_bootstrap_summary,
    save_bootstrap_artifacts,
    upsert_result,
)

CSV_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "analysis",
    "rerank_eval",
    "rerank_bootstrap_metrics.csv",
)
CSV_KEY = ("dataset", "type", "model")
CSV_FIELDS = bootstrap_csv_fields(extra=("score_key",))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True, help="One prediction jsonl.")
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--score-key",
        default="",
        help="Score field to rank by. Empty prefers final_score, then score_lora, then score.",
    )
    parser.add_argument("--dataset", default="hard", choices=["hard", "easy", "old_hard", "old_easy"])
    parser.add_argument("--type", dest="run_type", default="ours", choices=("",) + RUN_TYPES)
    parser.add_argument("--model", default="", help="CSV model name. Default: stem of the jsonl.")
    parser.add_argument(
        "--output_dir",
        default="data/analysis/rerank_eval/bootstrap",
        help="Directory for the bootstrap json / npz artifacts.",
    )
    parser.add_argument("--csv_path", default=CSV_PATH)
    parser.add_argument(
        "--print",
        action="store_true",
        help="Print metrics only. Skip CSV write.",
    )
    args = parser.parse_args()

    matrix = load_metric_matrix(args.input_path, score_key=args.score_key)
    summary, samples = bootstrap_metric_summary(matrix, args.n_boot, args.seed)
    n_queries = int(matrix.shape[0])
    print_bootstrap_summary(args.input_path, n_queries, args.n_boot, summary)

    stem = Path(args.input_path).stem
    payload = {
        "input_path": args.input_path,
        "n_queries": n_queries,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "score_key": args.score_key or "auto",
        "ci": "percentile 2.5/97.5",
        "metrics": summary,
    }
    summary_path, samples_path = save_bootstrap_artifacts(args.output_dir, stem, payload, samples)
    print(f"wrote {summary_path}")
    print(f"wrote {samples_path}")

    if args.print:
        return
    if not args.run_type:
        raise SystemExit("Error: --type is required when writing the CSV (baseline|ours|ablation)")
    model = args.model or default_model_name(args.input_path)
    row = bootstrap_result_row(
        args.input_path,
        summary,
        n_queries,
        args.n_boot,
        args.seed,
        dataset=args.dataset,
        run_type=args.run_type,
        model=model,
        extra={"score_key": args.score_key or "auto"},
    )
    replaced = upsert_result(args.csv_path, row, CSV_FIELDS, CSV_KEY, auto_parse=False)
    action = "replaced" if replaced else "appended"
    print(f"{action} {row['dataset']} / {row['type']} / {row['model']} -> {args.csv_path}")


if __name__ == "__main__":
    main()
