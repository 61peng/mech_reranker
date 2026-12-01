#!/usr/bin/env python3
"""Point-estimate rerank metrics for one prediction jsonl."""

from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.rerank_metrics import (  # noqa: E402
    K_LIST,
    METRIC_ORDER,
    calculate_metrics,
    iter_query_metrics,
    labels_for_record,
    metrics_for_labels,
    parse_run_identity,
    point_csv_fields,
    point_result_row,
    print_point_results,
    upsert_result,
)

CSV_PATH = os.path.join(
    PROJECT_ROOT, "data", "analysis", "rerank_eval", "rerank_metrics.csv"
)
CSV_KEY = ("dataset", "type", "model")
CSV_FIELDS = point_csv_fields()


def result_row(jsonl_path, results, count):
    return point_result_row(jsonl_path, results, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--jsonl_path",
        default="data/pipeline_output/rerank/revision/baseline/test_matscibert_pointwise.jsonl",
    )
    parser.add_argument("--csv_path", default=CSV_PATH)
    parser.add_argument(
        "--score-key",
        default="score",
        help="Score field to rank by. Empty prefers final_score, then score_lora, then score.",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        help="Print metrics only. By default the result is also written to the CSV.",
    )
    args = parser.parse_args()

    try:
        results, count = calculate_metrics(args.jsonl_path, score_key=args.score_key)
    except FileNotFoundError:
        raise SystemExit(f"Error: file not found: {args.jsonl_path}")
    if count == 0:
        raise SystemExit(f"Error: no queries with a positive label in {args.jsonl_path}")
    print(f"file: {args.jsonl_path}")
    print_point_results(results, count)
    if args.print:
        raise SystemExit(0)
    row = result_row(args.jsonl_path, results, count)
    replaced = upsert_result(args.csv_path, row, CSV_FIELDS, CSV_KEY, auto_parse=True)
    action = "replaced" if replaced else "appended"
    print(f"{action} {row['dataset']} / {row['type']} / {row['model']} -> {args.csv_path}")
