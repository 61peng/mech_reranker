#!/usr/bin/env python3
"""Same-PSPP bootstrap metrics for one rerank prediction jsonl.

Joins prediction scores with the retrieval test set, then evaluates:

  strict   gold-type positives and gold-type negatives only
  hardneg  every positive, plus gold-type negatives

Ranking and bootstrap match ``pipeline/eval/eval_rerank_bootstrap.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.rerank_metrics import (  # noqa: E402
    METRIC_ORDER,
    RUN_TYPES,
    bootstrap_csv_fields,
    bootstrap_metric_summary,
    bootstrap_result_row,
    default_model_name,
    format_pct,
    metric_matrix_from_rows,
    print_bootstrap_summary,
    save_bootstrap_artifacts,
    upsert_result,
)
from utils.same_pspp_eval import load_joined, pool_masks, query_metrics_for_pool  # noqa: E402

CSV_PATH = os.path.join(PROJECT_ROOT, "data", "analysis", "02_reranking_same_pspp", "same_pspp_bootstrap_metrics.csv")
CSV_KEY = ("dataset", "type", "model", "pool")
CSV_FIELDS = bootstrap_csv_fields(extra=("pool", "score_key", "n_pos", "n_neg"))
POOL_ORDER = ("strict", "hardneg")


def write_summary_md(path: str, result: dict):
    lines = [
        "# Same-PSPP bootstrap",
        "",
        f"- Pred: `{result['pred']}`",
        f"- Test: `{result['test']}`",
        f"- score_key: `{result['score_key']}`",
        f"- bootstrap: {result['n_boot']}  seed: {result['seed']}",
        "",
    ]
    for pool in POOL_ORDER:
        block = result["same_pspp"][pool]
        lines += [
            f"## {pool}",
            "",
            f"- queries: {block['n_queries']}",
            f"- positives: {block['n_pos']}",
            f"- negatives: {block['n_neg']}",
            f"- cross-type positives excluded: {block['n_cross_type_pos_excluded']}",
            "",
            "| Metric | Point | 95% CI |",
            "|---|---:|---:|",
        ]
        for name in METRIC_ORDER:
            stats = block["metrics"][name]
            ci = f"[{format_pct(stats['ci95_low'])}, {format_pct(stats['ci95_high'])}]"
            lines.append(f"| {name} | {format_pct(stats['point'])} | {ci} |")
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Same-PSPP bootstrap metrics for one prediction jsonl.")
    parser.add_argument("--pred", required=True, help="One rerank prediction jsonl.")
    parser.add_argument(
        "--test",
        default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl",
    )
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--score-key",
        default="",
        help="Score field to rank by. Empty prefers final_score, then score_lora, then score.",
    )
    parser.add_argument("--dataset", default="hard", choices=["hard", "easy"])
    parser.add_argument("--type", dest="run_type", default="", choices=("",) + RUN_TYPES)
    parser.add_argument("--model", default="", help="CSV model name. Default: stem of the pred jsonl.")
    parser.add_argument("--output-dir", default="data/analysis/02_reranking_same_pspp")
    parser.add_argument("--tag", default="", help="Output file suffix; default = pred stem")
    parser.add_argument("--csv_path", default=CSV_PATH)
    parser.add_argument(
        "--print",
        action="store_true",
        help="Print metrics only. Skip CSV write.",
    )
    args = parser.parse_args()

    data = load_joined(args.pred, args.test, score_key=args.score_key)
    masks = pool_masks(data["labels"], data["same_mask"])
    tag = args.tag or Path(args.pred).stem
    os.makedirs(args.output_dir, exist_ok=True)

    same = {}
    for pool in POOL_ORDER:
        rows, meta = query_metrics_for_pool(data["labels"], data["scores"], masks[pool])
        matrix = metric_matrix_from_rows(rows)
        summary, samples = bootstrap_metric_summary(matrix, args.n_boot, args.seed)
        same[pool] = {
            "n_queries": int(matrix.shape[0]),
            "n_pos": meta["n_pos"],
            "n_neg": meta["n_neg"],
            "n_cross_type_pos_excluded": meta["n_cross_type_pos_excluded"],
            "metrics": summary,
            "samples": samples,
        }
        print_bootstrap_summary(f"{args.pred} [{pool}]", same[pool]["n_queries"], args.n_boot, summary)

    result = {
        "pred": args.pred,
        "test": args.test,
        "score_key": args.score_key or "auto",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "n_joined_queries": len(data["pair_ids"]),
        "n_missing_test": data["n_missing_test"],
        "n_missing_ev": data["n_missing_ev"],
        "n_label_mismatch": data["n_label_mismatch"],
        "tie_break": "stable",
        "ci": "percentile 2.5/97.5",
        "same_pspp": {
            pool: {key: value for key, value in block.items() if key != "samples"}
            for pool, block in same.items()
        },
        "definitions": {
            "strict": "candidates whose retrieved_link matches the query link",
            "hardneg": "all positives, plus same-link negatives",
        },
    }
    json_path = os.path.join(args.output_dir, f"{tag}_metrics.json")
    md_path = os.path.join(args.output_dir, f"{tag}_summary.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    write_summary_md(md_path, result)
    for pool, block in same.items():
        save_bootstrap_artifacts(
            args.output_dir,
            f"{tag}_{pool}",
            {
                "input_path": args.pred,
                "pool": pool,
                "n_queries": block["n_queries"],
                "n_boot": args.n_boot,
                "seed": args.seed,
                "score_key": args.score_key or "auto",
                "ci": "percentile 2.5/97.5",
                "metrics": block["metrics"],
            },
            block["samples"],
        )
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")

    if args.print:
        return
    if not args.run_type:
        raise SystemExit("Error: --type is required when writing the CSV (baseline|ours|ablation)")
    model = args.model or default_model_name(args.pred)
    for pool, block in same.items():
        row = bootstrap_result_row(
            args.pred,
            block["metrics"],
            block["n_queries"],
            args.n_boot,
            args.seed,
            dataset=args.dataset,
            run_type=args.run_type,
            model=model,
            extra={
                "pool": pool,
                "score_key": args.score_key or "auto",
                "n_pos": block["n_pos"],
                "n_neg": block["n_neg"],
            },
        )
        replaced = upsert_result(args.csv_path, row, CSV_FIELDS, CSV_KEY, auto_parse=False)
        action = "replaced" if replaced else "appended"
        print(f"{action} {row['dataset']} / {row['type']} / {row['model']} / {pool} -> {args.csv_path}")


if __name__ == "__main__":
    main()
