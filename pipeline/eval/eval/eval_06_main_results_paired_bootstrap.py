#!/usr/bin/env python3
"""Paired bootstrap 95% CI of improvement (new − base) for main results (06).

Resamples the **same query indices** for both systems each replicate, then
reports percentile CIs for the mean metric difference. Focus metrics are
nDCG@20 and R-Precision; Full and Same-PSPP (hardneg) pools are supported.

Writes: data/analysis/06_main_results_paired_bootstrap/
Consumed by: export_06_main_results_tables.py → results/revision/06_main_results/

  python -u pipeline/eval/eval/eval_06_main_results_paired_bootstrap.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.rerank_metrics import (  # noqa: E402
    METRIC_ORDER,
    format_pct,
    format_pct_delta,
    labels_for_record,
    metric_matrix_from_rows,
    metrics_for_labels,
    paired_bootstrap_delta,
)
from utils.same_pspp_eval import load_joined, pool_masks, query_metrics_for_pool  # noqa: E402

FOCUS_METRICS = ("nDCG@20", "R-Precision")
DEFAULT_TEST = "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
DEFAULT_OUT = "data/analysis/06_main_results_paired_bootstrap"

# stage-1 listwise LoRA (ablation) vs hardneg+samelink continue-train (ours)
DEFAULT_PAIRS = (
    {
        "size": "0.6B",
        "base": "data/pipeline_output/rerank/revision/ablation/test_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl",
        "new": "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_lora_hardneg_samelink_250.jsonl",
    },
    {
        "size": "4B",
        "base": "data/pipeline_output/rerank/revision/ablation/test_Qwen3-Reranker-4B_listwise_lora_735.jsonl",
        "new": "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-4B_listwise_lora_hardneg_samelink_224.jsonl",
    },
    {
        "size": "8B",
        "base": "data/pipeline_output/rerank/revision/ablation/test_Qwen3-Reranker-8B_listwise_lora_369.jsonl",
        "new": "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-8B_listwise_lora_hardneg_samelink_224.jsonl",
    },
)


def load_full_metric_map(jsonl_path: str, score_key: str = "") -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with open(jsonl_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            metrics = metrics_for_labels(labels_for_record(row, score_key=score_key))
            if metrics is None:
                continue
            out[row["pair_id"]] = metrics
    return out


def aligned_matrices(
    base_map: dict[str, dict[str, float]],
    new_map: dict[str, dict[str, float]],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    shared = sorted(set(base_map) & set(new_map))
    if not shared:
        raise ValueError("no shared pair_ids between base and new")
    base = metric_matrix_from_rows(base_map[pid] for pid in shared)
    new = metric_matrix_from_rows(new_map[pid] for pid in shared)
    return base, new, shared


def same_pspp_metric_map(pred_path: str, test_path: str, pool: str, score_key: str = ""):
    data = load_joined(pred_path, test_path, score_key=score_key)
    masks = pool_masks(data["labels"], data["same_mask"])
    rows, meta, kept = query_metrics_for_pool(
        data["labels"], data["scores"], masks[pool], pair_ids=data["pair_ids"]
    )
    return {pid: row for pid, row in zip(kept, rows)}, meta


def summarize_pair(
    size: str,
    setting: str,
    base_path: str,
    new_path: str,
    base_mat: np.ndarray,
    new_mat: np.ndarray,
    n_boot: int,
    seed: int,
    metrics: tuple[str, ...] = FOCUS_METRICS,
):
    summary, samples = paired_bootstrap_delta(base_mat, new_mat, n_boot=n_boot, seed=seed)
    focus = {name: summary[name] for name in metrics}
    return {
        "size": size,
        "setting": setting,
        "base": base_path,
        "new": new_path,
        "n_queries": int(base_mat.shape[0]),
        "n_boot": n_boot,
        "seed": seed,
        "ci": "paired percentile 2.5/97.5 on new-base",
        "metrics": focus,
        "all_metrics": summary,
        "samples": samples,
    }


def print_table(results: list[dict], metrics: tuple[str, ...] = FOCUS_METRICS):
    print()
    print("Paired bootstrap Δ (new − base), 95% CI; * = CI excludes 0")
    header = f"{'Setting':<12} {'Size':<5} {'Metric':<12} {'Δ':>7} {'95% CI':>21} {'sig':>4}"
    print(header)
    print("-" * len(header))
    for block in results:
        for name in metrics:
            row = block["metrics"][name]
            ci = f"[{format_pct_delta(row['ci95_low'])}, {format_pct_delta(row['ci95_high'])}]"
            sig = "*" if row["excludes_zero"] else ""
            print(
                f"{block['setting']:<12} {block['size']:<5} {name:<12} "
                f"{format_pct_delta(row['point']):>7} {ci:>21} {sig:>4}"
            )


def write_csv(path: Path, results: list[dict], metrics: tuple[str, ...] = FOCUS_METRICS):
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
        "base",
        "new",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for block in results:
            for name in metrics:
                row = block["metrics"][name]
                writer.writerow(
                    {
                        "setting": block["setting"],
                        "size": block["size"],
                        "metric": name,
                        "n_queries": block["n_queries"],
                        "n_boot": block["n_boot"],
                        "seed": block["seed"],
                        "delta_point": round(row["point"] * 100, 4),
                        "delta_boot_mean": round(row["boot_mean"] * 100, 4),
                        "delta_boot_std": round(row["boot_std"] * 100, 4),
                        "ci95_low": round(row["ci95_low"] * 100, 4),
                        "ci95_high": round(row["ci95_high"] * 100, 4),
                        "excludes_zero": int(row["excludes_zero"]),
                        "base": block["base"],
                        "new": block["new"],
                    }
                )


def write_markdown(path: Path, results: list[dict], metrics: tuple[str, ...] = FOCUS_METRICS):
    lines = [
        "# Paired bootstrap improvement (new − base)",
        "",
        "Same query indices are resampled for both systems each replicate. "
        "Values are percentage points. `*` means the 95% CI excludes 0.",
        "",
        "| Setting | Size | Metric | Δ | 95% CI | sig |",
        "|---|---|---|---:|---|---|",
    ]
    for block in results:
        for name in metrics:
            row = block["metrics"][name]
            ci = f"[{format_pct_delta(row['ci95_low'])}, {format_pct_delta(row['ci95_high'])}]"
            sig = "*" if row["excludes_zero"] else ""
            lines.append(
                f"| {block['setting']} | {block['size']} | {name} | "
                f"{format_pct_delta(row['point'])} | {ci} | {sig} |"
            )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Paired bootstrap CI of improvement.")
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test", default=DEFAULT_TEST)
    parser.add_argument("--pool", default="hardneg", choices=("strict", "hardneg"))
    parser.add_argument("--score-key", default="")
    parser.add_argument("--output-dir", default=DEFAULT_OUT)
    parser.add_argument(
        "--settings",
        default="full,same_pspp",
        help="Comma-separated: full,same_pspp",
    )
    args = parser.parse_args()
    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for pair in DEFAULT_PAIRS:
        size, base_path, new_path = pair["size"], pair["base"], pair["new"]
        if "full" in settings:
            base_map = load_full_metric_map(base_path, score_key=args.score_key)
            new_map = load_full_metric_map(new_path, score_key=args.score_key)
            base_mat, new_mat, shared = aligned_matrices(base_map, new_map)
            print(f"[full] {size}: {len(shared)} shared queries")
            block = summarize_pair(
                size, "full", base_path, new_path, base_mat, new_mat, args.n_boot, args.seed
            )
            np.savez_compressed(
                out_dir / f"full_{size}_delta_samples.npz",
                samples=block["samples"],
                metrics=np.asarray(METRIC_ORDER),
            )
            block.pop("samples")
            results.append(block)

        if "same_pspp" in settings:
            base_map, _ = same_pspp_metric_map(
                base_path, args.test, args.pool, score_key=args.score_key
            )
            new_map, _ = same_pspp_metric_map(
                new_path, args.test, args.pool, score_key=args.score_key
            )
            base_mat, new_mat, shared = aligned_matrices(base_map, new_map)
            print(f"[same_pspp/{args.pool}] {size}: {len(shared)} shared queries")
            block = summarize_pair(
                size,
                f"same_pspp_{args.pool}",
                base_path,
                new_path,
                base_mat,
                new_mat,
                args.n_boot,
                args.seed,
            )
            np.savez_compressed(
                out_dir / f"same_pspp_{args.pool}_{size}_delta_samples.npz",
                samples=block["samples"],
                metrics=np.asarray(METRIC_ORDER),
            )
            block.pop("samples")
            results.append(block)

    print_table(results)
    csv_path = out_dir / "paired_improvement_ci.csv"
    md_path = out_dir / "paired_improvement_ci.md"
    json_path = out_dir / "paired_improvement_ci.json"
    write_csv(csv_path, results)
    write_markdown(md_path, results)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            [{k: v for k, v in block.items() if k != "all_metrics"} | {"metrics": block["metrics"]} for block in results],
            handle,
            indent=2,
            ensure_ascii=False,
        )
        handle.write("\n")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
