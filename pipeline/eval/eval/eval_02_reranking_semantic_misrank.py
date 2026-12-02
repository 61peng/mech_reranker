#!/usr/bin/env python3
"""Strict Same-PSPP table: all-pair pairwise + misrank-query listwise.

Left: all same-type pairs — Embedding / Stage1 / Stage2 pairwise accuracy.
Right: queries with emb(neg) >= emb(pos) — Strict nDCG@20 & R-Precision
for Stage1 / Stage2, with paired-bootstrap Δ CI.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, HERE)

from eval_02_reranking_semantic_misrank_lib import (  # noqa: E402
    collect_pairwise_rows,
    summarize_main_table,
)

DEFAULT_TEST = "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
DEFAULT_OUT = "data/analysis/02_reranking_semantic_misrank"
DEFAULT_PAIRS = (
    {
        "size": "0.6B",
        "stage1": "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl",
        "stage2": "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_lora_hardneg_samelink_250.jsonl",
    },
    {
        "size": "4B",
        "stage1": "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-4B_listwise_lora_735.jsonl",
        "stage2": "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-4B_listwise_lora_hardneg_samelink_224.jsonl",
    },
    {
        "size": "8B",
        "stage1": "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-8B_listwise_lora_369.jsonl",
        "stage2": "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-8B_listwise_lora_hardneg_samelink_224.jsonl",
    },
)


def fmt_pct(x: float) -> str:
    return f"{100.0 * x:.2f}"


def fmt_delta(x: float) -> str:
    return f"{100.0 * x:+.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", default=DEFAULT_TEST)
    parser.add_argument("--output-dir", default=DEFAULT_OUT)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--score-key", default="")
    parser.add_argument("--sizes", default="0.6B,4B,8B")
    args = parser.parse_args()

    want = {s.strip() for s in args.sizes.split(",") if s.strip()}
    pairs = [p for p in DEFAULT_PAIRS if p["size"] in want]
    if not pairs:
        raise SystemExit(f"no sizes matched: {args.sizes}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    print(
        f"{'Size':<5} {'Emb':>7} {'S1':>7} {'S2':>7} | "
        f"{'Nmisq':>5} "
        f"{'nDCG1':>7} {'nDCG2':>7} {'ΔnDCG':>8} "
        f"{'RP1':>7} {'RP2':>7} {'ΔRP':>8}"
    )
    print("-" * 90)

    for pair in pairs:
        rows = collect_pairwise_rows(
            args.test,
            {"stage1": pair["stage1"], "stage2": pair["stage2"]},
            score_key=args.score_key,
        )
        summary = summarize_main_table(
            rows,
            pair["stage1"],
            pair["stage2"],
            args.test,
            score_key=args.score_key,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        summary["size"] = pair["size"]
        summary["stage1_path"] = pair["stage1"]
        summary["stage2_path"] = pair["stage2"]
        summaries.append(summary)

        ap = summary["all_pairwise"]
        nd = summary["misrank_listwise"]["metrics"]["nDCG@20"]
        rp = summary["misrank_listwise"]["metrics"]["R-Precision"]
        print(
            f"{pair['size']:<5} "
            f"{fmt_pct(ap['embedding']['mean']):>7} "
            f"{fmt_pct(ap['stage1']['mean']):>7} "
            f"{fmt_pct(ap['stage2']['mean']):>7} | "
            f"{summary['n_queries_misrank']:>5} "
            f"{fmt_pct(nd['stage1']['mean']):>7} "
            f"{fmt_pct(nd['stage2']['mean']):>7} "
            f"{fmt_delta(nd['delta_s2_minus_s1']['point']):>8} "
            f"{fmt_pct(rp['stage1']['mean']):>7} "
            f"{fmt_pct(rp['stage2']['mean']):>7} "
            f"{fmt_delta(rp['delta_s2_minus_s1']['point']):>8}"
        )

    csv_path = out_dir / "semantic_misrank_correction.csv"
    fields = [
        "size",
        "n_queries_all",
        "n_all_pairs",
        "emb_acc",
        "all_stage1",
        "all_stage2",
        "n_queries_misrank",
        "n_misrank_pairs",
        "mis_ndcg_stage1",
        "mis_ndcg_stage2",
        "mis_ndcg_delta",
        "mis_ndcg_ci95_low",
        "mis_ndcg_ci95_high",
        "mis_ndcg_excludes_zero",
        "mis_rp_stage1",
        "mis_rp_stage2",
        "mis_rp_delta",
        "mis_rp_ci95_low",
        "mis_rp_ci95_high",
        "mis_rp_excludes_zero",
        "n_boot",
        "seed",
        "stage1_path",
        "stage2_path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for s in summaries:
            nd = s["misrank_listwise"]["metrics"]["nDCG@20"]
            rp = s["misrank_listwise"]["metrics"]["R-Precision"]
            dnd = nd["delta_s2_minus_s1"]
            drp = rp["delta_s2_minus_s1"]
            ap = s["all_pairwise"]
            writer.writerow(
                {
                    "size": s["size"],
                    "n_queries_all": s["n_queries_all"],
                    "n_all_pairs": s["n_all_pairs"],
                    "emb_acc": round(100.0 * ap["embedding"]["mean"], 4),
                    "all_stage1": round(100.0 * ap["stage1"]["mean"], 4),
                    "all_stage2": round(100.0 * ap["stage2"]["mean"], 4),
                    "n_queries_misrank": s["n_queries_misrank"],
                    "n_misrank_pairs": s["n_misrank_pairs"],
                    "mis_ndcg_stage1": round(100.0 * nd["stage1"]["mean"], 4),
                    "mis_ndcg_stage2": round(100.0 * nd["stage2"]["mean"], 4),
                    "mis_ndcg_delta": round(100.0 * dnd["point"], 4),
                    "mis_ndcg_ci95_low": round(100.0 * dnd["ci95_low"], 4),
                    "mis_ndcg_ci95_high": round(100.0 * dnd["ci95_high"], 4),
                    "mis_ndcg_excludes_zero": int(dnd["excludes_zero"]),
                    "mis_rp_stage1": round(100.0 * rp["stage1"]["mean"], 4),
                    "mis_rp_stage2": round(100.0 * rp["stage2"]["mean"], 4),
                    "mis_rp_delta": round(100.0 * drp["point"], 4),
                    "mis_rp_ci95_low": round(100.0 * drp["ci95_low"], 4),
                    "mis_rp_ci95_high": round(100.0 * drp["ci95_high"], 4),
                    "mis_rp_excludes_zero": int(drp["excludes_zero"]),
                    "n_boot": s["n_boot"],
                    "seed": s["seed"],
                    "stage1_path": s["stage1_path"],
                    "stage2_path": s["stage2_path"],
                }
            )

    md_path = out_dir / "semantic_misrank_correction.md"
    lines = [
        "# Semantic misrank (Strict Same-PSPP)",
        "",
        "Left: pairwise accuracy on all same-type pairs "
        "(`score(pos) > score(neg)`; Embedding uses `retrieved_score`).",
        "Right: Strict-pool **nDCG@20 / R-Precision** on queries that contain "
        "at least one embedding-misranked pair (`emb(neg) >= emb(pos)`). "
        "Δ CI = paired bootstrap over those queries.",
        "",
        "| Model size | All same-type pairs: Embedding accuracy | Stage 1 | Stage 2 | "
        "Misrank queries: nDCG@20 S1 | S2 | Δ nDCG (95% CI) | "
        "R-Precision S1 | S2 | Δ R-P (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for s in summaries:
        ap = s["all_pairwise"]
        nd = s["misrank_listwise"]["metrics"]["nDCG@20"]
        rp = s["misrank_listwise"]["metrics"]["R-Precision"]
        dnd = nd["delta_s2_minus_s1"]
        drp = rp["delta_s2_minus_s1"]

        def ci_cell(d):
            text = (
                f"{fmt_delta(d['point'])} "
                f"[{fmt_delta(d['ci95_low'])}, {fmt_delta(d['ci95_high'])}]"
            )
            if d["excludes_zero"]:
                text += " *"
            return text

        lines.append(
            f"| {s['size']} | {fmt_pct(ap['embedding']['mean'])} | "
            f"{fmt_pct(ap['stage1']['mean'])} | {fmt_pct(ap['stage2']['mean'])} | "
            f"{fmt_pct(nd['stage1']['mean'])} | {fmt_pct(nd['stage2']['mean'])} | "
            f"{ci_cell(dnd)} | "
            f"{fmt_pct(rp['stage1']['mean'])} | {fmt_pct(rp['stage2']['mean'])} | "
            f"{ci_cell(drp)} |"
        )
    lines.append("")
    lines.append(
        "Queries (all / misrank): "
        + ", ".join(
            f"{s['size']} {s['n_queries_all']}/{s['n_queries_misrank']}" for s in summaries
        )
        + ". Pairs (all / misrank-defining): "
        + ", ".join(f"{s['size']} {s['n_all_pairs']}/{s['n_misrank_pairs']}" for s in summaries)
        + "."
    )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    json_path = out_dir / "semantic_misrank_correction.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summaries, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
