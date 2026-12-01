#!/usr/bin/env python3
"""Fuse Stage-1 reranker probabilities with relation-BCE logits.

``final_score = logit(P_rank) + score_re``. Both terms are log P(yes) - log P(no).
The rank file stores P(yes). Probabilities saved as 1 are one nat above the
largest finite logit in that file, because the stored value has saturated.
A missing relation score stays 0. Exact ties are broken by a seeded shuffle,
not by retrieved rank.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from typing import Dict, List


def load_by_pair(path: str) -> Dict[str, dict]:
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pair_id = row["pair_id"]
            if pair_id in rows:
                raise ValueError(f"duplicate pair_id in {path}: {pair_id}")
            rows[pair_id] = row
    return rows


def finite_logit_cap(rank_rows: Dict[str, dict]) -> float:
    cap = 0.0
    found = False
    for row in rank_rows.values():
        for item in row["results"]:
            prob = float(item["score"])
            if 0.0 < prob < 1.0:
                cap = max(cap, math.log(prob / (1.0 - prob)))
                found = True
    if not found:
        raise ValueError("rank file has no probability strictly between 0 and 1")
    return cap


def rank_logit(prob: float, cap: float) -> float:
    if prob >= 1.0:
        return cap + 1.0
    if prob <= 0.0:
        return -cap - 1.0
    return math.log(prob / (1.0 - prob))


def fuse_query(rank_row: dict, relation_row: dict, cap: float, seed: int) -> dict:
    relation_scores = {}
    for item in relation_row["results"]:
        relation_scores[item["evidence_id"]] = float(item.get("score_re", item.get("score", 0.0)))
    rng = random.Random(f"{seed}\0{rank_row['pair_id']}")
    fused: List[dict] = []
    for item in rank_row["results"]:
        evidence_id = item["evidence_id"]
        score_lora = rank_logit(float(item["score"]), cap)
        score_re = relation_scores.get(evidence_id, 0.0)
        fused.append({
            "evidence_id": evidence_id,
            "label": bool(item.get("label", False)),
            "score_lora": score_lora,
            "score_re": score_re,
            "final_score": score_lora + score_re,
            "tie_break": rng.random(),
        })
    fused.sort(key=lambda row: (row["final_score"], row["tie_break"]), reverse=True)
    for rank, row in enumerate(fused, start=1):
        row.pop("tie_break")
        row["rank"] = rank
    return {"pair_id": rank_row["pair_id"], "results": fused}


def main():
    parser = argparse.ArgumentParser(description="Add relation-BCE logits to Stage-1 reranker logits.")
    parser.add_argument(
        "--rank_jsonl",
        default="data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl",
    )
    parser.add_argument(
        "--relation_jsonl",
        default="data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_relation_bce_lora_47041.jsonl",
    )
    parser.add_argument(
        "--output",
        default="data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_735_relation_bce_47041.jsonl",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rank_rows = load_by_pair(args.rank_jsonl)
    relation_rows = load_by_pair(args.relation_jsonl)
    missing_queries = sorted(set(rank_rows) - set(relation_rows))
    if missing_queries:
        raise ValueError(f"relation file is missing {len(missing_queries)} pair_ids, first {missing_queries[0]}")
    cap = finite_logit_cap(rank_rows)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    n_missing_evidence = n_saturated = n_results = 0
    with open(args.output, "w", encoding="utf-8") as handle:
        for pair_id, rank_row in rank_rows.items():
            relation_ids = {item["evidence_id"] for item in relation_rows[pair_id]["results"]}
            for item in rank_row["results"]:
                n_results += 1
                if float(item["score"]) >= 1.0 or float(item["score"]) <= 0.0:
                    n_saturated += 1
                if item["evidence_id"] not in relation_ids:
                    n_missing_evidence += 1
            fused = fuse_query(rank_row, relation_rows[pair_id], cap, args.seed)
            handle.write(json.dumps(fused, ensure_ascii=False) + "\n")

    print(f"Queries: {len(rank_rows)}")
    print(f"Candidates: {n_results}")
    print(f"Finite logit cap: {cap:.6f}; saturated rank scores: {n_saturated}")
    print(f"Candidates missing a relation score: {n_missing_evidence}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
