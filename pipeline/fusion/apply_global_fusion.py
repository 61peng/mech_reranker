#!/usr/bin/env python3
"""Apply a trained global fusion weight.

``final_score = z(s_E) + lambda * z(s_RE)`` inside each query. ``lambda`` is
read from the JSON written by ``train_global_fusion.py``. This is separate
from ``fuse_relation_bce.py``, which adds the two raw logits with weight 1.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.fusion.fuse_relation_bce import load_by_pair  # noqa: E402
from pipeline.fusion.global_fusion import align_queries, fused_record, infer_kind  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Write z-score fusion scores with a fixed learned lambda.")
    parser.add_argument("--rank_jsonl", required=True)
    parser.add_argument("--relation_jsonl", required=True)
    parser.add_argument("--fusion_json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rank_kind", choices=["auto", "prob", "logit"], default="auto")
    parser.add_argument("--relation_kind", choices=["auto", "prob", "logit"], default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.fusion_json, encoding="utf-8") as handle:
        fusion = json.load(handle)
    lam = float(fusion["lambda"])
    rank_rows = load_by_pair(args.rank_jsonl)
    relation_rows = load_by_pair(args.relation_jsonl)
    rank_kind = infer_kind(rank_rows) if args.rank_kind == "auto" else args.rank_kind
    relation_kind = infer_kind(relation_rows) if args.relation_kind == "auto" else args.relation_kind
    queries, meta = align_queries(rank_rows, relation_rows, rank_kind, relation_kind)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        for query in queries:
            handle.write(json.dumps(fused_record(query, lam, args.seed), ensure_ascii=False) + "\n")
    print(f"lambda={lam:.6f}")
    print(f"Rank scores: {rank_kind}; relation scores: {relation_kind}")
    print(f"Queries: {meta['n_queries']}")
    print(f"Candidates missing a relation score: {meta['n_missing_relation']}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
