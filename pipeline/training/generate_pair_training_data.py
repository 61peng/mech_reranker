#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build pair-only training data for evidence retrieval.

Input:
  A jsonl file where each line is one query item, e.g.
  {
    "pair_id": "...",
    "pair_text": "...",
    "evidences": [
      {"statement": "...", "label": true, "evidence_id": 0, ...},
      ...
    ]
  }

Outputs:
  1) balanced_query_doc_pairs.jsonl
     - pointwise training pairs after query-level negative sampling

  2) listwise_groups.jsonl
     - one line per query, containing grouped candidates for listwise/groupwise training

  3) summary.json

Notes:
- Keeps all positive evidences for each query.
- Negatives are sampled per query, either by:
    a) neg_per_pos * num_positives
    b) max_negatives_per_query
- This file only uses pair-related construction logic.
"""

import os
import sys
# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
import json
import random
import argparse
from typing import Dict, Any, List, Optional
from collections import defaultdict
from utils.build_prompt import build_query_text, build_doc_text


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"Invalid JSON on line {line_idx} of {path}: {e}")
    return data


def dump_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")




def get_cluster_id(ev: Dict[str, Any]) -> Optional[str]:
    for key in ["cluster_id", "cluster", "group_id", "chain_id", "evidence_cluster"]:
        if key in ev and ev[key] is not None and str(ev[key]).strip():
            return str(ev[key]).strip()
    return None


def make_pair_item(
    sample: Dict[str, Any],
    ev: Dict[str, Any],
    query_text: str,
    doc_text: str,
) -> Dict[str, Any]:
    pair_id = str(sample.get("pair_id", "")).strip()
    doi = str(sample.get("doi", "")).strip()
    journal = str(sample.get("journal", "")).strip()
    evidence_id = ev.get("evidence_id", None)
    label = int(bool(ev.get("label", False)))
    cluster_id = get_cluster_id(ev)

    uid = f"{pair_id}::ev{evidence_id}"

    return {
        "pair_id": pair_id,
        "uid": uid,
        "query": query_text,
        "doc": doc_text,
        "label": label,
        "cluster_id": cluster_id,
        "doi": doi,
        "journal": journal,
        "evidence_id": evidence_id,
        "type": str(ev.get("type", "")).strip(),
        "retrieved_rank": ev.get("retrieved_rank", None),
        "retrieved_score": ev.get("retrieved_score", None),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="data/pipeline_output/retrieval/step5_build_dataset/revision/train.jsonl",
        help="Path to raw input jsonl",
    )
    parser.add_argument("--output_dir", type=str, default="data/pipeline_output/training/biencoder_pairs", help="Directory to save processed datasets")
    parser.add_argument("--seed", type=int, default=42)

    # balanced pointwise sampling
    parser.add_argument("--neg_per_pos", type=int, default=8,
                        help="Number of negatives sampled per positive for each query")
    parser.add_argument("--max_negatives_per_query", type=int, default=64,
                        help="Upper bound of sampled negatives per query")
    parser.add_argument("--max_positives_per_query", type=int, default=-1,
                        help="If > 0, sample at most this many positives per query")

    # listwise/groupwise output
    parser.add_argument("--max_listwise_candidates", type=int, default=64,
                        help="Maximum number of candidates retained in each listwise group")
    parser.add_argument("--listwise_neg_strategy", type=str, default="ratio",
                        choices=["balanced", "all", "ratio"],
                        help="How to keep negatives in listwise groups")
    parser.add_argument("--listwise_neg_per_pos", type=int, default=8,
                        help="Used when listwise_neg_strategy=ratio")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rng = random.Random(args.seed)

    raw_data = load_jsonl(args.input_jsonl)

    balanced_pairs: List[Dict[str, Any]] = []
    listwise_groups: List[Dict[str, Any]] = []

    num_queries = 0
    num_skipped_queries = 0
    total_pos = 0
    total_neg = 0
    total_sampled_neg = 0

    for sample in raw_data:
        num_queries += 1

        pair_id = str(sample.get("pair_id", "")).strip()
        doi = str(sample.get("doi", "")).strip()
        journal = str(sample.get("journal", "")).strip()
        link = str(sample.get("link", "")).strip()
        aspect_idx = sample.get("aspect_idx", None)

        query_text = build_query_text(sample)
        evidences = sample.get("evidences", [])

        if not evidences:
            num_skipped_queries += 1
            continue

        positives = []
        negatives = []

        for ev in evidences:
            doc_text = build_doc_text(ev)
            if not doc_text:
                continue

            item = make_pair_item(sample, ev, query_text, doc_text)
            if item["label"] == 1:
                positives.append(item)
            else:
                negatives.append(item)

        if len(positives) == 0 or len(negatives) == 0:
            num_skipped_queries += 1
            continue

        total_pos += len(positives)
        total_neg += len(negatives)

        # -------------------------
        # 1) balanced pointwise pairs
        # -------------------------
        
        sampled_pos = positives

        num_neg_needed = min(
            len(negatives),
            min(len(sampled_pos) * args.neg_per_pos, args.max_negatives_per_query)
        )

        sampled_neg = rng.sample(negatives, num_neg_needed) if len(negatives) > num_neg_needed else negatives
        total_sampled_neg += len(sampled_neg)

        balanced_pairs.extend(sampled_pos)
        balanced_pairs.extend(sampled_neg)

        # -------------------------
        # 2) listwise/groupwise data
        # -------------------------
        if args.listwise_neg_strategy == "all":
            lw_neg = negatives
        elif args.listwise_neg_strategy == "balanced":
            max_neg = min(
                len(negatives),
                max(1, args.max_listwise_candidates - len(positives))
            )
            lw_neg = rng.sample(negatives, max_neg) if len(negatives) > max_neg else negatives
        else:  # ratio
            max_neg = min(
                len(negatives),
                len(positives) * args.listwise_neg_per_pos
            )
            lw_neg = rng.sample(negatives, max_neg) if len(negatives) > max_neg else negatives

        candidates = positives + lw_neg

        if len(candidates) > args.max_listwise_candidates:
            # Prefer keeping all positives, then truncate negatives
            pos_keep = positives
            remaining = args.max_listwise_candidates - len(pos_keep)
            if remaining < 0:
                pos_keep = rng.sample(positives, args.max_listwise_candidates)
                neg_keep = []
            else:
                neg_keep = lw_neg[:remaining]
            candidates = pos_keep + neg_keep

        # Shuffle to avoid the model learning fixed position bias
        rng.shuffle(candidates)

        group = {
            "pair_id": pair_id,
            "query": query_text,
            "doi": doi,
            "journal": journal,
            "link": link,
            "aspect_idx": aspect_idx,
            "num_positives": len(positives),
            "num_negatives": len(negatives),
            "group_size": len(candidates),
            "candidates": [
                {
                    "uid": x["uid"],
                    "doc": x["doc"],
                    "label": x["label"],
                    "cluster_id": x["cluster_id"],
                    "evidence_id": x["evidence_id"],
                    "type": x["type"],
                    "retrieved_rank": x["retrieved_rank"],
                    "retrieved_score": x["retrieved_score"],
                }
                for x in candidates
            ]
        }
        listwise_groups.append(group)

    summary = {
        "num_queries": num_queries,
        "num_skipped_queries": num_skipped_queries,
        "num_balanced_pairs": len(balanced_pairs),
        "num_listwise_groups": len(listwise_groups),
        "total_positives_raw": total_pos,
        "total_negatives_raw": total_neg,
        "total_negatives_sampled_for_pointwise": total_sampled_neg,
        "config": {
            "seed": args.seed,
            "neg_per_pos": args.neg_per_pos,
            "max_negatives_per_query": args.max_negatives_per_query,
            "max_positives_per_query": args.max_positives_per_query,
            "max_listwise_candidates": args.max_listwise_candidates,
            "listwise_neg_strategy": args.listwise_neg_strategy,
            "listwise_neg_per_pos": args.listwise_neg_per_pos,
        }
    }

    dump_jsonl(os.path.join(args.output_dir, "balanced_query_doc_pairs.jsonl"), balanced_pairs)
    dump_jsonl(os.path.join(args.output_dir, "listwise_groups.jsonl"), listwise_groups)

    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()