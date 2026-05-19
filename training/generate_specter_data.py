#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build contrastive/retrieval training sets from evidence-retrieval jsonl.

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
  1) flat_evidences.jsonl
  2) query_doc_pairs.jsonl
  3) query_doc_triplets.jsonl
  4) evidence_triplets.jsonl

Notes:
- If evidence has cluster_id / chain_id / group_id, it will be used.
- Otherwise, all positive evidences under the same query are treated as one pseudo-cluster.
"""

import os
import json
import math
import random
import argparse
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict
from itertools import combinations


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


def build_query_text(sample: Dict[str, Any]) -> str:
    pair_text = sample.get("pair_text", None)
    if pair_text is not None and str(pair_text).strip():
        return str(pair_text).strip()

    link = str(sample.get("link", "")).strip()
    cause = str(sample.get("cause_aspect", "")).strip()
    effect = str(sample.get("effect_aspect", "")).strip()
    return f"[LINK] {link} [CAUSE] {cause} [EFFECT] {effect}".strip()


def build_doc_text(ev: Dict[str, Any]) -> str:
    statement = ev.get("statement", None)
    if statement is not None and str(statement).strip():
        return str(statement).strip()

    # fallback
    parts = []
    for k in ["statement", "original_context", "type"]:
        v = ev.get(k, None)
        if v is not None and str(v).strip():
            parts.append(f"{k}: {v}")
    return "\n".join(parts).strip()


def get_cluster_id(ev: Dict[str, Any]) -> Optional[str]:
    """
    Optional cluster/group identifier. If missing, return None.
    """
    for key in ["cluster_id", "cluster", "group_id", "chain_id", "evidence_cluster"]:
        if key in ev and ev[key] is not None and str(ev[key]).strip():
            return str(ev[key]).strip()
    return None


def sample_combinations(items: List[Any], max_pairs: int, rng: random.Random) -> List[Tuple[Any, Any]]:
    if len(items) < 2:
        return []
    all_pairs = list(combinations(items, 2))
    if len(all_pairs) <= max_pairs:
        return all_pairs
    return rng.sample(all_pairs, max_pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True, help="Path to raw input jsonl")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save processed datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_neg_per_pos", type=int, default=8,
                        help="Max query-level negatives sampled for each positive")
    parser.add_argument("--max_pos_pairs_per_query", type=int, default=100,
                        help="Max positive evidence-evidence pairs sampled per query/cluster")
    parser.add_argument("--max_neg_pairs_per_anchor", type=int, default=4,
                        help="Max negative evidence pairs sampled for each anchor evidence")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rng = random.Random(args.seed)

    raw_data = load_jsonl(args.input_jsonl)

    flat_rows: List[Dict[str, Any]] = []
    query_doc_pairs: List[Dict[str, Any]] = []
    query_doc_triplets: List[Dict[str, Any]] = []
    evidence_triplets: List[Dict[str, Any]] = []

    num_queries = 0
    num_skipped_queries = 0
    num_queries_with_cluster = 0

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
        cluster_to_pos = defaultdict(list)

        has_any_cluster = False

        # 1) flatten evidences
        for ev in evidences:
            doc_text = build_doc_text(ev)
            if not doc_text:
                continue

            evidence_id = ev.get("evidence_id", None)
            label = bool(ev.get("label", False))
            ev_type = str(ev.get("type", "")).strip()
            cluster_id = get_cluster_id(ev)
            if cluster_id is not None:
                has_any_cluster = True

            uid = f"{pair_id}::ev{evidence_id}"

            flat_item = {
                "uid": uid,
                "pair_id": pair_id,
                "doi": doi,
                "journal": journal,
                "link": link,
                "aspect_idx": aspect_idx,
                "query": query_text,
                "doc": doc_text,
                "label": int(label),
                "cluster_id": cluster_id,
                "evidence_id": evidence_id,
                "type": ev_type,
                "retrieved_rank": ev.get("retrieved_rank", None),
                "retrieved_score": ev.get("retrieved_score", None),
            }
            flat_rows.append(flat_item)

            # query-doc pairs (for retrieval-style training / pair classification)
            pair_item = {
                "pair_id": pair_id,
                "uid": uid,
                "query": query_text,
                "doc": doc_text,
                "label": int(label),
                "cluster_id": cluster_id,
                "doi": doi,
                "journal": journal,
            }
            query_doc_pairs.append(pair_item)

            if label:
                positives.append(flat_item)
                if cluster_id is not None:
                    cluster_to_pos[cluster_id].append(flat_item)
            else:
                negatives.append(flat_item)

        if not positives or not negatives:
            num_skipped_queries += 1
            continue

        if has_any_cluster:
            num_queries_with_cluster += 1

        # 2) query-doc triplets: anchor=query, positive=positive doc, negative=negative doc
        for pos in positives:
            neg_samples = negatives
            if len(neg_samples) > args.max_neg_per_pos:
                neg_samples = rng.sample(neg_samples, args.max_neg_per_pos)

            for neg in neg_samples:
                query_doc_triplets.append({
                    "pair_id": pair_id,
                    "anchor": query_text,
                    "positive": pos["doc"],
                    "negative": neg["doc"],
                    "positive_uid": pos["uid"],
                    "negative_uid": neg["uid"],
                    "positive_cluster_id": pos["cluster_id"],
                    "negative_cluster_id": neg["cluster_id"],
                    "doi": doi,
                    "journal": journal,
                })

        # 3) evidence triplets
        # If cluster ids exist -> use true same-cluster positives
        # Else -> fallback: all positives of the query are treated as one pseudo-cluster
        if has_any_cluster and len(cluster_to_pos) > 0:
            # same-cluster evidence pairs
            for cid, pos_list in cluster_to_pos.items():
                if len(pos_list) < 2:
                    continue

                pos_pairs = sample_combinations(pos_list, args.max_pos_pairs_per_query, rng)

                # negatives: other positive clusters + query negatives
                other_cluster_pos = []
                for ocid, olist in cluster_to_pos.items():
                    if ocid != cid:
                        other_cluster_pos.extend(olist)

                neg_pool = other_cluster_pos + negatives
                if not neg_pool:
                    continue

                for a, p in pos_pairs:
                    neg_samples = neg_pool
                    if len(neg_samples) > args.max_neg_pairs_per_anchor:
                        neg_samples = rng.sample(neg_samples, args.max_neg_pairs_per_anchor)

                    for n in neg_samples:
                        evidence_triplets.append({
                            "pair_id": pair_id,
                            "anchor": a["doc"],
                            "positive": p["doc"],
                            "negative": n["doc"],
                            "anchor_uid": a["uid"],
                            "positive_uid": p["uid"],
                            "negative_uid": n["uid"],
                            "anchor_cluster_id": cid,
                            "positive_cluster_id": cid,
                            "negative_cluster_id": n["cluster_id"],
                            "query": query_text,
                            "doi": doi,
                            "journal": journal,
                        })
        else:
            # fallback: treat all positives under the same query as one pseudo-cluster
            if len(positives) >= 2:
                pos_pairs = sample_combinations(positives, args.max_pos_pairs_per_query, rng)

                for a, p in pos_pairs:
                    neg_samples = negatives
                    if len(neg_samples) > args.max_neg_pairs_per_anchor:
                        neg_samples = rng.sample(neg_samples, args.max_neg_pairs_per_anchor)

                    for n in neg_samples:
                        evidence_triplets.append({
                            "pair_id": pair_id,
                            "anchor": a["doc"],
                            "positive": p["doc"],
                            "negative": n["doc"],
                            "anchor_uid": a["uid"],
                            "positive_uid": p["uid"],
                            "negative_uid": n["uid"],
                            "anchor_cluster_id": "__pseudo_positive_cluster__",
                            "positive_cluster_id": "__pseudo_positive_cluster__",
                            "negative_cluster_id": "__negative__",
                            "query": query_text,
                            "doi": doi,
                            "journal": journal,
                        })

    # save
    dump_jsonl(os.path.join(args.output_dir, "flat_evidences.jsonl"), flat_rows)
    dump_jsonl(os.path.join(args.output_dir, "query_doc_pairs.jsonl"), query_doc_pairs)
    dump_jsonl(os.path.join(args.output_dir, "query_doc_triplets.jsonl"), query_doc_triplets)
    dump_jsonl(os.path.join(args.output_dir, "evidence_triplets.jsonl"), evidence_triplets)

    summary = {
        "num_queries": num_queries,
        "num_skipped_queries": num_skipped_queries,
        "num_queries_with_cluster": num_queries_with_cluster,
        "num_flat_rows": len(flat_rows),
        "num_query_doc_pairs": len(query_doc_pairs),
        "num_query_doc_triplets": len(query_doc_triplets),
        "num_evidence_triplets": len(evidence_triplets),
        "config": {
            "seed": args.seed,
            "max_neg_per_pos": args.max_neg_per_pos,
            "max_pos_pairs_per_query": args.max_pos_pairs_per_query,
            "max_neg_pairs_per_anchor": args.max_neg_pairs_per_anchor,
        }
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()