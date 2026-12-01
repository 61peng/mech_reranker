#!/usr/bin/env python3
"""Build a listwise jsonl whose negatives are ordered hard, then regular.

Scores come from the trained listwise LoRA. Within each query, a negative is
hard when its score is strictly above the lowest positive. Hard negatives are
written first. Training samples from that prefix and from the remaining
negatives. ``--same_link_hard`` keeps only hard negatives with the query link
in that prefix.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.training.revision.generate_qwen_sametype_data import norm_link  # noqa: E402
from pipeline.training.revision.listwise_hardneg_sampling import group_key  # noqa: E402
from utils.build_prompt import INSTRUCTION, build_doc_text, build_query_text  # noqa: E402


def score_map(row):
    return {item.get("evidence_id"): item for item in row.get("results") or []}


def split_candidates(sample, scored):
    query = build_query_text(sample)
    positives = []
    positive_scores = []
    negatives = []
    for evidence in sample.get("evidences") or []:
        if not isinstance(evidence, dict):
            continue
        document = build_doc_text(evidence)
        if not document:
            continue
        item = scored.get(evidence.get("evidence_id")) or {}
        score = item.get("score")
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = None
        if evidence.get("label"):
            positives.append(document)
            if score is not None and not item.get("missing"):
                positive_scores.append(score)
        else:
            same_link = norm_link(evidence.get("retrieved_link")) == norm_link(sample.get("link"))
            negatives.append((document, score, evidence.get("evidence_id"), bool(item.get("missing")), same_link))
    return query, positives, positive_scores, negatives


def to_row(sample, scored, same_link_hard=False, hard_only=False):
    query, positives, positive_scores, negatives = split_candidates(sample, scored)
    if not query or not positives or not negatives:
        return None
    threshold = min(positive_scores) if positive_scores else None
    hard = []
    easy = []
    for document, score, evidence_id, missing, same_link in negatives:
        is_hard = threshold is not None and score is not None and not missing and score > threshold
        if is_hard and (not same_link_hard or same_link):
            hard.append((score, evidence_id, document))
        else:
            easy.append((evidence_id, document))
    hard.sort(key=lambda item: (-item[0], item[1] if item[1] is not None else -1))
    easy.sort(key=lambda item: item[0] if item[0] is not None else -1)
    hard_docs = [item[2] for item in hard]
    easy_docs = [] if hard_only else [item[1] for item in easy]
    if not hard_docs:
        return None
    ordered = hard_docs + easy_docs
    return {
        "messages": [
            {"role": "system", "content": INSTRUCTION.strip()},
            {"role": "user", "content": query},
        ],
        "positive_messages": [[{"role": "assistant", "content": doc}] for doc in positives],
        "negative_messages": [[{"role": "assistant", "content": doc}] for doc in ordered],
        "pair_id": sample.get("pair_id"),
        "metadata": {
            "pair_id": sample.get("pair_id"),
            "num_positive": len(positives),
            "num_hard_negative": len(hard_docs),
            "num_easy_negative": len(easy_docs),
            "hard_threshold": threshold,
            "group_key": group_key(query, positives, ordered),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Order listwise negatives into a hard pool and a regular pool.")
    parser.add_argument(
        "--train",
        default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl",
    )
    parser.add_argument(
        "--scores",
        default="data/pipeline_output/training/revision/fusion/hidden/train_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl",
    )
    parser.add_argument(
        "--output",
        default="data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg.jsonl",
    )
    parser.add_argument(
        "--index",
        default="data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_index.json",
    )
    parser.add_argument(
        "--same_link_hard",
        action="store_true",
        help="Keep only hard negatives whose retrieved_link matches the query link. Other negatives stay in the random pool.",
    )
    parser.add_argument(
        "--hard_only",
        action="store_true",
        help="Drop the regular negative pool. Queries with no hard negatives are skipped.",
    )
    args = parser.parse_args()

    scores = {}
    with open(args.scores, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            scores[row["pair_id"]] = score_map(row)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.index) or ".", exist_ok=True)
    index = {}
    n_in = n_out = n_missing_score = 0
    n_pos = n_hard = n_easy = 0
    hard_short = hard_empty = 0
    with open(args.train, encoding="utf-8") as src, open(args.output, "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            sample = json.loads(line)
            n_in += 1
            pair_id = sample.get("pair_id")
            scored = scores.get(pair_id)
            if scored is None:
                n_missing_score += 1
                continue
            row = to_row(
                sample,
                scored,
                same_link_hard=args.same_link_hard,
                hard_only=args.hard_only,
            )
            if row is None:
                n_missing_score += 1
                continue
            meta = row["metadata"]
            key = meta["group_key"]
            if key in index and index[key] != meta["num_hard_negative"]:
                raise RuntimeError(f"group key collision for {pair_id}")
            index[key] = meta["num_hard_negative"]
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_out += 1
            n_pos += meta["num_positive"]
            n_hard += meta["num_hard_negative"]
            n_easy += meta["num_easy_negative"]
            hard_short += int(meta["num_hard_negative"] < 5)
            hard_empty += int(meta["num_hard_negative"] == 0)

    with open(args.index, "w", encoding="utf-8") as handle:
        json.dump(index, handle)
    print(f"train queries: {n_in}")
    print(f"written queries: {n_out}")
    print(f"skipped: {n_missing_score}")
    print(f"positives: {n_pos}")
    print(f"hard negatives: {n_hard}")
    print(f"regular negatives: {n_easy}")
    print(f"queries with fewer than 5 hard negatives: {hard_short}")
    print(f"queries with no hard negatives: {hard_empty}")
    print(f"saved: {args.output}")
    print(f"index: {args.index}")


if __name__ == "__main__":
    main()
