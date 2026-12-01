#!/usr/bin/env python3
"""Build a listwise reranker jsonl whose negatives share the query PSPP type.

Positives are all kept, including cross-type evidence. Negatives are drawn
only from evidence whose retrieved_link equals the query link, so type match
cannot separate the group. The loss is unchanged; only the group membership
changes.

The record format matches pipeline/training/generate_qwen_data.py.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.build_prompt import INSTRUCTION, build_doc_text, build_query_text  # noqa: E402


def norm_link(value) -> str:
    text = " ".join(str(value or "").split())
    if "→" not in text:
        return text
    left, right = text.split("→", 1)
    return f"{left.strip()} → {right.strip()}"


def dedup_texts(items):
    seen = set()
    kept = []
    for text, meta in items:
        key = " ".join(text.split()).strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append((text, meta))
    return kept


def to_record(query, positives, negatives, instruction, metadata):
    messages = []
    if instruction:
        messages.append({"role": "system", "content": instruction})
    messages.append({"role": "user", "content": query})
    return {
        "messages": messages,
        "positive_messages": [[{"role": "assistant", "content": doc}] for doc in positives],
        "negative_messages": [[{"role": "assistant", "content": doc}] for doc in negatives],
        "metadata": metadata,
    }


def convert_one(sample, max_negatives, rng):
    query = build_query_text(sample)
    if not query:
        return None, "empty_query"

    gold = norm_link(sample.get("link"))
    positives = []
    same_type_negatives = []
    for ev in sample.get("evidences") or []:
        if not isinstance(ev, dict):
            continue
        doc = build_doc_text(ev)
        if not doc:
            continue
        same_type = norm_link(ev.get("retrieved_link")) == gold
        if ev.get("label"):
            positives.append((doc, ev))
        elif same_type:
            same_type_negatives.append((doc, ev))

    positives = dedup_texts(positives)
    same_type_negatives = dedup_texts(same_type_negatives)
    n_cross_pos = sum(1 for _, ev in positives if norm_link(ev.get("retrieved_link")) != gold)
    if not positives or not same_type_negatives:
        return None, "no_pair"

    if max_negatives is not None and len(same_type_negatives) > max_negatives:
        chosen = rng.sample(same_type_negatives, max_negatives)
    else:
        chosen = list(same_type_negatives)
    rng.shuffle(chosen)

    rec = to_record(
        query,
        [text for text, _ in positives],
        [text for text, _ in chosen],
        INSTRUCTION.strip() or None,
        {
            "pair_id": sample.get("pair_id"),
            "doi": sample.get("doi"),
            "journal": sample.get("journal"),
            "link": sample.get("link"),
            "aspect_idx": sample.get("aspect_idx"),
            "num_original_evidences": sample.get("num_evidences"),
            "num_positive": len(positives),
            "num_cross_type_positive": n_cross_pos,
            "num_negative": len(chosen),
            "negative_pool": "same_query_link",
        },
    )
    return rec, None


def main():
    parser = argparse.ArgumentParser(description="Sample same-type negatives for listwise reranking.")
    parser.add_argument(
        "--input",
        default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl",
    )
    parser.add_argument(
        "--output",
        default="data/pipeline_output/training/revision/train_reranker_sametype.jsonl",
    )
    parser.add_argument("--max_negatives", type=int, default=50, help="<=0 keeps every same-type negative")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    max_negatives = None if args.max_negatives <= 0 else args.max_negatives
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    n_in = n_out = 0
    dropped = {"empty_query": 0, "no_pair": 0}
    n_pos = n_cross = n_neg = 0
    with open(args.input, encoding="utf-8") as src, open(args.output, "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            n_in += 1
            rec, reason = convert_one(json.loads(line), max_negatives, rng)
            if rec is None:
                dropped[reason] += 1
                continue
            dst.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out += 1
            meta = rec["metadata"]
            n_pos += meta["num_positive"]
            n_cross += meta["num_cross_type_positive"]
            n_neg += meta["num_negative"]

    print(f"Input queries: {n_in}")
    print(f"Output queries: {n_out}")
    print(f"Dropped empty query: {dropped['empty_query']}")
    print(f"Dropped without a same-type positive/negative pair: {dropped['no_pair']}")
    print(f"Positives: {n_pos} (cross-type {n_cross})")
    print(f"Negatives: {n_neg}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
