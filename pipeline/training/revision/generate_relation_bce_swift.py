#!/usr/bin/env python3
"""Turn evidence-relation rows into one Swift pointwise reranker row each."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.relation_bce import INSTRUCTIONS, evidence_document  # noqa: E402


def split_pair_ids(pair_ids, val_ratio, rng):
    unique = list(dict.fromkeys(pair_ids))
    rng.shuffle(unique)
    if val_ratio <= 0 or len(unique) < 2:
        return set()
    n_val = int(round(len(unique) * val_ratio))
    n_val = min(max(n_val, 1), len(unique) - 1)
    return set(unique[:n_val])


def to_record(row, fields):
    document = evidence_document(
        row.get("evidence_relation"),
        row.get("evidence_text"),
        fields,
        row.get("evidence_link"),
    )
    target = " ".join(str(row.get("target_relation") or "").split())
    if not document or not target:
        return None
    messages = [
        {"role": "system", "content": INSTRUCTIONS[fields]},
        {"role": "user", "content": target},
    ]
    document_messages = [[{"role": "assistant", "content": document}]]
    label = bool(row.get("label"))
    return {
        "messages": messages,
        "positive_messages": document_messages if label else [],
        "negative_messages": [] if label else document_messages,
        "_positive": label,
    }


def main():
    parser = argparse.ArgumentParser(description="Build pointwise Swift rows for relation BCE.")
    parser.add_argument(
        "--input",
        default="data/pipeline_output/training/revision/evidence_relation_cls/train.jsonl",
    )
    parser.add_argument(
        "--output",
        default="data/pipeline_output/training/revision/evidence_relation_cls/train_pointwise.jsonl",
    )
    parser.add_argument(
        "--val_output",
        default="data/pipeline_output/training/revision/evidence_relation_cls/val_pointwise.jsonl",
    )
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fields",
        default="relation_text",
        choices=sorted(INSTRUCTIONS),
        help="relation_text: evidence relation plus text. text: evidence text only. text_link: link type plus text.",
    )
    args = parser.parse_args()

    pair_ids = []
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                pair_ids.append(json.loads(line).get("pair_id"))
    val_ids = split_pair_ids(pair_ids, args.val_ratio, random.Random(args.seed))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.val_output) or ".", exist_ok=True)
    n_train = n_val = n_pos = n_dropped = 0
    with open(args.input, encoding="utf-8") as src, open(args.output, "w", encoding="utf-8") as train_dst, open(
        args.val_output, "w", encoding="utf-8"
    ) as val_dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            record = to_record(row, args.fields)
            if record is None:
                n_dropped += 1
                continue
            positive = bool(record.pop("_positive"))
            dst = val_dst if row.get("pair_id") in val_ids else train_dst
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            if row.get("pair_id") in val_ids:
                n_val += 1
            else:
                n_train += 1
                n_pos += int(positive)
    print(f"Document fields: {args.fields}")
    print(f"Val queries: {len(val_ids)}")
    print(f"Train rows: {n_train}  positive: {n_pos}  negative: {n_train - n_pos}")
    print(f"Val rows: {n_val}")
    print(f"Dropped empty text: {n_dropped}")
    print(f"Saved train to: {args.output}")
    print(f"Saved val to: {args.val_output}")


if __name__ == "__main__":
    main()
