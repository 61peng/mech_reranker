#!/usr/bin/env python3
"""Evidence-text pointwise rows with a per-sample BCE weight.

Every evidence stays in the file. A positive keeps one shared weight. A
negative whose link equals the query link is weighted twice a cross-link
negative. The positive weight is set so the total positive mass still matches
the total negative mass. The weight is stored in ``positive_channel`` or
``negative_channel`` and read by ``utils/pointwise_reranker_collator.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.training.revision.generate_evidence_relation_cls import normalize_link  # noqa: E402
from pipeline.training.revision.generate_relation_bce_swift import split_pair_ids  # noqa: E402
from utils.relation_bce import EVIDENCE_TEXT_INSTRUCTION, evidence_document  # noqa: E402

DEFAULT_INPUT = "data/pipeline_output/training/revision/evidence_relation_cls/train.jsonl"
DEFAULT_OUTPUT_DIR = "data/pipeline_output/training/revision/evidence_text_weighted"
SAME_LINK_WEIGHT = 2.0
CROSS_LINK_WEIGHT = 1.0


def query_link(pair_id) -> str:
    parts = str(pair_id or "").split("__")
    if len(parts) < 2:
        return ""
    return normalize_link(parts[1])


def sample_weight(row) -> float:
    if row.get("label"):
        return None
    if normalize_link(row.get("evidence_link")) == query_link(row.get("pair_id")):
        return SAME_LINK_WEIGHT
    return CROSS_LINK_WEIGHT


def to_record(row, positive_weight: float):
    document = evidence_document(row.get("evidence_relation"), row.get("evidence_text"), "text")
    target = " ".join(str(row.get("target_relation") or "").split())
    if not document or not target:
        return None
    label = bool(row.get("label"))
    weight = positive_weight if label else sample_weight(row)
    document_messages = [[{"role": "assistant", "content": document}]]
    record = {
        "messages": [
            {"role": "system", "content": EVIDENCE_TEXT_INSTRUCTION},
            {"role": "user", "content": target},
        ],
        "positive_messages": document_messages if label else [],
        "negative_messages": [] if label else document_messages,
    }
    channel = [f"{weight:.6f}"]
    if label:
        record["positive_channel"] = channel
    else:
        record["negative_channel"] = channel
    return record


def main():
    parser = argparse.ArgumentParser(description="Build weighted evidence-text pointwise rows.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = []
    pair_ids = []
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(row)
            pair_ids.append(row.get("pair_id"))
    val_ids = split_pair_ids(pair_ids, args.val_ratio, random.Random(args.seed))

    n_pos = n_same = n_cross = 0
    for row in rows:
        if row.get("pair_id") in val_ids:
            continue
        weight = sample_weight(row)
        if weight is None:
            n_pos += 1
        elif weight == SAME_LINK_WEIGHT:
            n_same += 1
        else:
            n_cross += 1
    if n_pos == 0:
        raise SystemExit("no positive training rows")
    positive_weight = (SAME_LINK_WEIGHT * n_same + CROSS_LINK_WEIGHT * n_cross) / n_pos

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "train.jsonl")
    val_path = os.path.join(args.output_dir, "val.jsonl")
    n_train = n_val = n_dropped = 0
    with open(train_path, "w", encoding="utf-8") as train_dst, open(val_path, "w", encoding="utf-8") as val_dst:
        for row in rows:
            record = to_record(row, positive_weight)
            if record is None:
                n_dropped += 1
                continue
            dst = val_dst if row.get("pair_id") in val_ids else train_dst
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            if row.get("pair_id") in val_ids:
                n_val += 1
            else:
                n_train += 1

    summary = {
        "input": args.input,
        "fields": "text",
        "same_link_weight": SAME_LINK_WEIGHT,
        "cross_link_weight": CROSS_LINK_WEIGHT,
        "positive_weight": positive_weight,
        "n_train": n_train,
        "n_train_positive": n_pos,
        "n_train_same_link_negative": n_same,
        "n_train_cross_link_negative": n_cross,
        "n_val": n_val,
        "n_val_queries": len(val_ids),
        "n_dropped": n_dropped,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "train_path": train_path,
        "val_path": val_path,
    }
    meta_path = os.path.join(args.output_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
