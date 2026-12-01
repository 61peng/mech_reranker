#!/usr/bin/env python3
"""One listwise row per test query, same schema as swift's val_dataset.jsonl.

Every candidate stays in the row, including cross-type negatives. The prompt
matches ``generate_qwen_sametype_data.py``. ``pair_id`` and ``evidence_ids``
keep the original evidence order for ranking eval.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.build_prompt import INSTRUCTION, build_doc_text, build_query_text  # noqa: E402


def to_row(sample):
    query = build_query_text(sample)
    if not query:
        return None
    positives = []
    negatives = []
    positive_ids = []
    negative_ids = []
    for evidence in sample.get("evidences") or []:
        if not isinstance(evidence, dict):
            continue
        document = build_doc_text(evidence)
        if not document:
            continue
        message = [{"role": "assistant", "content": document}]
        if evidence.get("label"):
            positives.append(message)
            positive_ids.append(evidence.get("evidence_id"))
        else:
            negatives.append(message)
            negative_ids.append(evidence.get("evidence_id"))
    if not positives and not negatives:
        return None
    return {
        "messages": [
            {"role": "system", "content": INSTRUCTION.strip()},
            {"role": "user", "content": query},
        ],
        "positive_messages": positives,
        "negative_messages": negatives,
        "pair_id": sample.get("pair_id"),
        "metadata": {
            "pair_id": sample.get("pair_id"),
            "evidence_ids": positive_ids + negative_ids,
        },
    }, len(positives), len(positive_ids) + len(negative_ids)


def main():
    parser = argparse.ArgumentParser(description="Build listwise-prompt rows for the full test set.")
    parser.add_argument(
        "--input",
        default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl",
    )
    parser.add_argument(
        "--output",
        default="data/pipeline_output/training/revision/listwise_rerank/test.jsonl",
    )
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    n_queries = n_rows = n_pos = n_docs = n_dropped = 0
    with open(args.input, encoding="utf-8") as src, open(args.output, "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            sample = json.loads(line)
            n_queries += 1
            built = to_row(sample)
            if built is None:
                n_dropped += 1
                continue
            row, n_positive, n_kept = built
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_rows += 1
            n_pos += n_positive
            n_docs += n_kept
    print(f"queries in: {n_queries}")
    print(f"queries out: {n_rows}  documents: {n_docs}  positive: {n_pos}  negative: {n_docs - n_pos}")
    print(f"dropped queries: {n_dropped}")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
