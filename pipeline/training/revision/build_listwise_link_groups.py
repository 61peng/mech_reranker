#!/usr/bin/env python3
"""Build listwise groups whose documents include the evidence link.

Each listwise candidate is matched to ``train_evidence_link.jsonl`` by the
query text and the evidence text. The document becomes ``[LINK] <link>`` plus
that text, and the system prompt is the text-link instruction. Candidates
without a link are dropped. A query that then has no positive or no negative
is dropped. Two percent of the remaining pair_ids are written to the val file.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.relation_bce import TEXT_LINK_INSTRUCTION, evidence_document  # noqa: E402

DEFAULT_LISTWISE = "data/pipeline_output/training/revision/listwise_rerank/train_reranker.jsonl"
DEFAULT_LINK = "data/pipeline_output/training/revision/evidence_relation_cls/train_evidence_link.jsonl"
DEFAULT_LINK_VAL = "data/pipeline_output/training/revision/evidence_relation_cls/val_evidence_link.jsonl"
DEFAULT_OUTPUT_DIR = "data/pipeline_output/training/revision/dual_task"


def normalize(text) -> str:
    return " ".join(str(text or "").split())


def iter_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def user_text(row) -> str:
    for message in row.get("messages") or []:
        if message.get("role") == "user":
            return message.get("content") or ""
    return ""


def parse_link_document(content: str):
    text = str(content or "")
    if text.startswith("[LINK] "):
        head, _, body = text.partition("\n")
        return normalize(head[len("[LINK] "):]), normalize(body)
    return "", normalize(text)


def index_links(paths):
    """Map (query, evidence text) to a link. Conflicting links are rejected."""
    found = {}
    ambiguous = set()
    n_rows = 0
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        for row in iter_jsonl(path):
            query = normalize(user_text(row))
            labeled = []
            for group in row.get("positive_messages") or []:
                labeled.append(group[0]["content"])
            for group in row.get("negative_messages") or []:
                labeled.append(group[0]["content"])
            for content in labeled:
                link, text = parse_link_document(content)
                n_rows += 1
                if not query or not text or not link:
                    continue
                key = (query, text)
                if key in ambiguous:
                    continue
                previous = found.get(key)
                if previous is None:
                    found[key] = link
                elif previous != link:
                    ambiguous.add(key)
                    found.pop(key, None)
    info = {"n_link_rows": n_rows, "n_keys": len(found), "n_ambiguous": len(ambiguous)}
    return found, ambiguous, info


def document_lists(row, key):
    docs = []
    for group in row.get(key) or []:
        if group and isinstance(group, list) and group[0].get("content"):
            docs.append(group[0]["content"])
    return docs


def convert_group(row, links, ambiguous):
    query = normalize(user_text(row))
    positives = []
    negatives = []
    dropped_missing = dropped_ambiguous = 0
    for label, source in ((True, "positive_messages"), (False, "negative_messages")):
        bucket = positives if label else negatives
        for content in document_lists(row, source):
            text = normalize(content)
            key = (query, text)
            if key in ambiguous:
                dropped_ambiguous += 1
                continue
            link = links.get(key)
            if not link:
                dropped_missing += 1
                continue
            bucket.append(evidence_document("", text, "text_link", link))
    return query, positives, negatives, dropped_missing, dropped_ambiguous


def swift_record(query, positives, negatives, metadata):
    return {
        "messages": [
            {"role": "system", "content": TEXT_LINK_INSTRUCTION},
            {"role": "user", "content": query},
        ],
        "positive_messages": [[{"role": "assistant", "content": doc}] for doc in positives],
        "negative_messages": [[{"role": "assistant", "content": doc}] for doc in negatives],
        "metadata": metadata,
    }


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Attach evidence links to listwise training groups.")
    parser.add_argument("--listwise_jsonl", default=DEFAULT_LISTWISE)
    parser.add_argument("--link_jsonl", default=DEFAULT_LINK)
    parser.add_argument(
        "--link_val_jsonl",
        default=DEFAULT_LINK_VAL,
        help="Pointwise val rows. Indexed only so held-out queries still find their links.",
    )
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    links, ambiguous, link_info = index_links([args.link_jsonl, args.link_val_jsonl])
    records = []
    n_queries = n_candidates = n_matched = 0
    n_missing = n_ambiguous_docs = n_groups_dropped = 0
    for row in iter_jsonl(args.listwise_jsonl):
        n_queries += 1
        query, positives, negatives, missing, n_conflict = convert_group(row, links, ambiguous)
        n_candidates += len(document_lists(row, "positive_messages")) + len(document_lists(row, "negative_messages"))
        n_missing += missing
        n_ambiguous_docs += n_conflict
        n_matched += len(positives) + len(negatives)
        if not positives or not negatives:
            n_groups_dropped += 1
            continue
        metadata = dict(row.get("metadata") or {})
        metadata.update({
            "num_positive": len(positives),
            "num_negative": len(negatives),
            "num_dropped_missing": missing,
            "num_dropped_ambiguous": n_conflict,
            "document": "text_link",
        })
        records.append(swift_record(query, positives, negatives, metadata))

    pair_ids = [row["metadata"].get("pair_id") for row in records]
    unique = list(dict.fromkeys(pair_ids))
    random.Random(args.seed).shuffle(unique)
    n_val = 0
    if args.val_ratio > 0 and len(unique) >= 2:
        n_val = min(max(int(round(len(unique) * args.val_ratio)), 1), len(unique) - 1)
    val_ids = set(unique[:n_val])
    train_rows = [row for row in records if row["metadata"].get("pair_id") not in val_ids]
    val_rows = [row for row in records if row["metadata"].get("pair_id") in val_ids]

    train_path = os.path.join(args.output_dir, "train.jsonl")
    val_path = os.path.join(args.output_dir, "val.jsonl")
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)
    summary = {
        **link_info,
        "n_listwise_queries": n_queries,
        "n_candidates": n_candidates,
        "n_matched": n_matched,
        "n_dropped_missing": n_missing,
        "n_dropped_ambiguous": n_ambiguous_docs,
        "n_groups_kept": len(records),
        "n_groups_dropped": n_groups_dropped,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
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
