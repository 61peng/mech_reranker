import os
import json
import argparse
from collections import defaultdict
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from tqdm import tqdm


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: List[Dict[str, Any]], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_label(x) -> bool:
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return bool(x)
    if isinstance(x, str):
        return x.lower() in {"true", "1", "yes", "positive"}
    return bool(x)


def get_evidence_text(ev: Dict[str, Any]) -> str:
    text = ev.get("statement", None)
    if text is None or not str(text).strip():
        text = ev.get("original_context", "")
    return str(text).strip()


def truncate_text(text: str, max_chars: int = 600) -> str:
    text = str(text).replace("\n", " ").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + " ..."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default="data/pipeline_output/retrieval/step5_build_dataset/revision/test.jsonl")
    parser.add_argument("--embedding_path", type=str, default="data/pipeline_output/retrieval/step6_false_negtive/test_relabel_probe/evidence_embeddings.npy")
    parser.add_argument("--meta_path", type=str, default="data/pipeline_output/retrieval/step6_false_negtive/test_relabel_probe/evidence_meta.jsonl")
    parser.add_argument("--output_path", type=str, default="data/pipeline_output/retrieval/step6_false_negtive/test/draft/test_099_dedup.jsonl")
    parser.add_argument("--log_path", type=str, default="data/pipeline_output/retrieval/step6_false_negtive/test_relabel_probe/test_099_dedup_log.jsonl")
    parser.add_argument("--log_csv_path", type=str, default="data/pipeline_output/retrieval/step6_false_negtive/test_relabel_probe/test_099_dedup_log.csv")
    parser.add_argument("--summary_csv_path", type=str, default="data/pipeline_output/retrieval/step6_false_negtive/test_relabel_probe/test_099_dedup_summary.csv")
    parser.add_argument("--threshold", type=float, default=0.99)
    parser.add_argument("--max_text_chars", type=int, default=600)
    args = parser.parse_args()

    print(f"Loading original test set from: {args.input_path}")
    rows = load_jsonl(args.input_path)

    print(f"Loading metadata from: {args.meta_path}")
    meta = load_jsonl(args.meta_path)

    print(f"Loading embeddings from: {args.embedding_path}")
    embs = np.load(args.embedding_path)

    assert len(meta) == embs.shape[0], (
        f"Metadata length {len(meta)} does not match embedding number {embs.shape[0]}"
    )

    # Group by row_idx so similarity is computed only within each query's top200
    group_by_row = defaultdict(list)
    for m in meta:
        group_by_row[int(m["row_idx"])].append(m)

    dedup_logs = []
    summary_logs = []

    total_deleted = 0
    affected_queries = set()

    for row_idx, items in tqdm(group_by_row.items(), desc="Deduplicating false negatives"):
        if row_idx >= len(rows):
            continue

        row = rows[row_idx]
        evidences = row.get("evidences", [])

        original_candidate_count = len(evidences)

        # Important: judge pos/neg from the original meta labels.
        # Do not use meta regenerated from test_099, or false negatives will already be True.
        pos_items = [x for x in items if int(x["label"]) == 1]
        neg_items = [x for x in items if int(x["label"]) == 0]

        if len(pos_items) == 0 or len(neg_items) == 0:
            summary_logs.append({
                "row_idx": row_idx,
                "pair_id": row.get("pair_id", f"row_{row_idx}"),
                "original_candidate_count": original_candidate_count,
                "deleted_count": 0,
                "final_candidate_count": original_candidate_count,
                "num_pos_in_meta": len(pos_items),
                "num_neg_in_meta": len(neg_items),
            })
            continue

        pos_indices = [int(x["global_idx"]) for x in pos_items]
        neg_indices = [int(x["global_idx"]) for x in neg_items]

        pos_embs = embs[pos_indices]
        neg_embs = embs[neg_indices]

        # embeddings are already normalized, so dot product equals cosine similarity
        sim_matrix = neg_embs @ pos_embs.T

        max_sims = sim_matrix.max(axis=1)
        max_pos_offsets = sim_matrix.argmax(axis=1)

        delete_ev_indices = set()
        query_deleted_count = 0

        for neg_i, neg_item in enumerate(neg_items):
            score = float(max_sims[neg_i])

            if score < args.threshold:
                continue

            ev_idx = int(neg_item["ev_idx"])

            if ev_idx >= len(evidences):
                continue

            # Only delete original negatives; skip if input_path already has label True
            if normalize_label(evidences[ev_idx].get("label", False)):
                continue

            matched_pos = pos_items[int(max_pos_offsets[neg_i])]
            matched_pos_ev_idx = int(matched_pos["ev_idx"])

            delete_ev_indices.add(ev_idx)

            log_record = {
                "row_idx": row_idx,
                "pair_id": row.get("pair_id", neg_item.get("pair_id")),
                "pair_text": row.get("pair_text", neg_item.get("pair_text")),
                "threshold": args.threshold,
                "score": score,

                "deleted_neg_ev_idx": ev_idx,
                "deleted_neg_evidence_id": neg_item.get("evidence_id"),
                "deleted_neg_retrieved_pair_id": neg_item.get("retrieved_pair_id"),
                "deleted_neg_retrieved_doi": neg_item.get("retrieved_doi"),
                "deleted_neg_text": get_evidence_text(evidences[ev_idx]),

                "matched_pos_ev_idx": matched_pos_ev_idx,
                "matched_pos_evidence_id": matched_pos.get("evidence_id"),
                "matched_pos_text": get_evidence_text(evidences[matched_pos_ev_idx])
                if matched_pos_ev_idx < len(evidences)
                else matched_pos.get("text", ""),

                "deleted_neg_text_short": truncate_text(
                    get_evidence_text(evidences[ev_idx]),
                    args.max_text_chars,
                ),
                "matched_pos_text_short": truncate_text(
                    get_evidence_text(evidences[matched_pos_ev_idx])
                    if matched_pos_ev_idx < len(evidences)
                    else matched_pos.get("text", ""),
                    args.max_text_chars,
                ),
            }

            dedup_logs.append(log_record)

        if delete_ev_indices:
            # Delete in one pass to avoid ev_idx shifts from deleting while iterating
            new_evidences = [
                ev for i, ev in enumerate(evidences)
                if i not in delete_ev_indices
            ]

            query_deleted_count = len(delete_ev_indices)
            total_deleted += query_deleted_count
            affected_queries.add(row_idx)

            row["evidences"] = new_evidences
            rows[row_idx] = row

        summary_logs.append({
            "row_idx": row_idx,
            "pair_id": row.get("pair_id", f"row_{row_idx}"),
            "original_candidate_count": original_candidate_count,
            "deleted_count": query_deleted_count,
            "final_candidate_count": len(rows[row_idx].get("evidences", [])),
            "num_pos_in_meta": len(pos_items),
            "num_neg_in_meta": len(neg_items),
        })

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.log_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.log_csv_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.summary_csv_path), exist_ok=True)

    save_jsonl(rows, args.output_path)
    save_jsonl(dedup_logs, args.log_path)

    pd.DataFrame(dedup_logs).to_csv(args.log_csv_path, index=False)
    pd.DataFrame(summary_logs).to_csv(args.summary_csv_path, index=False)

    print("=" * 80)
    print(f"Threshold: {args.threshold}")
    print(f"Deleted false-negative duplicates: {total_deleted}")
    print(f"Affected queries: {len(affected_queries)}")
    print(f"Saved deduplicated test set to: {args.output_path}")
    print(f"Saved JSONL log to: {args.log_path}")
    print(f"Saved CSV log to: {args.log_csv_path}")
    print(f"Saved summary CSV to: {args.summary_csv_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()