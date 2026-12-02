import os
import json
import argparse
import random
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


def save_jsonl(records: List[Dict[str, Any]], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def truncate_text(text: str, max_chars: int = 500) -> str:
    text = str(text).replace("\n", " ").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + " ..."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding_path", type=str, default="data/pipeline_output/retrieval/step6_false_negtive/test_relabel_probe/evidence_embeddings.npy")
    parser.add_argument("--meta_path", type=str, default="data/pipeline_output/retrieval/step6_false_negtive/test_relabel_probe/evidence_meta.jsonl")
    parser.add_argument("--output_dir", type=str, default="data/pipeline_output/retrieval/step6_false_negtive/test_relabel_probe/candidates")

    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.96, 0.97, 0.98, 0.99],
    )
    parser.add_argument("--min_save_threshold", type=float, default=0.96)
    parser.add_argument("--sample_per_threshold", type=int, default=20)
    parser.add_argument("--max_text_chars", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)

    embs = np.load(args.embedding_path)
    meta = load_jsonl(args.meta_path)

    assert len(meta) == embs.shape[0], (
        f"Metadata length {len(meta)} does not match embedding number {embs.shape[0]}"
    )

    # Group by query
    group_by_row = defaultdict(list)
    for m in meta:
        group_by_row[m["row_idx"]].append(m)

    all_candidates = []

    for row_idx, items in tqdm(group_by_row.items(), desc="Computing pos-neg similarities"):
        pos_items = [x for x in items if int(x["label"]) == 1]
        neg_items = [x for x in items if int(x["label"]) == 0]

        if len(pos_items) == 0 or len(neg_items) == 0:
            continue

        pos_indices = [x["global_idx"] for x in pos_items]
        neg_indices = [x["global_idx"] for x in neg_items]

        pos_embs = embs[pos_indices]
        neg_embs = embs[neg_indices]

        # embeddings are already normalized, so dot product equals cosine
        sim_matrix = neg_embs @ pos_embs.T

        max_sims = sim_matrix.max(axis=1)
        max_pos_offsets = sim_matrix.argmax(axis=1)

        for i, neg_item in enumerate(neg_items):
            score = float(max_sims[i])
            if score < args.min_save_threshold:
                continue

            matched_pos = pos_items[int(max_pos_offsets[i])]

            record = {
                "row_idx": row_idx,
                "pair_id": neg_item.get("pair_id"),
                "pair_text": neg_item.get("pair_text"),

                "neg_global_idx": neg_item.get("global_idx"),
                "neg_ev_idx": neg_item.get("ev_idx"),
                "neg_evidence_id": neg_item.get("evidence_id"),
                "neg_retrieved_pair_id": neg_item.get("retrieved_pair_id"),
                "neg_retrieved_doi": neg_item.get("retrieved_doi"),
                "neg_text": neg_item.get("text"),

                "matched_pos_global_idx": matched_pos.get("global_idx"),
                "matched_pos_ev_idx": matched_pos.get("ev_idx"),
                "matched_pos_evidence_id": matched_pos.get("evidence_id"),
                "matched_pos_text": matched_pos.get("text"),

                "max_pos_similarity": score,
            }

            all_candidates.append(record)

    all_candidates = sorted(
        all_candidates,
        key=lambda x: x["max_pos_similarity"],
        reverse=True,
    )

    # 1. Save all candidates
    candidates_jsonl = os.path.join(args.output_dir, "candidates_all.jsonl")
    save_jsonl(all_candidates, candidates_jsonl)

    candidates_csv = os.path.join(args.output_dir, "candidates_all.csv")
    pd.DataFrame(all_candidates).to_csv(candidates_csv, index=False)

    # 2. Count hits under different thresholds
    summary = []
    for th in args.thresholds:
        hit_candidates = [x for x in all_candidates if x["max_pos_similarity"] >= th]
        hit_query_ids = set(x["row_idx"] for x in hit_candidates)

        summary.append({
            "threshold": th,
            "num_relabel_candidates": len(hit_candidates),
            "num_affected_queries": len(hit_query_ids),
            "avg_candidates_per_affected_query": (
                len(hit_candidates) / len(hit_query_ids) if len(hit_query_ids) > 0 else 0.0
            ),
        })

    summary_df = pd.DataFrame(summary)
    summary_csv = os.path.join(args.output_dir, "threshold_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    # 3. Save readable JSON per threshold
    candidates_by_threshold = {}

    for th in args.thresholds:
        hit_candidates = [x for x in all_candidates if x["max_pos_similarity"] >= th]

        readable = []
        for x in hit_candidates:
            readable.append({
                "score": round(x["max_pos_similarity"], 4),
                "pair_id": x["pair_id"],
                "pair_text": truncate_text(x["pair_text"], args.max_text_chars),

                "negative_evidence": {
                    "ev_idx": x["neg_ev_idx"],
                    "evidence_id": x["neg_evidence_id"],
                    "retrieved_pair_id": x["neg_retrieved_pair_id"],
                    "text": truncate_text(x["neg_text"], args.max_text_chars),
                },

                "matched_positive_evidence": {
                    "ev_idx": x["matched_pos_ev_idx"],
                    "evidence_id": x["matched_pos_evidence_id"],
                    "text": truncate_text(x["matched_pos_text"], args.max_text_chars),
                },
            })

        candidates_by_threshold[str(th)] = readable

    by_th_path = os.path.join(args.output_dir, "candidates_by_threshold.json")
    with open(by_th_path, "w", encoding="utf-8") as f:
        json.dump(candidates_by_threshold, f, ensure_ascii=False, indent=2)

    # 4. Random sample per threshold for manual review
    review_samples = {}

    for th in args.thresholds:
        hit_candidates = [x for x in all_candidates if x["max_pos_similarity"] >= th]

        if len(hit_candidates) <= args.sample_per_threshold:
            sampled = hit_candidates
        else:
            sampled = random.sample(hit_candidates, args.sample_per_threshold)

        readable_samples = []
        for x in sampled:
            readable_samples.append({
                "score": round(x["max_pos_similarity"], 4),
                "pair_id": x["pair_id"],
                "pair_text": truncate_text(x["pair_text"], args.max_text_chars),

                "negative_to_check": {
                    "ev_idx": x["neg_ev_idx"],
                    "evidence_id": x["neg_evidence_id"],
                    "retrieved_pair_id": x["neg_retrieved_pair_id"],
                    "text": truncate_text(x["neg_text"], args.max_text_chars),
                },

                "matched_existing_positive": {
                    "ev_idx": x["matched_pos_ev_idx"],
                    "evidence_id": x["matched_pos_evidence_id"],
                    "text": truncate_text(x["matched_pos_text"], args.max_text_chars),
                },

                "manual_decision": "",
                "notes": "",
            })

        review_samples[str(th)] = readable_samples

    sample_path = os.path.join(args.output_dir, "review_samples.json")
    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump(review_samples, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Threshold summary:")
    print(summary_df.to_string(index=False))
    print("-" * 80)
    print(f"Saved threshold summary to: {summary_csv}")
    print(f"Saved all candidates JSONL to: {candidates_jsonl}")
    print(f"Saved all candidates CSV to: {candidates_csv}")
    print(f"Saved candidates by threshold to: {by_th_path}")
    print(f"Saved review samples to: {sample_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()