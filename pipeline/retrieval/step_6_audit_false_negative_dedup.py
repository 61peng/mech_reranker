"""
Audit the paper's false-negative near-duplicate dedup (threshold = 0.99).

Does NOT change the filtering strategy or invent a new threshold for reporting.
Reads the original test set + embeddings/meta used for dedup, and the
already-produced test_099_dedup artifacts, then writes audit tables:

  - per-query: pos / tentative-neg before & after; #deleted at 0.99
  - deleted items enriched with retrieval rank / PSPP (link) / same-DOI flags
  - stratified counts by similarity bin, retrieved_rank bin, PSPP link type

Default paths assume data lives under dataset/step6_false_negtive/.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


SIM_BINS = [
    (0.00, 0.80, "[0.00, 0.80)"),
    (0.80, 0.90, "[0.80, 0.90)"),
    (0.90, 0.95, "[0.90, 0.95)"),
    (0.95, 0.97, "[0.95, 0.97)"),
    (0.97, 0.99, "[0.97, 0.99)"),
    (0.99, 1.01, "[0.99, 1.00]"),  # paper dedup band
]

RANK_BINS = [
    (1, 1, "rank=1"),
    (2, 5, "rank=2-5"),
    (6, 10, "rank=6-10"),
    (11, 20, "rank=11-20"),
    (21, 50, "rank=21-50"),
    (51, 10**9, "rank>=51"),
]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_label(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return bool(x)
    if isinstance(x, str):
        return x.lower() in {"true", "1", "yes", "positive"}
    return bool(x)


def normalize_link(link: Any) -> str:
    if link is None:
        return ""
    link = str(link).strip().replace("->", "→")
    link = " ".join(link.split())
    link = link.replace(" → ", "→").replace("→", " → ")
    return " ".join(link.split())


def sim_bin_label(score: float) -> str:
    for lo, hi, name in SIM_BINS:
        if lo <= score < hi:
            return name
    return "other"


def rank_bin_label(rank: Optional[int]) -> str:
    if rank is None:
        return "rank=missing"
    for lo, hi, name in RANK_BINS:
        if lo <= rank <= hi:
            return name
    return "rank=missing"


def count_pos_neg(evidences: List[Dict[str, Any]]) -> Tuple[int, int]:
    n_pos = sum(1 for ev in evidences if normalize_label(ev.get("label", False)))
    n_neg = len(evidences) - n_pos
    return n_pos, n_neg


def parse_args():
    root = "data/pipeline_output/retrieval/step6_false_negtive"
    probe = os.path.join(root, "test_relabel_probe")
    parser = argparse.ArgumentParser(
        description="Audit 0.99 near-duplicate dedup without changing the filter."
    )
    parser.add_argument("--original_test", type=str, default="data/pipeline_output/retrieval/step5_build_dataset/revision/test.jsonl")
    parser.add_argument(
        "--dedup_test",
        type=str,
        default=os.path.join(root, "test_099_dedup.jsonl"),
    )
    parser.add_argument(
        "--embedding_path",
        type=str,
        default=os.path.join(probe, "evidence_embeddings.npy"),
    )
    parser.add_argument(
        "--meta_path",
        type=str,
        default=os.path.join(probe, "evidence_meta.jsonl"),
    )
    parser.add_argument(
        "--dedup_log",
        type=str,
        default=os.path.join(probe, "test_099_dedup_log.jsonl"),
    )
    parser.add_argument(
        "--dedup_summary",
        type=str,
        default=os.path.join(probe, "test_099_dedup_summary.csv"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(root, "audit"),
    )
    parser.add_argument("--threshold", type=float, default=0.99)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading original test: {args.original_test}")
    original = load_jsonl(args.original_test)
    print(f"Loading dedup test: {args.dedup_test}")
    deduped = load_jsonl(args.dedup_test)
    assert len(original) == len(deduped), (
        f"Row count mismatch: original={len(original)} dedup={len(deduped)}"
    )

    print(f"Loading meta: {args.meta_path}")
    meta = load_jsonl(args.meta_path)
    print(f"Loading embeddings: {args.embedding_path}")
    embs = np.load(args.embedding_path)
    assert len(meta) == embs.shape[0]

    print(f"Loading existing dedup log: {args.dedup_log}")
    dedup_log = load_jsonl(args.dedup_log)
    existing_summary = pd.read_csv(args.dedup_summary)

    # Index original evidences by (row_idx, ev_idx) for rank / link / doi
    ev_lookup: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for row_idx, row in enumerate(original):
        for ev_idx, ev in enumerate(row.get("evidences", [])):
            ev_lookup[(row_idx, ev_idx)] = ev

    # Group meta by query
    group_by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for m in meta:
        group_by_row[int(m["row_idx"])].append(m)

    # Recompute max_pos_sim for EVERY tentative negative (audit distribution).
    # Also verify which ones meet the paper threshold (>= 0.99).
    all_neg_records: List[Dict[str, Any]] = []
    deleted_from_recompute: List[Dict[str, Any]] = []

    for row_idx, items in tqdm(group_by_row.items(), desc="Scoring neg→pos max sim"):
        if row_idx >= len(original):
            continue
        row = original[row_idx]
        query_link = normalize_link(row.get("link"))
        query_doi = row.get("doi", "")
        query_journal = row.get("journal", "")
        pair_id = row.get("pair_id", f"row_{row_idx}")

        pos_items = [x for x in items if int(x["label"]) == 1]
        neg_items = [x for x in items if int(x["label"]) == 0]
        if not pos_items or not neg_items:
            continue

        pos_indices = [int(x["global_idx"]) for x in pos_items]
        neg_indices = [int(x["global_idx"]) for x in neg_items]
        sim_matrix = embs[neg_indices] @ embs[pos_indices].T
        max_sims = sim_matrix.max(axis=1)
        max_pos_offsets = sim_matrix.argmax(axis=1)

        for i, neg_item in enumerate(neg_items):
            score = float(max_sims[i])
            matched_pos = pos_items[int(max_pos_offsets[i])]
            ev_idx = int(neg_item["ev_idx"])
            src = ev_lookup.get((row_idx, ev_idx), {})
            retrieved_rank = src.get("retrieved_rank", neg_item.get("retrieved_rank"))
            retrieved_link = normalize_link(
                src.get("retrieved_link", neg_item.get("retrieved_link"))
            )
            retrieved_doi = src.get("retrieved_doi", neg_item.get("retrieved_doi"))
            retrieved_pair_id = src.get(
                "retrieved_pair_id", neg_item.get("retrieved_pair_id")
            )
            retrieved_score = src.get("retrieved_score")

            rec = {
                "row_idx": row_idx,
                "pair_id": pair_id,
                "journal": query_journal,
                "query_link": query_link,
                "query_doi": query_doi,
                "ev_idx": ev_idx,
                "evidence_id": src.get("evidence_id", neg_item.get("evidence_id")),
                "max_pos_similarity": score,
                "sim_bin": sim_bin_label(score),
                "meets_paper_threshold_0.99": score >= args.threshold,
                "matched_pos_ev_idx": int(matched_pos["ev_idx"]),
                "matched_pos_evidence_id": matched_pos.get("evidence_id"),
                "retrieved_rank": retrieved_rank,
                "retrieved_rank_bin": rank_bin_label(
                    int(retrieved_rank) if retrieved_rank is not None else None
                ),
                "retrieved_score": retrieved_score,
                "retrieved_pair_id": retrieved_pair_id,
                "retrieved_doi": retrieved_doi,
                "retrieved_link": retrieved_link,
                "same_doi_as_query": bool(
                    retrieved_doi and query_doi and retrieved_doi == query_doi
                ),
                "same_pspp_as_query": bool(
                    retrieved_link and query_link and retrieved_link == query_link
                ),
            }
            all_neg_records.append(rec)
            if score >= args.threshold:
                deleted_from_recompute.append(rec)

    # Per-query before/after from original vs dedup files (+ log counts)
    deleted_count_by_row = Counter(int(x["row_idx"]) for x in dedup_log)
    per_query_rows = []
    for row_idx, (before, after) in enumerate(zip(original, deduped)):
        assert before.get("pair_id") == after.get("pair_id"), (
            f"pair_id mismatch at row {row_idx}"
        )
        bevs = before.get("evidences", [])
        aevs = after.get("evidences", [])
        n_pos_b, n_neg_b = count_pos_neg(bevs)
        n_pos_a, n_neg_a = count_pos_neg(aevs)
        n_del = int(deleted_count_by_row.get(row_idx, 0))
        # sanity: positives should be unchanged under dedup
        per_query_rows.append(
            {
                "row_idx": row_idx,
                "pair_id": before.get("pair_id"),
                "doi": before.get("doi"),
                "journal": before.get("journal"),
                "link": normalize_link(before.get("link")),
                "n_candidates_before": len(bevs),
                "n_pos_before": n_pos_b,
                "n_tentative_neg_before": n_neg_b,
                "n_deleted_at_0.99": n_del,
                "n_candidates_after": len(aevs),
                "n_pos_after": n_pos_a,
                "n_tentative_neg_after": n_neg_a,
                "pos_unchanged": n_pos_b == n_pos_a,
                "neg_delta_matches_deleted": (n_neg_b - n_neg_a) == n_del,
            }
        )

    per_query_df = pd.DataFrame(per_query_rows)
    all_neg_df = pd.DataFrame(all_neg_records)

    # Enrich existing dedup log with rank / PSPP from original evidences
    enriched_deleted = []
    for item in dedup_log:
        row_idx = int(item["row_idx"])
        ev_idx = int(item["deleted_neg_ev_idx"])
        src = ev_lookup.get((row_idx, ev_idx), {})
        query_link = normalize_link(original[row_idx].get("link"))
        query_doi = original[row_idx].get("doi", "")
        retrieved_link = normalize_link(src.get("retrieved_link"))
        retrieved_doi = src.get("retrieved_doi")
        rank = src.get("retrieved_rank")
        enriched = dict(item)
        enriched.update(
            {
                "journal": original[row_idx].get("journal"),
                "query_link": query_link,
                "query_doi": query_doi,
                "retrieved_rank": rank,
                "retrieved_rank_bin": rank_bin_label(
                    int(rank) if rank is not None else None
                ),
                "retrieved_score": src.get("retrieved_score"),
                "retrieved_link": retrieved_link,
                "retrieved_doi": retrieved_doi,
                "sim_bin": sim_bin_label(float(item["score"])),
                "same_doi_as_query": bool(
                    retrieved_doi and query_doi and retrieved_doi == query_doi
                ),
                "same_pspp_as_query": bool(
                    retrieved_link and query_link and retrieved_link == query_link
                ),
            }
        )
        enriched_deleted.append(enriched)
    deleted_df = pd.DataFrame(enriched_deleted)

    # ---- stratified stats (paper threshold fixed) ----
    sim_order = [name for _, _, name in SIM_BINS] + ["other"]
    rank_order = [name for _, _, name in RANK_BINS] + ["rank=missing"]

    stats_sim = (
        all_neg_df.groupby("sim_bin", dropna=False)
        .agg(
            n_tentative_neg=("ev_idx", "count"),
            n_ge_threshold=("meets_paper_threshold_0.99", "sum"),
            n_queries=("row_idx", "nunique"),
        )
        .reset_index()
    )
    stats_sim["sim_bin"] = pd.Categorical(
        stats_sim["sim_bin"], categories=sim_order, ordered=True
    )
    stats_sim = stats_sim.sort_values("sim_bin")
    stats_sim["pct_of_all_tentative_neg"] = (
        stats_sim["n_tentative_neg"] / max(len(all_neg_df), 1) * 100.0
    )

    # Deleted (from paper log) by sim / rank / PSPP
    def deleted_group_stats(df: pd.DataFrame, key: str, order: Optional[List[str]] = None):
        g = (
            df.groupby(key, dropna=False)
            .agg(
                n_deleted=("score", "count"),
                n_queries_affected=("row_idx", "nunique"),
                mean_score=("score", "mean"),
                median_score=("score", "median"),
                pct_same_doi=("same_doi_as_query", "mean"),
                pct_same_pspp=("same_pspp_as_query", "mean"),
            )
            .reset_index()
        )
        if order is not None:
            g[key] = pd.Categorical(g[key], categories=order, ordered=True)
            g = g.sort_values(key)
        g["pct_of_deleted"] = g["n_deleted"] / max(len(df), 1) * 100.0
        g["pct_same_doi"] = g["pct_same_doi"] * 100.0
        g["pct_same_pspp"] = g["pct_same_pspp"] * 100.0
        return g

    stats_deleted_sim = deleted_group_stats(deleted_df, "sim_bin", sim_order)
    stats_deleted_rank = deleted_group_stats(deleted_df, "retrieved_rank_bin", rank_order)
    stats_deleted_query_link = deleted_group_stats(deleted_df, "query_link")
    stats_deleted_retrieved_link = deleted_group_stats(deleted_df, "retrieved_link")

    # Cross-tab: query PSPP × retrieved PSPP among deleted
    crosstab = pd.crosstab(
        deleted_df["query_link"],
        deleted_df["retrieved_link"],
        margins=True,
    )

    # All tentative neg by rank / PSPP (context for FN risk below 0.99)
    stats_all_rank = (
        all_neg_df.groupby("retrieved_rank_bin", dropna=False)
        .agg(
            n_tentative_neg=("ev_idx", "count"),
            n_ge_threshold=("meets_paper_threshold_0.99", "sum"),
            mean_max_pos_sim=("max_pos_similarity", "mean"),
        )
        .reset_index()
    )
    stats_all_rank["retrieved_rank_bin"] = pd.Categorical(
        stats_all_rank["retrieved_rank_bin"], categories=rank_order, ordered=True
    )
    stats_all_rank = stats_all_rank.sort_values("retrieved_rank_bin")
    stats_all_rank["pct_ge_threshold_within_bin"] = (
        stats_all_rank["n_ge_threshold"]
        / stats_all_rank["n_tentative_neg"].clip(lower=1)
        * 100.0
    )

    stats_all_query_link = (
        all_neg_df.groupby("query_link", dropna=False)
        .agg(
            n_tentative_neg=("ev_idx", "count"),
            n_ge_threshold=("meets_paper_threshold_0.99", "sum"),
            mean_max_pos_sim=("max_pos_similarity", "mean"),
        )
        .reset_index()
        .sort_values("n_tentative_neg", ascending=False)
    )
    stats_all_query_link["pct_ge_threshold_within_link"] = (
        stats_all_query_link["n_ge_threshold"]
        / stats_all_query_link["n_tentative_neg"].clip(lower=1)
        * 100.0
    )

    # Global summary (honest: paper strategy only)
    n_queries = len(per_query_df)
    n_deleted_log = len(deleted_df)
    n_deleted_recompute = int(all_neg_df["meets_paper_threshold_0.99"].sum())
    summary = {
        "strategy": "delete tentative negatives with max cosine sim to known positives >= 0.99",
        "threshold": args.threshold,
        "n_queries": n_queries,
        "n_candidates_before_total": int(per_query_df["n_candidates_before"].sum()),
        "n_pos_before_total": int(per_query_df["n_pos_before"].sum()),
        "n_tentative_neg_before_total": int(per_query_df["n_tentative_neg_before"].sum()),
        "n_deleted_at_0.99_from_log": n_deleted_log,
        "n_deleted_at_0.99_from_recompute": n_deleted_recompute,
        "n_queries_affected": int((per_query_df["n_deleted_at_0.99"] > 0).sum()),
        "pct_queries_affected": float((per_query_df["n_deleted_at_0.99"] > 0).mean() * 100.0),
        "n_candidates_after_total": int(per_query_df["n_candidates_after"].sum()),
        "n_pos_after_total": int(per_query_df["n_pos_after"].sum()),
        "n_tentative_neg_after_total": int(per_query_df["n_tentative_neg_after"].sum()),
        "pct_tentative_neg_deleted": float(
            n_deleted_log / max(int(per_query_df["n_tentative_neg_before"].sum()), 1) * 100.0
        ),
        "all_queries_pos_unchanged": bool(per_query_df["pos_unchanged"].all()),
        "all_queries_neg_delta_matches_deleted": bool(
            per_query_df["neg_delta_matches_deleted"].all()
        ),
        "deleted_pct_same_doi_as_query": float(deleted_df["same_doi_as_query"].mean() * 100.0)
        if len(deleted_df)
        else 0.0,
        "deleted_pct_same_pspp_as_query": float(deleted_df["same_pspp_as_query"].mean() * 100.0)
        if len(deleted_df)
        else 0.0,
        "note": (
            "Audit only. No new threshold is applied for reporting. "
            "Bins below 0.99 are diagnostic for residual false-negative risk."
        ),
    }

    # ---- write outputs ----
    per_query_path = os.path.join(args.output_dir, "per_query_audit.csv")
    per_query_jsonl = os.path.join(args.output_dir, "per_query_audit.jsonl")
    all_neg_path = os.path.join(args.output_dir, "all_tentative_neg_max_pos_sim.jsonl")
    deleted_enriched_path = os.path.join(args.output_dir, "deleted_at_0.99_enriched.jsonl")
    summary_path = os.path.join(args.output_dir, "audit_summary.json")

    per_query_df.to_csv(per_query_path, index=False)
    save_jsonl(per_query_rows, per_query_jsonl)
    # all_neg can be large (~388k); write jsonl + a compact csv of key cols
    save_jsonl(all_neg_records, all_neg_path)
    all_neg_df[
        [
            "row_idx",
            "pair_id",
            "query_link",
            "ev_idx",
            "max_pos_similarity",
            "sim_bin",
            "meets_paper_threshold_0.99",
            "retrieved_rank",
            "retrieved_rank_bin",
            "retrieved_link",
            "same_doi_as_query",
            "same_pspp_as_query",
        ]
    ].to_csv(os.path.join(args.output_dir, "all_tentative_neg_max_pos_sim.csv"), index=False)

    save_jsonl(enriched_deleted, deleted_enriched_path)
    deleted_df.to_csv(os.path.join(args.output_dir, "deleted_at_0.99_enriched.csv"), index=False)

    stats_sim.to_csv(os.path.join(args.output_dir, "stats_by_similarity_bin.csv"), index=False)
    stats_deleted_sim.to_csv(
        os.path.join(args.output_dir, "stats_deleted_by_similarity_bin.csv"), index=False
    )
    stats_deleted_rank.to_csv(
        os.path.join(args.output_dir, "stats_deleted_by_retrieved_rank.csv"), index=False
    )
    stats_deleted_query_link.to_csv(
        os.path.join(args.output_dir, "stats_deleted_by_query_pspp.csv"), index=False
    )
    stats_deleted_retrieved_link.to_csv(
        os.path.join(args.output_dir, "stats_deleted_by_retrieved_pspp.csv"), index=False
    )
    crosstab.to_csv(os.path.join(args.output_dir, "deleted_query_pspp_x_retrieved_pspp.csv"))
    stats_all_rank.to_csv(
        os.path.join(args.output_dir, "stats_all_neg_by_retrieved_rank.csv"), index=False
    )
    stats_all_query_link.to_csv(
        os.path.join(args.output_dir, "stats_all_neg_by_query_pspp.csv"), index=False
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Human-readable markdown report (audit only)
    md_path = os.path.join(args.output_dir, "AUDIT_REPORT.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# False-negative near-duplicate dedup audit (threshold = 0.99)\n\n")
        f.write(
            "This report audits the **paper strategy**: delete candidates whose "
            "maximum cosine similarity to a known positive for the same query is "
            "**≥ 0.99**. Original labels/data are not replaced; no alternate "
            "threshold is used to report “better” results.\n\n"
        )
        f.write("## Global summary\n\n")
        f.write("```json\n")
        f.write(json.dumps(summary, ensure_ascii=False, indent=2))
        f.write("\n```\n\n")
        f.write("## Per-query fields\n\n")
        f.write(
            "`per_query_audit.csv`: for each query — "
            "`n_pos_before/after`, `n_tentative_neg_before/after`, "
            "`n_deleted_at_0.99`, candidate counts, and consistency flags "
            "(`pos_unchanged`, `neg_delta_matches_deleted`).\n\n"
        )
        f.write("## Similarity bins (all tentative negatives)\n\n")
        f.write(stats_sim.to_string(index=False))
        f.write("\n\n")
        f.write("## Deleted @0.99 by retrieved rank\n\n")
        f.write(stats_deleted_rank.to_string(index=False))
        f.write("\n\n")
        f.write("## Deleted @0.99 by query PSPP (link)\n\n")
        f.write(stats_deleted_query_link.to_string(index=False))
        f.write("\n\n")
        f.write("## Deleted @0.99 by retrieved PSPP (link)\n\n")
        f.write(stats_deleted_retrieved_link.to_string(index=False))
        f.write("\n\n")
        f.write(
            "## Note on bins below 0.99\n\n"
            "Counts in `[0.90, 0.99)` are **not** removed by the paper filter. "
            "They are reported so residual false-negative risk can be discussed "
            "honestly; they are not used here to retune the threshold.\n"
        )

    print("=" * 80)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("-" * 80)
    print("Similarity bins (all tentative negatives):")
    print(stats_sim.to_string(index=False))
    print("-" * 80)
    print(f"Wrote audit outputs to: {args.output_dir}")
    print(f"Report: {md_path}")
    print("=" * 80)

    # Keep a copy of the pre-existing summary for cross-check
    existing_summary.to_csv(
        os.path.join(args.output_dir, "legacy_test_099_dedup_summary_copy.csv"),
        index=False,
    )


if __name__ == "__main__":
    main()
