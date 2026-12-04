#!/usr/bin/env python3
"""
Train/test leakage analysis for reviewer response.

Uses draft selected queries + pair embeddings under step1_pair_data (queries only).

Reports:
  - exact query overlap (pair_id / doi+link+aspect / pair_text)
  - same-paper (DOI) overlap
  - near-duplicate queries via cosine(sim) of Qwen3-Embedding-8B pair embeddings
  - evidence literal overlap: normalized exact text match of test candidate
    evidences against the train candidate evidence pool (hash-set; no embedding,
    no source-pair_id proxy)

Evidence matching complexity
  - Exact normalized text: O(|train|+|test|) via hash set — preferred, already cheap
    (~0.76M train unique × 0.35M test unique → set intersection, not pairwise).
  - Naive pairwise SequenceMatcher / edit distance: ~2.6e11 unique pairs — infeasible.
  - If near-literal fuzzy match is ever needed: MinHash+LSH or length-banded
    candidate filtering; not used here.

Example:
  python -u pipeline/eval/analyze/analyze_01_benchmark_leakage.py \\
    --train-selected data/pipeline_output/retrieval/step4_selected_query/draft/selected_train_queries_v2.jsonl \\
    --test-selected data/pipeline_output/retrieval/step4_selected_query/draft/selected_test_queries.jsonl \\
    --output-dir data/analysis/01_benchmark_leakage
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.retrieval.step_5_indirect_candidates import (  # noqa: E402
    extract_evidences_from_pair,
    normalize_link,
)


def key3(pid: str) -> Optional[Tuple[str, str, str]]:
    parts = str(pid).split("__")
    if len(parts) < 3:
        return None
    return (parts[0], parts[1], parts[2])


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            x = json.loads(line)
            if x.get("link") is not None:
                x["link"] = normalize_link(x["link"])
            rows.append(x)
    return rows


def norm_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def evidence_text(ev: Dict[str, Any]) -> str:
    for k in ("statement", "original_context"):
        v = ev.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def build_key3_and_row_maps(
    pair_data_root: str, emb_tag: str
) -> Tuple[
    Dict[Tuple[str, str, str], str],
    Dict[str, Tuple[str, int]],
    Dict[str, np.ndarray],
]:
    """
    Returns:
      key3 -> canonical pair_id
      pair_id -> (npy_path, row_idx)
      npy_path -> mmap embedding matrix
    """
    key3_to_pid: Dict[Tuple[str, str, str], str] = {}
    pid_to_row: Dict[str, Tuple[str, int]] = {}
    mmaps: Dict[str, np.ndarray] = {}
    journals = sorted(
        d
        for d in os.listdir(pair_data_root)
        if os.path.isdir(os.path.join(pair_data_root, d))
    )
    for journal in journals:
        jdir = os.path.join(pair_data_root, journal)
        jsonl = os.path.join(jdir, "pair_dataset.jsonl")
        npy = os.path.join(jdir, f"embeddings_{emb_tag}.npy")
        if not (os.path.isfile(jsonl) and os.path.isfile(npy)):
            continue
        ids: List[str] = []
        with open(jsonl, "r", encoding="utf-8") as f:
            for line in f:
                pid = json.loads(line)["pair_id"]
                ids.append(pid)
                k = key3(pid)
                if k is not None:
                    key3_to_pid[k] = pid
        emb = np.load(npy, mmap_mode="r")
        if emb.shape[0] != len(ids):
            raise ValueError(
                f"Size mismatch {journal}: emb={emb.shape[0]} meta={len(ids)}"
            )
        mmaps[npy] = emb
        for i, pid in enumerate(ids):
            pid_to_row[pid] = (npy, i)
        print(f"  indexed {journal}: {len(ids)} pairs", flush=True)
    print(f"Total pair rows indexed: {len(pid_to_row)}", flush=True)
    return key3_to_pid, pid_to_row, mmaps


def resolve_vec(
    pid: str,
    key3_to_pid: Dict[Tuple[str, str, str], str],
    pid_to_row: Dict[str, Tuple[str, int]],
    mmaps: Dict[str, np.ndarray],
) -> Optional[np.ndarray]:
    row = pid_to_row.get(pid)
    if row is None:
        k = key3(pid)
        if k is not None and k in key3_to_pid:
            row = pid_to_row.get(key3_to_pid[k])
    if row is None:
        return None
    npy, idx = row
    return np.array(mmaps[npy][idx], dtype=np.float32, copy=True)


def stack_normalized(vecs: Sequence[np.ndarray]) -> np.ndarray:
    x = np.stack([np.asarray(v, dtype=np.float32) for v in vecs], axis=0)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, 1e-12)
    return x / n


def max_nn_sims(
    query_mat: np.ndarray, gallery_mat: np.ndarray, block: int = 512
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each row in query_mat, max cosine sim over gallery_mat.
    Returns (max_sims [Q], argmax_idx [Q]).
    """
    q = query_mat.shape[0]
    max_sims = np.full(q, -1.0, dtype=np.float32)
    argmax = np.full(q, -1, dtype=np.int64)
    for i in range(0, q, block):
        qb = query_mat[i : i + block]
        sims = qb @ gallery_mat.T  # [b, G]
        idx = np.argmax(sims, axis=1)
        val = sims[np.arange(sims.shape[0]), idx]
        max_sims[i : i + block] = val
        argmax[i : i + block] = idx
    return max_sims, argmax


def attach_evidences_from_dataset(
    selected: List[Dict[str, Any]],
    dataset_path: Optional[str],
) -> Tuple[List[List[Dict[str, Any]]], Dict[str, int]]:
    """
    Attach evidence lists to selected queries via exact pair_id or key3.
    Returns per-query evidence lists (aligned with selected) and coverage stats.
    """
    stats = {"dataset_rows": 0, "exact": 0, "key3": 0, "missing": 0}
    by_pid: Dict[str, List[Dict[str, Any]]] = {}
    by_k3: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    if dataset_path and os.path.isfile(dataset_path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                stats["dataset_rows"] += 1
                evs = o.get("evidences") or []
                pid = o.get("pair_id")
                if pid:
                    by_pid[pid] = evs
                k = key3(pid) if pid else None
                if k is not None:
                    by_k3[k] = evs

    out: List[List[Dict[str, Any]]] = []
    for row in selected:
        pid = row["pair_id"]
        if pid in by_pid:
            out.append(by_pid[pid])
            stats["exact"] += 1
            continue
        k = key3(pid)
        if k is not None and k in by_k3:
            out.append(by_k3[k])
            stats["key3"] += 1
            continue
        out.append([])
        stats["missing"] += 1
    return out, stats


def fill_missing_gold_evidences(
    selected: List[Dict[str, Any]],
    evidence_lists: List[List[Dict[str, Any]]],
    repo_root: str,
) -> int:
    """For queries still missing evidences, load gold evidences from source JSON."""
    filled = 0
    for i, row in enumerate(selected):
        if evidence_lists[i]:
            continue
        sp = row.get("source_path") or ""
        link = row.get("link")
        aspect_idx = row.get("aspect_idx", 0)
        evs = extract_evidences_from_pair(sp, link, aspect_idx, repo_root)
        if evs:
            evidence_lists[i] = evs
            filled += 1
    return filled


def collect_evidence_stats(
    selected: List[Dict[str, Any]],
    evidence_lists: List[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    Stream evidences once for literal (normalized exact) text matching:
      - unique normalized texts (all candidates / positives)
      - item count
      - compact rows for match CSV (one row per evidence item)
    """
    unique_texts: Set[str] = set()
    pos_texts: Set[str] = set()
    n_items = 0
    n_empty = 0
    n_pos_items = 0
    light_rows: List[Dict[str, Any]] = []

    for row, evs in zip(selected, evidence_lists):
        qid = row["pair_id"]
        qdoi = row.get("doi")
        for ev in evs:
            text = evidence_text(ev)
            if not text:
                n_empty += 1
                continue
            n_items += 1
            tn = norm_text(text)
            unique_texts.add(tn)
            label = ev.get("label")
            is_pos = label in (True, 1, "1", "true", "True")
            # gold-only fills often lack label -> count as positive
            if is_pos or label is None:
                pos_texts.add(tn)
                n_pos_items += 1
                is_pos_flag = 1
            else:
                is_pos_flag = 0
            light_rows.append(
                {
                    "query_pair_id": qid,
                    "query_doi": qdoi,
                    "evidence_id": ev.get("evidence_id"),
                    "retrieved_pair_id": ev.get("retrieved_pair_id") or "",
                    "text_norm": tn,
                    "is_positive": is_pos_flag,
                }
            )
    return {
        "n_items": n_items,
        "n_empty": n_empty,
        "n_pos_items": n_pos_items,
        "unique_texts": unique_texts,
        "pos_texts": pos_texts,
        "light_rows": light_rows,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def summarize_sims(sims: np.ndarray) -> Dict[str, float]:
    if sims.size == 0:
        return {"n": 0}
    s = np.sort(sims.astype(np.float64))
    def pct(p):
        return float(np.percentile(s, p))
    return {
        "n": int(sims.size),
        "min": float(s[0]),
        "p25": pct(25),
        "p50": pct(50),
        "p75": pct(75),
        "p90": pct(90),
        "p95": pct(95),
        "p99": pct(99),
        "max": float(s[-1]),
        "mean": float(s.mean()),
    }


def threshold_rates(sims: np.ndarray, thresholds: Sequence[float]) -> Dict[str, float]:
    out = {}
    n = max(len(sims), 1)
    for t in thresholds:
        out[f"frac_sim_ge_{t}"] = float(np.mean(sims >= t)) if len(sims) else 0.0
        out[f"count_sim_ge_{t}"] = int(np.sum(sims >= t))
    out["n"] = int(len(sims))
    return out


def main():
    parser = argparse.ArgumentParser(description="Train/test leakage analysis")
    parser.add_argument(
        "--train-selected",
        default="data/pipeline_output/retrieval/step4_selected_query/draft/selected_train_queries_v2.jsonl",
    )
    parser.add_argument(
        "--test-selected",
        default="data/pipeline_output/retrieval/step4_selected_query/draft/selected_test_queries.jsonl",
    )
    parser.add_argument(
        "--train-dataset",
        default="data/pipeline_output/retrieval/step5_build_dataset/origin_draft/train.jsonl",
        help="Optional step5 jsonl to supply candidate evidences for train queries",
    )
    parser.add_argument(
        "--test-dataset",
        default="data/pipeline_output/retrieval/step5_build_dataset/origin_draft/test.jsonl",
        help="Optional step5 jsonl to supply candidate evidences for test queries",
    )
    parser.add_argument(
        "--pair-data-root",
        default="data/pipeline_output/retrieval/step1_pair_data",
    )
    parser.add_argument("--emb-tag", default="Qwen3-Embedding-8B")
    parser.add_argument("--repo-root", default=str(_REPO))
    parser.add_argument(
        "--output-dir",
        default="data/analysis/01_benchmark_leakage",
    )
    parser.add_argument(
        "--near-dup-thresholds",
        type=float,
        nargs="+",
        default=[0.90, 0.95, 0.97, 0.99, 0.995],
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading selected queries...", flush=True)
    train_sel = load_jsonl(args.train_selected)
    test_sel = load_jsonl(args.test_selected)
    print(f"train={len(train_sel)} test={len(test_sel)}", flush=True)

    train_pids = [x["pair_id"] for x in train_sel]
    test_pids = [x["pair_id"] for x in test_sel]
    train_pid_set = set(train_pids)
    test_pid_set = set(test_pids)

    train_dois = {x.get("doi") for x in train_sel if x.get("doi")}
    test_dois = {x.get("doi") for x in test_sel if x.get("doi")}

    # ---- exact / paper overlap (queries) ----
    exact_pair_id = train_pid_set & test_pid_set

    def dla(x):
        return (x.get("doi"), normalize_link(x.get("link") or ""), str(x.get("aspect_idx")))

    train_dla = {dla(x): x["pair_id"] for x in train_sel}
    test_dla = {dla(x): x["pair_id"] for x in test_sel}
    exact_dla_keys = set(train_dla) & set(test_dla)

    train_text = {norm_text(x.get("pair_text") or ""): x["pair_id"] for x in train_sel}
    test_text = {norm_text(x.get("pair_text") or ""): x["pair_id"] for x in test_sel}
    train_text.pop("", None)
    test_text.pop("", None)
    exact_text_keys = set(train_text) & set(test_text)

    shared_dois = train_dois & test_dois
    test_queries_same_paper = [x for x in test_sel if x.get("doi") in train_dois]
    train_queries_same_paper = [x for x in train_sel if x.get("doi") in test_dois]

    query_overlap = {
        "n_train": len(train_sel),
        "n_test": len(test_sel),
        "exact_pair_id_overlap": len(exact_pair_id),
        "exact_doi_link_aspect_overlap": len(exact_dla_keys),
        "exact_pair_text_overlap": len(exact_text_keys),
        "n_train_dois": len(train_dois),
        "n_test_dois": len(test_dois),
        "n_shared_dois": len(shared_dois),
        "frac_test_dois_in_train": len(shared_dois) / max(len(test_dois), 1),
        "frac_train_dois_in_test": len(shared_dois) / max(len(train_dois), 1),
        "n_test_queries_with_doi_in_train": len(test_queries_same_paper),
        "frac_test_queries_same_paper": len(test_queries_same_paper) / max(len(test_sel), 1),
        "n_train_queries_with_doi_in_test": len(train_queries_same_paper),
        "frac_train_queries_same_paper": len(train_queries_same_paper) / max(len(train_sel), 1),
    }

    # ---- embeddings / near-dup queries ----
    print("Loading pair embeddings...", flush=True)
    key3_to_pid, pid_to_row, mmaps = build_key3_and_row_maps(
        args.pair_data_root, args.emb_tag
    )

    train_vecs = []
    train_ok_pids = []
    train_miss = 0
    for pid in train_pids:
        v = resolve_vec(pid, key3_to_pid, pid_to_row, mmaps)
        if v is None:
            train_miss += 1
            continue
        train_vecs.append(v)
        train_ok_pids.append(pid)
    test_vecs = []
    test_ok_pids = []
    test_miss = 0
    test_ok_rows = []
    for x in test_sel:
        v = resolve_vec(x["pair_id"], key3_to_pid, pid_to_row, mmaps)
        if v is None:
            test_miss += 1
            continue
        test_vecs.append(v)
        test_ok_pids.append(x["pair_id"])
        test_ok_rows.append(x)

    print(
        f"Embedding coverage: train {len(train_ok_pids)}/{len(train_pids)} "
        f"(miss {train_miss}), test {len(test_ok_pids)}/{len(test_pids)} (miss {test_miss})",
        flush=True,
    )

    train_mat = stack_normalized(train_vecs)
    test_mat = stack_normalized(test_vecs)
    print("Computing test-query → train NN similarities...", flush=True)
    q_sims, q_arg = max_nn_sims(test_mat, train_mat)

    query_nn_rows = []
    for i, row in enumerate(test_ok_rows):
        nn_pid = train_ok_pids[int(q_arg[i])]
        nn_doi = nn_pid.split("__", 1)[0]
        query_nn_rows.append(
            {
                "test_pair_id": row["pair_id"],
                "test_doi": row.get("doi"),
                "test_journal": row.get("journal"),
                "test_link": row.get("link"),
                "train_nn_pair_id": nn_pid,
                "train_nn_doi": nn_doi,
                "max_cosine_sim": float(q_sims[i]),
                "same_doi": int(row.get("doi") == nn_doi),
            }
        )

    write_csv(
        out_dir / "test_query_nn_to_train.csv",
        query_nn_rows,
        [
            "test_pair_id",
            "test_doi",
            "test_journal",
            "test_link",
            "train_nn_pair_id",
            "train_nn_doi",
            "max_cosine_sim",
            "same_doi",
        ],
    )

    query_near = {
        "embedding_model": args.emb_tag,
        "train_emb_miss": train_miss,
        "test_emb_miss": test_miss,
        "sim_summary": summarize_sims(q_sims),
        "thresholds": threshold_rates(q_sims, args.near_dup_thresholds),
        "among_same_doi_only": summarize_sims(
            q_sims[np.array([r["same_doi"] for r in query_nn_rows], dtype=bool)]
        )
        if query_nn_rows
        else {"n": 0},
        "among_cross_doi_only": summarize_sims(
            q_sims[np.array([not r["same_doi"] for r in query_nn_rows], dtype=bool)]
        )
        if query_nn_rows
        else {"n": 0},
    }

    # ---- evidences ----
    print("Collecting evidences...", flush=True)
    train_ev_lists, train_cov = attach_evidences_from_dataset(
        train_sel, args.train_dataset
    )
    test_ev_lists, test_cov = attach_evidences_from_dataset(test_sel, args.test_dataset)
    n_fill_tr = fill_missing_gold_evidences(train_sel, train_ev_lists, args.repo_root)
    n_fill_te = fill_missing_gold_evidences(test_sel, test_ev_lists, args.repo_root)
    print(
        f"Evidence attach train: {train_cov} gold_filled={n_fill_tr}",
        flush=True,
    )
    print(
        f"Evidence attach test: {test_cov} gold_filled={n_fill_te}",
        flush=True,
    )

    print(
        "Streaming evidence texts for literal (normalized exact) match "
        "against the train candidate pool...",
        flush=True,
    )
    train_ev = collect_evidence_stats(train_sel, train_ev_lists)
    test_ev = collect_evidence_stats(test_sel, test_ev_lists)
    # free heavy evidence JSON lists
    train_ev_lists = []
    test_ev_lists = []

    # Hash-set exact match: O(|train|+|test|), not O(|train|×|test|).
    train_text_set: Set[str] = train_ev["unique_texts"]
    test_text_set: Set[str] = test_ev["unique_texts"]
    inter_text = train_text_set & test_text_set
    train_pos: Set[str] = train_ev["pos_texts"]
    test_pos: Set[str] = test_ev["pos_texts"]
    inter_pos = train_pos & test_pos
    # test positives whose literal text appears anywhere in the train candidate pool
    inter_test_pos_in_train_pool = test_pos & train_text_set

    n_test_items = test_ev["n_items"]
    n_test_items_in_train = sum(
        1 for r in test_ev["light_rows"] if r["text_norm"] in train_text_set
    )
    n_test_pos_items = test_ev["n_pos_items"]
    n_test_pos_items_in_train = sum(
        1
        for r in test_ev["light_rows"]
        if r["is_positive"] and r["text_norm"] in train_text_set
    )

    evidence_overlap = {
        "method": (
            "Normalized exact string match of evidence text "
            "(statement|original_context; lowercased, whitespace-collapsed). "
            "Test candidate evidences vs all train candidate evidences. "
            "No embedding; no source-pair_id proxy."
        ),
        "complexity": "O(n_train_unique + n_test_unique) hash-set intersection",
        "n_train_evidence_items": train_ev["n_items"],
        "n_test_evidence_items": n_test_items,
        "n_train_unique_texts": len(train_text_set),
        "n_test_unique_texts": len(test_text_set),
        "n_exact_overlap_unique_texts": len(inter_text),
        "frac_test_unique_in_train": len(inter_text) / max(len(test_text_set), 1),
        "frac_train_unique_in_test": len(inter_text) / max(len(train_text_set), 1),
        "n_test_items_with_text_in_train": n_test_items_in_train,
        "frac_test_items_with_text_in_train": n_test_items_in_train
        / max(n_test_items, 1),
        "n_test_positive_items": n_test_pos_items,
        "n_test_positive_items_with_text_in_train": n_test_pos_items_in_train,
        "frac_test_positive_items_with_text_in_train": n_test_pos_items_in_train
        / max(n_test_pos_items, 1),
        "positive_n_train_unique": len(train_pos),
        "positive_n_test_unique": len(test_pos),
        "positive_n_overlap_unique": len(inter_pos),
        "positive_frac_test_in_train_positives": len(inter_pos)
        / max(len(test_pos), 1),
        "positive_n_test_unique_in_train_pool": len(inter_test_pos_in_train_pool),
        "positive_frac_test_unique_in_train_pool": len(inter_test_pos_in_train_pool)
        / max(len(test_pos), 1),
        "train_dataset_coverage": train_cov,
        "test_dataset_coverage": test_cov,
        "train_gold_filled_queries": n_fill_tr,
        "test_gold_filled_queries": n_fill_te,
    }
    print(
        f"Evidence literal: train_items={train_ev['n_items']} "
        f"test_items={n_test_items} "
        f"overlap_unique={len(inter_text)} "
        f"({evidence_overlap['frac_test_unique_in_train']*100:.2f}% of test unique) | "
        f"test_pos_unique_in_train_pool="
        f"{evidence_overlap['positive_frac_test_unique_in_train_pool']*100:.2f}%",
        flush=True,
    )

    # Item-level CSV: literal match flag (no embedding / no pair_id similarity).
    print(
        f"Writing item-level evidence literal-match CSV "
        f"({len(test_ev['light_rows'])} rows) ...",
        flush=True,
    )
    ev_match_rows = []
    for r in test_ev["light_rows"]:
        in_train = int(r["text_norm"] in train_text_set)
        in_train_pos = int(r["text_norm"] in train_pos)
        ev_match_rows.append(
            {
                "test_query_pair_id": r["query_pair_id"],
                "test_query_doi": r["query_doi"],
                "test_evidence_id": r["evidence_id"],
                "retrieved_pair_id": r["retrieved_pair_id"],
                "is_positive": r["is_positive"],
                "exact_text_in_train_pool": in_train,
                "exact_text_in_train_positives": in_train_pos,
            }
        )
    write_csv(
        out_dir / "test_evidence_literal_match_to_train.csv",
        ev_match_rows,
        [
            "test_query_pair_id",
            "test_query_doi",
            "test_evidence_id",
            "retrieved_pair_id",
            "is_positive",
            "exact_text_in_train_pool",
            "exact_text_in_train_positives",
        ],
    )
    # Thin alias for any downstream that still expects the old filename.
    write_csv(
        out_dir / "test_evidence_nn_to_train.csv",
        [
            {
                "test_query_pair_id": r["test_query_pair_id"],
                "test_query_doi": r["test_query_doi"],
                "test_evidence_id": r["test_evidence_id"],
                "exact_text_in_train": r["exact_text_in_train_pool"],
                "is_positive": r["is_positive"],
            }
            for r in ev_match_rows
        ],
        [
            "test_query_pair_id",
            "test_query_doi",
            "test_evidence_id",
            "exact_text_in_train",
            "is_positive",
        ],
    )

    # shared-DOI detail CSV
    shared_doi_rows = []
    train_by_doi = defaultdict(list)
    for x in train_sel:
        train_by_doi[x.get("doi")].append(x["pair_id"])
    for x in test_sel:
        doi = x.get("doi")
        if doi in train_dois:
            shared_doi_rows.append(
                {
                    "doi": doi,
                    "test_pair_id": x["pair_id"],
                    "test_journal": x.get("journal"),
                    "test_link": x.get("link"),
                    "n_train_queries_same_doi": len(train_by_doi.get(doi, [])),
                }
            )
    write_csv(
        out_dir / "same_paper_test_queries.csv",
        shared_doi_rows,
        [
            "doi",
            "test_pair_id",
            "test_journal",
            "test_link",
            "n_train_queries_same_doi",
        ],
    )

    summary = {
        "meta": {
            "train_selected": args.train_selected,
            "test_selected": args.test_selected,
            "train_dataset": args.train_dataset,
            "test_dataset": args.test_dataset,
            "pair_data_root": args.pair_data_root,
            "emb_tag": args.emb_tag,
            "evidence_match": "normalized_exact_text",
        },
        "query_overlap": query_overlap,
        "query_near_duplicate": query_near,
        "evidence_literal_overlap": evidence_overlap,
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # markdown
    md = []
    md.append("# Train/Test leakage analysis\n")
    md.append(f"- Train selected: `{args.train_selected}` (n={len(train_sel)})")
    md.append(f"- Test selected: `{args.test_selected}` (n={len(test_sel)})")
    md.append(f"- Pair embeddings: `{args.emb_tag}`\n")

    md.append("## Query exact / paper overlap\n")
    md.append("| metric | value |")
    md.append("| --- | ---: |")
    for k, v in query_overlap.items():
        if isinstance(v, float):
            md.append(f"| {k} | {v:.4f} |")
        else:
            md.append(f"| {k} | {v} |")
    md.append("")

    md.append("## Query near-duplicate (cosine NN to train)\n")
    qs = query_near["sim_summary"]
    md.append("| metric | value |")
    md.append("| --- | ---: |")
    for k, v in qs.items():
        md.append(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |")
    md.append("")
    md.append("| threshold | count | fraction |")
    md.append("| --- | ---: | ---: |")
    for t in args.near_dup_thresholds:
        md.append(
            f"| ≥ {t} | {query_near['thresholds'][f'count_sim_ge_{t}']} | "
            f"{query_near['thresholds'][f'frac_sim_ge_{t}']*100:.2f}% |"
        )
    md.append("")

    md.append("## Evidence literal overlap (normalized exact text)\n")
    md.append(str(evidence_overlap.get("method", "")) + "\n")
    md.append(f"Complexity: `{evidence_overlap.get('complexity', '')}`\n")
    md.append("| metric | value |")
    md.append("| --- | ---: |")
    for k, v in evidence_overlap.items():
        if k in {"method", "complexity"} or isinstance(v, dict):
            continue
        if isinstance(v, float):
            md.append(f"| {k} | {v:.4f} |")
        else:
            md.append(f"| {k} | {v} |")
    md.append("")

    md.append("## Output files\n")
    md.append("- `test_query_nn_to_train.csv`")
    md.append("- `test_evidence_literal_match_to_train.csv`")
    md.append("- `test_evidence_nn_to_train.csv` (alias: exact_text_in_train flag)")
    md.append("- `same_paper_test_queries.csv`")
    md.append("- `summary.json` / `summary.md`\n")

    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("=" * 60, flush=True)
    print(
        f"exact pair_id overlap={query_overlap['exact_pair_id_overlap']} | "
        f"shared DOIs={query_overlap['n_shared_dois']} "
        f"({query_overlap['frac_test_queries_same_paper']*100:.1f}% test queries)",
        flush=True,
    )
    print(
        f"query NN: mean={qs.get('mean'):.4f} p50={qs.get('p50'):.4f} "
        f"p95={qs.get('p95'):.4f} frac≥0.99={query_near['thresholds'].get('frac_sim_ge_0.99', 0):.4f}",
        flush=True,
    )
    print(
        f"evidence literal: test_unique_in_train="
        f"{evidence_overlap['frac_test_unique_in_train']*100:.2f}% "
        f"({evidence_overlap['n_exact_overlap_unique_texts']}/"
        f"{evidence_overlap['n_test_unique_texts']}) | "
        f"test_pos_unique_in_train_pool="
        f"{evidence_overlap['positive_frac_test_unique_in_train_pool']*100:.2f}%",
        flush=True,
    )
    print(f"Wrote outputs under {out_dir}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
