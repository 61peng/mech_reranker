#!/usr/bin/env python3
"""Build step7 relabeled test set from revision test.jsonl + dual-model FN annotations.

Rule: evidence.label = True if
  - originally True, OR
  - both Gemma and Qwen final_label == "supports"
else False.

Then keep only the top-K evidences per query (default 300; input is often top-300),
preserving existing sort order (retrieved_rank, -retrieved_score).

Also reports Recall@K: fraction of post-relabel positives retained in top-K.

Direct retrieval (--from_retrieval, or a retrieval.jsonl with gold/retrieved):
  gold hits are the original positives. Other hits are negatives whose
  evidence_id is the retrieval rank, matching all_annotations.jsonl.
  Statement text is read from the corpus metadata, or from missing_evidence.jsonl
  for supplemental ids. Secondary text is stored as original_context.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_EVIDENCE_META = (
    "/public/home/lab2/project/mech_chain/data_prepare/data/"
    "00_source_data/embedding/evidence_embedding/evidence_metadata.parquet"
)


def load_supports(path: str) -> Set[Tuple[int, int]]:
    out: Set[Tuple[int, int]] = set()
    with open(path, "rb") as f:
        for line in f:
            line = line.replace(b"\x00", b"")
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("final_label") == "supports":
                out.add((int(d["row_idx"]), int(d["evidence_id"])))
    return out


def is_retrieval_row(row: Dict[str, Any]) -> bool:
    return "retrieved" in row and "gold" in row and "evidences" not in row


def parse_cause_effect(pair_text: Optional[str]) -> Tuple[str, str]:
    text = pair_text or ""
    match = re.search(
        r"\[CAUSE\]\s*(.*?)\s*\[EFFECT\]\s*(.*)\s*$",
        text,
        flags=re.DOTALL,
    )
    if not match:
        return "", ""
    return match.group(1).strip(), match.group(2).strip()


def gold_keys(row: Dict[str, Any]) -> Tuple[Set[int], Set[str], Set[str]]:
    vectors: Set[int] = set()
    supplemental: Set[str] = set()
    corpus_ids: Set[str] = set()
    for gold in row.get("gold") or []:
        if gold.get("vector_index") is not None:
            vectors.add(int(gold["vector_index"]))
        if gold.get("supplemental_id"):
            supplemental.add(gold["supplemental_id"])
        if gold.get("corpus_evidence_id"):
            corpus_ids.add(gold["corpus_evidence_id"])
    return vectors, supplemental, corpus_ids


def hit_is_gold(
    hit: Dict[str, Any],
    vectors: Set[int],
    supplemental: Set[str],
    corpus_ids: Set[str],
) -> bool:
    evidence_id = hit.get("evidence_id")
    if hit.get("origin") == "supplemental" or str(evidence_id or "").startswith("supp::"):
        return evidence_id in supplemental
    vector_index = hit.get("vector_index")
    if vector_index is not None and int(vector_index) in vectors:
        return True
    return bool(evidence_id) and evidence_id in corpus_ids


def collect_retrieval_keys(path: str) -> Tuple[Set[int], Set[str]]:
    vectors: Set[int] = set()
    supplemental: Set[str] = set()
    with open(path, encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            for hit in row.get("retrieved") or []:
                evidence_id = hit.get("evidence_id")
                if hit.get("origin") == "supplemental" or str(evidence_id or "").startswith("supp::"):
                    if evidence_id:
                        supplemental.add(evidence_id)
                elif hit.get("vector_index") is not None:
                    vectors.add(int(hit["vector_index"]))
    return vectors, supplemental


def load_supplemental_texts(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    if not path or not os.path.isfile(path):
        print(f"Supplemental evidence file not found: {path}")
        return lookup
    with open(path, encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            sid = obj.get("supplemental_id")
            if not sid:
                continue
            lookup[sid] = {
                "evidence_id": sid,
                "pair_id": obj.get("retrieved_pair_id") or "",
                "doi": obj.get("retrieved_doi") or "",
                "type": obj.get("type") or "",
                "statement": str(obj.get("statement") or "").strip(),
                "method": str(obj.get("method") or "").strip(),
            }
    print(f"Supplemental texts: {len(lookup)} from {path}")
    return lookup


def load_corpus_texts(meta_path: str, vector_indexes: Set[int]) -> Dict[int, Dict[str, Any]]:
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from tqdm import tqdm

    lookup: Dict[int, Dict[str, Any]] = {}
    if not vector_indexes:
        return lookup
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"Evidence metadata not found: {meta_path}")
    needed = pa.array(np.fromiter(vector_indexes, dtype=np.int64))
    columns = [
        "vector_index",
        "evidence_id",
        "pair_id",
        "evidence_type",
        "doi",
        "link",
        "aspect_index",
        "statement",
        "method",
    ]
    pf = pq.ParquetFile(meta_path)
    print(
        f"Scanning evidence metadata for {len(vector_indexes)} vectors: {meta_path}",
        flush=True,
    )
    for batch in tqdm(
        pf.iter_batches(batch_size=200_000, columns=columns),
        desc="Evidence metadata",
        unit="batch",
    ):
        mask = pc.is_in(batch.column("vector_index"), value_set=needed)
        sub = batch.filter(mask)
        if sub.num_rows == 0:
            continue
        for rec in sub.to_pylist():
            lookup[int(rec["vector_index"])] = {
                "evidence_id": rec.get("evidence_id") or "",
                "pair_id": rec.get("pair_id") or "",
                "doi": rec.get("doi") or "",
                "link": rec.get("link") or "",
                "aspect_index": rec.get("aspect_index"),
                "type": rec.get("evidence_type") or "",
                "statement": str(rec.get("statement") or "").strip(),
                "method": str(rec.get("method") or "").strip(),
            }
    print(f"Corpus texts found: {len(lookup)} / {len(vector_indexes)}")
    return lookup


def lookup_hit(
    hit: Dict[str, Any],
    corpus: Dict[int, Dict[str, Any]],
    supplemental: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    evidence_id = hit.get("evidence_id")
    if hit.get("origin") == "supplemental" or str(evidence_id or "").startswith("supp::"):
        return supplemental.get(evidence_id) if evidence_id else None
    vector_index = hit.get("vector_index")
    if vector_index is None:
        return None
    return corpus.get(int(vector_index))


def retrieval_row_to_test(
    row: Dict[str, Any],
    corpus: Dict[int, Dict[str, Any]],
    supplemental: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], int]:
    """Turn one retrieval.jsonl row into a step5-style row. Returns (row, n_missing_text)."""
    vectors, supp_ids, corpus_ids = gold_keys(row)
    cause, effect = parse_cause_effect(row.get("pair_text"))
    evidences: List[Dict[str, Any]] = []
    n_missing = 0
    for hit in row.get("retrieved") or []:
        rec = lookup_hit(hit, corpus, supplemental)
        text = str((rec or {}).get("statement") or "").strip()
        if not text:
            n_missing += 1
        etype = str((rec or {}).get("type") or "").strip().lower()
        rank = int(hit.get("rank") or (len(evidences) + 1))
        evidences.append(
            {
                "statement": "" if etype == "secondary" else text,
                "original_context": text if etype == "secondary" else "",
                "methods": (rec or {}).get("method") or "",
                "type": etype,
                "evidence_id": rank,
                "label": hit_is_gold(hit, vectors, supp_ids, corpus_ids),
                "retrieved_rank": rank,
                "retrieved_score": hit.get("score"),
                "retrieved_pair_id": (rec or {}).get("pair_id") or "",
                "retrieved_doi": (rec or {}).get("doi") or "",
                "retrieved_link": (rec or {}).get("link") or "",
                "retrieved_aspect_idx": (rec or {}).get("aspect_index"),
                "corpus_evidence_id": (rec or {}).get("evidence_id") or hit.get("evidence_id"),
                "vector_index": hit.get("vector_index"),
                "origin": hit.get("origin"),
            }
        )
    out = {
        "pair_id": row.get("pair_id"),
        "doi": row.get("doi"),
        "journal": row.get("journal"),
        "link": row.get("link"),
        "aspect_idx": row.get("aspect_idx"),
        "cause_aspect": cause,
        "effect_aspect": effect,
        "pair_text": row.get("pair_text"),
        "n_positive_gold": row.get("n_positive"),
        "n_hit_at_k": row.get("n_hit_at_k"),
        "evidences": evidences,
    }
    return out, n_missing


def sort_evidences(evs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Stable retrieval order: lower retrieved_rank first, then higher score."""
    return sorted(
        evs,
        key=lambda e: (
            int(e.get("retrieved_rank") or 10**9),
            -float(e.get("retrieved_score") or 0.0),
            int(e.get("evidence_id") or 0),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input_path",
        default="data/pipeline_output/retrieval/step5_build_dataset/revision/test.jsonl",
    )
    p.add_argument(
        "--gemma_ann",
        default=(
            "data/pipeline_output/retrieval/step6_false_negtive/test/revision/runs/"
            "gemma-4-31B-it/all_annotations.jsonl"
        ),
    )
    p.add_argument(
        "--qwen_ann",
        default=(
            "data/pipeline_output/retrieval/step6_false_negtive/test/revision/runs/"
            "qwen3.8-27b-fp8/all_annotations.jsonl"
        ),
    )
    p.add_argument(
        "--output_path",
        default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/test_top300.jsonl",
    )
    p.add_argument(
        "--meta_path",
        default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/test_top300_meta.json",
    )
    p.add_argument(
        "--top_k",
        type=int,
        default=300,
        help="Keep first K evidences per query after relabel (input may be top-300).",
    )
    p.add_argument(
        "--from_retrieval",
        action="store_true",
        help="Input is retrieval.jsonl. Gold hits stay positive; other hits use rank as evidence_id.",
    )
    p.add_argument("--evidence_meta", default=DEFAULT_EVIDENCE_META)
    p.add_argument(
        "--missing_evidence",
        default=None,
        help="Supplemental evidence jsonl. Defaults to missing_evidence.jsonl beside --input_path.",
    )
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.meta_path) or ".", exist_ok=True)

    print(f"Loading Gemma supports: {args.gemma_ann}")
    gemma = load_supports(args.gemma_ann)
    print(f"Loading Qwen supports: {args.qwen_ann}")
    qwen = load_supports(args.qwen_ann)
    both = gemma & qwen
    print(f"gemma={len(gemma)} qwen={len(qwen)} both={len(both)}")

    n_rows = 0
    n_pos_orig = 0
    n_flip = 0
    n_pos_full = 0
    n_ev_full = 0
    n_pos_topk = 0
    n_ev_topk = 0
    n_pos_dropped = 0
    recall_sum = 0.0
    n_queries_with_pos = 0
    n_queries_perfect_recall = 0
    n_missing_text = 0

    with open(args.input_path, encoding="utf-8") as fin:
        first = fin.readline()
    if not first.strip():
        raise SystemExit(f"Empty input: {args.input_path}")
    retrieval_mode = bool(args.from_retrieval) or is_retrieval_row(json.loads(first))
    if args.from_retrieval and not is_retrieval_row(json.loads(first)):
        raise SystemExit(f"--from_retrieval expects retrieval.jsonl, got {args.input_path}")

    corpus: Dict[int, Dict[str, Any]] = {}
    supplemental: Dict[str, Dict[str, Any]] = {}
    if retrieval_mode:
        print("Retrieval mode: gold stays positive; both-model supports flip other hits")
        vectors, _supp = collect_retrieval_keys(args.input_path)
        missing_path = args.missing_evidence
        if not missing_path:
            missing_path = os.path.join(
                os.path.dirname(args.input_path) or ".", "missing_evidence.jsonl"
            )
        supplemental = load_supplemental_texts(missing_path)
        corpus = load_corpus_texts(args.evidence_meta, vectors)

    with open(args.input_path, encoding="utf-8") as fin, open(
        args.output_path, "w", encoding="utf-8"
    ) as fout:
        row_idx = 0
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            if retrieval_mode:
                row, n_missing_row = retrieval_row_to_test(row, corpus, supplemental)
                n_missing_text += n_missing_row
            new_evs: List[Dict[str, Any]] = []
            for ev in row["evidences"]:
                ev = dict(ev)
                eid = int(ev["evidence_id"])
                orig = bool(ev.get("label"))
                if orig:
                    n_pos_orig += 1
                    ev["label"] = True
                elif (row_idx, eid) in both:
                    ev["label"] = True
                    n_flip += 1
                else:
                    ev["label"] = False
                new_evs.append(ev)

            new_evs = sort_evidences(new_evs)
            n_full = len(new_evs)
            n_pos_q_full = sum(1 for e in new_evs if e["label"])
            kept = new_evs[: args.top_k]
            n_pos_q_kept = sum(1 for e in kept if e["label"])
            n_dropped_q = n_pos_q_full - n_pos_q_kept

            n_ev_full += n_full
            n_pos_full += n_pos_q_full
            n_ev_topk += len(kept)
            n_pos_topk += n_pos_q_kept
            n_pos_dropped += n_dropped_q

            if n_pos_q_full > 0:
                n_queries_with_pos += 1
                rec = n_pos_q_kept / n_pos_q_full
                recall_sum += rec
                if n_dropped_q == 0:
                    n_queries_perfect_recall += 1

            row["evidences"] = kept
            row["num_evidences"] = len(kept)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_rows += 1
            row_idx += 1

    micro_recall = (n_pos_topk / n_pos_full) if n_pos_full else 0.0
    macro_recall = (recall_sum / n_queries_with_pos) if n_queries_with_pos else 0.0

    meta: Dict = {
        "source": args.input_path,
        "output": args.output_path,
        "top_k": args.top_k,
        "rule": (
            "label=True if originally True OR "
            "(both Gemma and Qwen final_label==supports); else False. "
            f"Then keep first top_k={args.top_k} evidences "
            "(sorted by retrieved_rank, -retrieved_score)."
        ),
        "gemma_ann": args.gemma_ann,
        "qwen_ann": args.qwen_ann,
        "from_retrieval": retrieval_mode,
        "n_missing_evidence_text": n_missing_text,
        "n_rows": n_rows,
        "n_evidences_before_topk": n_ev_full,
        "n_evidences_after_topk": n_ev_topk,
        "n_positive_original": n_pos_orig,
        "n_flipped_false_to_true": n_flip,
        "n_positive_before_topk": n_pos_full,
        "n_positive_after_topk": n_pos_topk,
        "n_positive_dropped_by_topk": n_pos_dropped,
        "n_negative_after_topk": n_ev_topk - n_pos_topk,
        "both_models_supports_count": len(both),
        "recall_at_topk_micro": micro_recall,
        "recall_at_topk_macro": macro_recall,
        "n_queries_with_positive": n_queries_with_pos,
        "n_queries_perfect_recall_at_topk": n_queries_perfect_recall,
    }
    with open(args.meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(
        f"Recall@{args.top_k}: micro={micro_recall*100:.2f}% "
        f"({n_pos_topk}/{n_pos_full}) | "
        f"macro={macro_recall*100:.2f}% "
        f"(perfect={n_queries_perfect_recall}/{n_queries_with_pos})"
    )
    print(f"Wrote {args.output_path}")
    print(f"Wrote {args.meta_path}")


if __name__ == "__main__":
    main()
