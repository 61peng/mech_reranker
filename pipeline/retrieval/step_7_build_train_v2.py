#!/usr/bin/env python3
"""Build the step7 relabeled train set from revision train.jsonl + dual-model FN annotations.

Same rule as step_7_build_test_v2.py:
  evidence.label = True if originally True, OR both Gemma and Qwen
  final_label == "supports"; else False.
Then keep the first top-K evidences per query (default 300), in retrieval order.

The annotators only label original negatives. This script checks, before writing,
that each model's (row_idx, pair_id, evidence_id) set is exactly those negatives
for all 8,000 queries. A missing query, a partial query, a pair_id mismatch, or
an annotation on an original positive aborts the run.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_TRAIN = "data/pipeline_output/retrieval/step5_build_dataset/revision/train.jsonl"
DEFAULT_GEMMA = (
    "data/pipeline_output/retrieval/step6_false_negtive/train/runs/"
    "gemma-4-31B-it/all_annotations.jsonl"
)
DEFAULT_QWEN = (
    "data/pipeline_output/retrieval/step6_false_negtive/train/runs/"
    "qwen3.8-27b-fp8/all_annotations.jsonl"
)
DEFAULT_OUTPUT = (
    "data/pipeline_output/retrieval/step7_relabel_dataset/revision/train_top300.jsonl"
)
DEFAULT_META = (
    "data/pipeline_output/retrieval/step7_relabel_dataset/revision/train_top300_meta.json"
)

STANDARD_LABELS = {"supports", "not_supports", "uncertain", "null", None}


def mix(eid: int) -> int:
    return (eid * 0x9E3779B1) & 0xFFFFFFFFFFFFFFFF


def index_train(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            n_neg = 0
            neg_xor = 0
            neg_sum = 0
            positives: Set[int] = set()
            for ev in row["evidences"]:
                eid = int(ev["evidence_id"])
                if bool(ev.get("label")):
                    positives.add(eid)
                else:
                    n_neg += 1
                    neg_xor ^= mix(eid)
                    neg_sum += eid
            rows.append(
                {
                    "pair_id": row["pair_id"],
                    "n_ev": len(row["evidences"]),
                    "n_neg": n_neg,
                    "neg_xor": neg_xor,
                    "neg_sum": neg_sum,
                    "positives": positives,
                }
            )
    if len({r["pair_id"] for r in rows}) != len(rows):
        raise RuntimeError("train.jsonl has duplicate pair_id values")
    return rows


def load_and_check(
    path: str,
    rows: List[Dict[str, Any]],
    name: str,
) -> Tuple[Set[Tuple[int, int]], List[Dict[str, str]], Counter]:
    """Return (supports pairs, wholly missing queries, nonstandard label counts)."""
    supports: Set[Tuple[int, int]] = set()
    odd: Counter = Counter()
    ann_n = [0] * len(rows)
    ann_xor = [0] * len(rows)
    ann_sum = [0] * len(rows)
    n_lines = 0
    with open(path, "rb") as f:
        for raw in f:
            raw = raw.replace(b"\x00", b"")
            if not raw.strip():
                continue
            d = json.loads(raw)
            n_lines += 1
            r = int(d["row_idx"])
            eid = int(d["evidence_id"])
            if r < 0 or r >= len(rows):
                raise RuntimeError(f"{name}: row_idx {r} outside train ({len(rows)} rows)")
            if d.get("pair_id") != rows[r]["pair_id"]:
                raise RuntimeError(
                    f"{name}: pair_id mismatch at row {r}: "
                    f"train={rows[r]['pair_id']} ann={d.get('pair_id')}"
                )
            if eid in rows[r]["positives"]:
                raise RuntimeError(
                    f"{name}: annotated an original positive at row {r} evidence {eid}"
                )
            ann_n[r] += 1
            ann_xor[r] ^= mix(eid)
            ann_sum[r] += eid
            label = d.get("final_label")
            if label == "supports":
                supports.add((r, eid))
            elif label not in STANDARD_LABELS:
                odd[label] += 1
            if n_lines % 500000 == 0:
                print(f"  {name} {n_lines}", flush=True)

    missing: List[Dict[str, str]] = []
    for i, row in enumerate(rows):
        if ann_n[i] == 0:
            missing.append({"row_idx": i, "pair_id": row["pair_id"]})
            continue
        if (
            ann_n[i] != row["n_neg"]
            or ann_xor[i] != row["neg_xor"]
            or ann_sum[i] != row["neg_sum"]
        ):
            raise RuntimeError(
                f"{name}: evidence set mismatch at row {i} {row['pair_id']}: "
                f"train_negatives={row['n_neg']} annotations={ann_n[i]}"
            )
    print(
        f"{name}: lines={n_lines} queries={len(rows) - len(missing)}/{len(rows)} "
        f"supports={len(supports)} missing_queries={len(missing)} "
        f"nonstandard_labels={sum(odd.values())}"
    )
    return supports, missing, odd


def sort_evidences(evs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        evs,
        key=lambda e: (
            int(e.get("retrieved_rank") or 10**9),
            -float(e.get("retrieved_score") or 0.0),
            int(e.get("evidence_id") or 0),
        ),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input_path", default=DEFAULT_TRAIN)
    p.add_argument("--gemma_ann", default=DEFAULT_GEMMA)
    p.add_argument("--qwen_ann", default=DEFAULT_QWEN)
    p.add_argument("--output_path", default=DEFAULT_OUTPUT)
    p.add_argument("--meta_path", default=DEFAULT_META)
    p.add_argument("--top_k", type=int, default=300)
    args = p.parse_args()

    print(f"Indexing {args.input_path}")
    rows = index_train(args.input_path)
    n_ev = sum(r["n_ev"] for r in rows)
    n_neg = sum(r["n_neg"] for r in rows)
    n_pos = n_ev - n_neg
    print(f"train rows={len(rows)} evidences={n_ev} original_positives={n_pos} negatives={n_neg}")

    print(f"Checking Gemma: {args.gemma_ann}")
    gemma, gemma_missing, gemma_odd = load_and_check(args.gemma_ann, rows, "gemma")
    print(f"Checking Qwen: {args.qwen_ann}")
    qwen, qwen_missing, qwen_odd = load_and_check(args.qwen_ann, rows, "qwen")
    for name, missing in (("Gemma", gemma_missing), ("Qwen", qwen_missing)):
        if not missing:
            continue
        listed = ", ".join(f"{item['row_idx']}:{item['pair_id']}" for item in missing[:8])
        raise RuntimeError(
            f"{name} is missing {len(missing)} whole queries; refusing to relabel. {listed}"
        )
    both = gemma & qwen
    print(f"gemma_supports={len(gemma)} qwen_supports={len(qwen)} both={len(both)}")

    # Positives were only needed for the alignment check.
    for row in rows:
        row.pop("positives", None)

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.meta_path) or ".", exist_ok=True)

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

    with open(args.input_path, encoding="utf-8") as fin, open(
        args.output_path, "w", encoding="utf-8"
    ) as fout:
        for row_idx, line in enumerate(fin):
            row = json.loads(line)
            if row["pair_id"] != rows[row_idx]["pair_id"]:
                raise RuntimeError(f"train order changed at row {row_idx}")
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

    micro_recall = (n_pos_topk / n_pos_full) if n_pos_full else 0.0
    macro_recall = (recall_sum / n_queries_with_pos) if n_queries_with_pos else 0.0
    meta: Dict[str, Any] = {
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
        "gemma_supports_count": len(gemma),
        "qwen_supports_count": len(qwen),
        "qwen_missing_queries": qwen_missing,
        "gemma_nonstandard_labels": dict(gemma_odd),
        "qwen_nonstandard_labels": {str(k): v for k, v in qwen_odd.items()},
        "recall_at_topk_micro": micro_recall,
        "recall_at_topk_macro": macro_recall,
        "n_queries_with_positive": n_queries_with_pos,
        "n_queries_perfect_recall_at_topk": n_queries_perfect_recall,
    }
    with open(args.meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(
        f"Recall@{args.top_k}: micro={micro_recall * 100:.2f}% "
        f"({n_pos_topk}/{n_pos_full}) | "
        f"macro={macro_recall * 100:.2f}% "
        f"(perfect={n_queries_perfect_recall}/{n_queries_with_pos})"
    )
    print(f"Wrote {args.output_path}")
    print(f"Wrote {args.meta_path}")


if __name__ == "__main__":
    main()
