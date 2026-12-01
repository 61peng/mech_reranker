#!/usr/bin/env python3
"""End-to-end ranking metrics against the full stage-1 gold positive union.

Unlike pool-local eval (``pipeline/eval/eval_rerank.py``), the denominator for
Recall / MAP / R-Precision / nDCG is the **full gold set** for each query
(from ``gold_positives.jsonl``). Gold items missing from the candidate pool
never appear in the ranked list and therefore cannot contribute hits.

Requires the retrieval candidate file used for reranking so that
``evidence_id`` in the prediction JSONL can be mapped back to the gold
identity key ``(retrieved_pair_id, type, text)``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))
from eval_03_end_to_end_stage1_candidate_recall import (  # noqa: E402
    evidence_key,
    iter_jsonl,
)
from utils.rerank_metrics import score_of  # noqa: E402

EvidenceKey = Tuple[str, str, str]

DEFAULT_GOLD = (
    _REPO / "data/analysis/03_end_to_end_stage1_recall" / "gold_positives.jsonl"
)
DEFAULT_OUT = _REPO / "data/analysis/03_end_to_end_ranking"
K_LIST = [1, 5, 10, 20, 50, 100, 200]
METRIC_ORDER = [
    "Hit@1",
    "Hit@5",
    "Hit@10",
    "Hit@20",
    "Recall@5",
    "Recall@10",
    "Recall@20",
    "Recall@50",
    "Recall@100",
    "Recall@200",
    "MRR",
    "MAP",
    "R-Precision",
    "nDCG@10",
    "nDCG@20",
]


def load_gold(path: Path) -> Dict[str, Set[EvidenceKey]]:
    gold: Dict[str, Set[EvidenceKey]] = {}
    for row in iter_jsonl(path):
        keys = set()
        for p in row.get("positives") or []:
            keys.add(
                (
                    p.get("retrieved_pair_id") or "",
                    (p.get("type") or "").lower(),
                    p.get("text") or "",
                )
            )
        gold[row["pair_id"]] = {k for k in keys if k[0] and k[2]}
    return gold


def _eid(ev: dict, i: int):
    eid = ev.get("evidence_id", i)
    if isinstance(eid, bool):
        return eid
    if isinstance(eid, int):
        return eid
    if isinstance(eid, str) and eid.isdigit():
        return int(eid)
    return eid


def load_candidate_maps(path: Path) -> Dict[str, Dict]:
    """pair_id -> evidence_id -> identity key."""
    out: Dict[str, Dict] = {}
    for row in iter_jsonl(path):
        mapping = {}
        for i, ev in enumerate(row.get("evidences") or []):
            mapping[_eid(ev, i)] = evidence_key(ev)
        out[row["pair_id"]] = mapping
    return out


def metrics_end_to_end(ranked_in_gold: Sequence[int], n_gold: int) -> Optional[dict]:
    """``ranked_in_gold``: 1/0 for each retrieved item in score order; ``n_gold`` = |G|."""
    if n_gold <= 0:
        return None
    labels = list(ranked_in_gold)
    out = {}
    for k in K_LIST:
        top = labels[:k]
        hits = sum(top)
        out[f"Hit@{k}"] = 1.0 if hits > 0 else 0.0
        out[f"P@{k}"] = hits / k
        out[f"Recall@{k}"] = hits / n_gold

    try:
        first = labels.index(1) + 1
        out["MRR"] = 1.0 / first
    except ValueError:
        out["MRR"] = 0.0

    ap = 0.0
    true_hits = 0
    for i, lab in enumerate(labels):
        if lab == 1:
            true_hits += 1
            ap += true_hits / (i + 1)
    out["MAP"] = ap / n_gold
    out["R-Precision"] = sum(labels[:n_gold]) / n_gold

    for k in (10, 20):
        dcg = 0.0
        for i, lab in enumerate(labels[:k]):
            if lab == 1:
                dcg += 1.0 / math.log2(i + 2)
        ideal_n = min(k, n_gold)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
        out[f"nDCG@{k}"] = (dcg / idcg) if idcg > 0 else 0.0
    out["n_gold"] = n_gold
    out["n_retrieved_pos"] = sum(labels)
    out["pool_coverage"] = sum(labels) / n_gold
    return out


def eval_one(
    pred_path: Path,
    cand_path: Path,
    gold: Dict[str, Set[EvidenceKey]],
    score_key: str = "",
) -> dict:
    cand_maps = load_candidate_maps(cand_path)
    per_query = []
    missing_pair = 0
    for row in iter_jsonl(pred_path):
        pair_id = row["pair_id"]
        gold_set = gold.get(pair_id)
        if not gold_set:
            continue
        mapping = cand_maps.get(pair_id)
        if mapping is None:
            missing_pair += 1
            continue
        results = list(row.get("results") or [])
        indexed = list(enumerate(results))
        indexed.sort(key=lambda t: (-score_of(t[1], score_key), t[0]))
        ranked_flags = []
        seen = set()
        for _, item in indexed:
            eid = _eid(item, item.get("evidence_id", -1))
            key = mapping.get(eid)
            flag = 1 if (key is not None and key in gold_set) else 0
            ranked_flags.append(flag)
            if key is not None:
                seen.add(key)
        m = metrics_end_to_end(ranked_flags, len(gold_set))
        if m is None:
            continue
        m["pair_id"] = pair_id
        m["n_missing_gold"] = len(gold_set - seen)
        per_query.append(m)

    if not per_query:
        raise RuntimeError(f"No evaluable queries for {pred_path}")

    macro = {name: sum(q[name] for q in per_query) / len(per_query) for name in METRIC_ORDER}
    macro["pool_coverage"] = sum(q["pool_coverage"] for q in per_query) / len(per_query)
    return {
        "pred_path": str(pred_path),
        "candidate_path": str(cand_path),
        "n_queries": len(per_query),
        "n_missing_candidate_file_pairs": missing_pair,
        "metrics_pct": {k: 100.0 * v for k, v in macro.items()},
        "metrics": macro,
    }


def print_metrics(name: str, block: dict) -> None:
    m = block["metrics_pct"]
    print(f"\n=== {name} (n={block['n_queries']}) ===")
    print(f"pool_coverage={m['pool_coverage']:.2f}%  (fraction of gold present in pool)")
    for key in METRIC_ORDER:
        print(f"{key:12s} {m[key]:7.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", default=str(DEFAULT_GOLD))
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("NAME", "PRED_JSONL", "CANDIDATE_JSONL"),
        help="Repeatable: display name, prediction jsonl, retrieval candidate jsonl",
    )
    parser.add_argument("--score-key", default="")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    if not args.run:
        # Default: Mech-Ranker hardneg-samelink on RER+Qwen (step7) pool.
        ours = _REPO / "data/pipeline_output/rerank/revision/ours"
        step7 = _REPO / "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
        args.run = [
            (
                "0.6B_RER_Qwen",
                str(ours / "test_Qwen3-Reranker-0.6B_listwise_lora_hardneg_samelink_250.jsonl"),
                str(step7),
            ),
            (
                "4B_RER_Qwen",
                str(ours / "test_Qwen3-Reranker-4B_listwise_lora_hardneg_samelink_224.jsonl"),
                str(step7),
            ),
            (
                "8B_RER_Qwen",
                str(ours / "test_Qwen3-Reranker-8B_listwise_lora_hardneg_samelink_224.jsonl"),
                str(step7),
            ),
        ]

    gold = load_gold(Path(args.gold))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, pred, cand in args.run:
        block = eval_one(Path(pred), Path(cand), gold, score_key=args.score_key)
        print_metrics(name, block)
        row = {"name": name, **{k: block["metrics_pct"][k] for k in METRIC_ORDER},
               "pool_coverage": block["metrics_pct"]["pool_coverage"],
               "n_queries": block["n_queries"],
               "pred_path": block["pred_path"],
               "candidate_path": block["candidate_path"]}
        rows.append(row)
        (out_dir / f"{name}.json").write_text(
            json.dumps(block, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    csv_path = out_dir / "end_to_end_summary.csv"
    fields = ["name", "n_queries", "pool_coverage", *METRIC_ORDER, "pred_path", "candidate_path"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    md = [
        "# End-to-end ranking (full gold union)",
        "",
        "| Model | pool cov. | R@20 | MRR | MAP | R-Prec. | nDCG@20 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            "| {name} | {pool_coverage:.2f} | {Recall@20:.2f} | {MRR:.2f} | "
            "{MAP:.2f} | {R-Precision:.2f} | {nDCG@20:.2f} |".format(**r)
        )
    md.append("")
    (out_dir / "end_to_end_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
