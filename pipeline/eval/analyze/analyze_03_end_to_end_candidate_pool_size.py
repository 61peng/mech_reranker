#!/usr/bin/env python3
"""End-to-end nDCG@20 / R-Precision vs first-stage candidate pool size.

For each pool size C, keep the first C evidences in retrieval order from the
stage-1 candidate file, re-rank those C by the stored Mech-Ranker score, then
score against the full gold positive union.

Writes under data/analysis/03_end_to_end_candidate_pool_size/ and a reviewer
copy at results/revision/03_end_to_end/candidate_pool_size_curve.md.

Run:
  python -u pipeline/eval/analyze/analyze_03_end_to_end_candidate_pool_size.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_EVAL = _REPO / "pipeline/eval/eval"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from eval_03_end_to_end_ranking import (  # noqa: E402
    _eid,
    load_gold,
    metrics_end_to_end,
)
from eval_03_end_to_end_stage1_candidate_recall import (  # noqa: E402
    evidence_key,
    iter_jsonl,
)
from utils.rerank_metrics import score_of  # noqa: E402

EvidenceKey = Tuple[str, str, str]

DEFAULT_GOLD = _REPO / "data/analysis/03_end_to_end_stage1_recall/gold_positives.jsonl"
DEFAULT_CAND = (
    _REPO / "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
)
DEFAULT_OUT = _REPO / "data/analysis/03_end_to_end_candidate_pool_size"
REVIEW_MD = _REPO / "results/revision/03_end_to_end/candidate_pool_size_curve.md"
OURS = _REPO / "data/pipeline_output/rerank/revision/ours"

DEFAULT_RUNS = (
    (
        "0.6B",
        OURS / "test_Qwen3-Reranker-0.6B_listwise_lora_hardneg_samelink_250.jsonl",
    ),
    (
        "4B",
        OURS / "test_Qwen3-Reranker-4B_listwise_lora_hardneg_samelink_224.jsonl",
    ),
    (
        "8B",
        OURS / "test_Qwen3-Reranker-8B_listwise_lora_hardneg_samelink_224.jsonl",
    ),
)

METRICS = ("nDCG@20", "R-Precision")


def load_retrieval_order(cand_path: Path) -> Dict[str, List[Tuple[object, EvidenceKey]]]:
    out: Dict[str, List[Tuple[object, EvidenceKey]]] = {}
    for row in iter_jsonl(cand_path):
        ordered = []
        for i, ev in enumerate(row.get("evidences") or []):
            ordered.append((_eid(ev, i), evidence_key(ev)))
        out[row["pair_id"]] = ordered
    return out


def load_pred_scores(
    pred_path: Path, score_key: str = ""
) -> Dict[str, Dict[object, float]]:
    out: Dict[str, Dict[object, float]] = {}
    for row in iter_jsonl(pred_path):
        scores = {}
        for i, item in enumerate(row.get("results") or []):
            eid = _eid(item, item.get("evidence_id", i))
            scores[eid] = float(score_of(item, score_key))
        out[row["pair_id"]] = scores
    return out


def per_query_metrics_at_pool(
    retrieval: Sequence[Tuple[object, EvidenceKey]],
    scores: Dict[object, float],
    gold: set,
    pool_size: int,
) -> dict | None:
    if not gold:
        return None
    pool = list(retrieval[:pool_size])
    indexed = list(enumerate(pool))
    indexed.sort(key=lambda t: (-scores.get(t[1][0], float("-inf")), t[0]))
    flags = [1 if key in gold else 0 for _, (_, key) in indexed]
    return metrics_end_to_end(flags, len(gold))


def build_metric_matrix(
    pair_ids: Sequence[str],
    retrievals: Dict[str, List[Tuple[object, EvidenceKey]]],
    preds: Dict[str, Dict[object, float]],
    gold: Dict[str, set],
    pool_size: int,
) -> np.ndarray:
    rows = []
    for pid in pair_ids:
        m = per_query_metrics_at_pool(
            retrievals[pid], preds[pid], gold[pid], pool_size
        )
        if m is None:
            continue
        rows.append([m[name] for name in METRICS])
    if not rows:
        raise RuntimeError(f"no queries for pool_size={pool_size}")
    return np.asarray(rows, dtype=np.float64)


def bootstrap_mean_std(matrix: np.ndarray, n_boot: int, seed: int):
    n_queries = matrix.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_queries, size=(n_boot, n_queries))
    samples = matrix[indices].mean(axis=1)
    point = matrix.mean(axis=0)
    boot_std = samples.std(axis=0, ddof=1)
    return point, boot_std, samples


def evaluate_run(
    name: str,
    pred_path: Path,
    retrievals: Dict[str, List[Tuple[object, EvidenceKey]]],
    gold: Dict[str, set],
    pool_sizes: Sequence[int],
    n_boot: int,
    seed: int,
    score_key: str,
) -> dict:
    print(f"=== {name}: loading {pred_path.name} ===", flush=True)
    preds = load_pred_scores(pred_path, score_key=score_key)
    pair_ids = [
        pid for pid in retrievals if pid in preds and pid in gold and gold[pid]
    ]
    print(f"  aligned queries={len(pair_ids)}", flush=True)

    curve = []
    for c in pool_sizes:
        matrix = build_metric_matrix(pair_ids, retrievals, preds, gold, c)
        point, boot_std, _ = bootstrap_mean_std(matrix, n_boot, seed)
        query_std = matrix.std(axis=0, ddof=1)
        row = {"pool_size": int(c), "n_queries": int(matrix.shape[0])}
        for i, metric in enumerate(METRICS):
            row[f"{metric}_point"] = float(point[i])
            row[f"{metric}_boot_std"] = float(boot_std[i])
            row[f"{metric}_query_std"] = float(query_std[i])
            row[f"{metric}_pct"] = float(point[i] * 100.0)
            row[f"{metric}_boot_std_pct"] = float(boot_std[i] * 100.0)
        curve.append(row)
        print(
            f"  C={c:3d}  nDCG@20={row['nDCG@20_pct']:.2f}±{row['nDCG@20_boot_std_pct']:.2f}  "
            f"R-Prec={row['R-Precision_pct']:.2f}±{row['R-Precision_boot_std_pct']:.2f}",
            flush=True,
        )
    return {
        "name": name,
        "pred_path": str(pred_path),
        "n_queries": len(pair_ids),
        "n_boot": n_boot,
        "seed": seed,
        "curve": curve,
    }


def write_tables(runs: Sequence[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "candidate_pool_size_curve.csv"
    fields = [
        "model",
        "pool_size",
        "n_queries",
        "nDCG@20_pct",
        "nDCG@20_boot_std_pct",
        "R-Precision_pct",
        "R-Precision_boot_std_pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for run in runs:
            for row in run["curve"]:
                w.writerow(
                    {
                        "model": run["name"],
                        "pool_size": row["pool_size"],
                        "n_queries": row["n_queries"],
                        "nDCG@20_pct": f"{row['nDCG@20_pct']:.4f}",
                        "nDCG@20_boot_std_pct": f"{row['nDCG@20_boot_std_pct']:.4f}",
                        "R-Precision_pct": f"{row['R-Precision_pct']:.4f}",
                        "R-Precision_boot_std_pct": f"{row['R-Precision_boot_std_pct']:.4f}",
                    }
                )

    sizes = [r["pool_size"] for r in runs[0]["curve"]]
    md = [
        "# End-to-end metrics vs candidate pool size",
        "",
        "Figure: [`../../images/03_end_to_end_candidate_pool_size.pdf`](../../images/03_end_to_end_candidate_pool_size.pdf).",
        "",
        "Pool = first C evidences in stage-1 retrieval order; re-rank by Mech-Ranker "
        "score; denominator = full gold union. Shade = bootstrap std of macro mean.",
        "",
        "Full table: `data/analysis/03_end_to_end_candidate_pool_size/candidate_pool_size_curve.csv`.",
        "",
        "## nDCG@20 (%)",
        "",
        "| Pool | " + " | ".join(r["name"] for r in runs) + " |",
        "|---:|" + "|".join(["---:"] * len(runs)) + "|",
    ]
    for i, c in enumerate(sizes):
        cells = [
            f"{run['curve'][i]['nDCG@20_pct']:.2f}±{run['curve'][i]['nDCG@20_boot_std_pct']:.2f}"
            for run in runs
        ]
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    md += [
        "",
        "## R-Precision (%)",
        "",
        "| Pool | " + " | ".join(r["name"] for r in runs) + " |",
        "|---:|" + "|".join(["---:"] * len(runs)) + "|",
    ]
    for i, c in enumerate(sizes):
        cells = [
            f"{run['curve'][i]['R-Precision_pct']:.2f}±{run['curve'][i]['R-Precision_boot_std_pct']:.2f}"
            for run in runs
        ]
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    md.append("")
    md_text = "\n".join(md) + "\n"
    (out_dir / "candidate_pool_size_curve.md").write_text(md_text, encoding="utf-8")
    (out_dir / "candidate_pool_size_curve.json").write_text(
        json.dumps({"runs": runs}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    REVIEW_MD.parent.mkdir(parents=True, exist_ok=True)
    REVIEW_MD.write_text(md_text, encoding="utf-8")
    print(f"wrote {csv_path}", flush=True)
    print(f"wrote {REVIEW_MD}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    p.add_argument("--candidate", type=Path, default=DEFAULT_CAND)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--pool-start", type=int, default=20)
    p.add_argument("--pool-stop", type=int, default=200)
    p.add_argument("--pool-step", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--score-key", default="")
    p.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("NAME", "PRED_JSONL"),
        help="Override default 0.6B/4B/8B hardneg-samelink preds",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pool_sizes = list(range(args.pool_start, args.pool_stop + 1, args.pool_step))
    if not pool_sizes:
        raise SystemExit("empty pool size list")

    if args.run:
        runs_spec = [(name, Path(path)) for name, path in args.run]
    else:
        runs_spec = list(DEFAULT_RUNS)

    print(f"loading gold {args.gold}", flush=True)
    gold = load_gold(args.gold)
    print(f"loading retrieval order {args.candidate}", flush=True)
    retrievals = load_retrieval_order(args.candidate)

    results = []
    for name, pred in runs_spec:
        results.append(
            evaluate_run(
                name,
                pred,
                retrievals,
                gold,
                pool_sizes,
                args.n_boot,
                args.seed,
                args.score_key,
            )
        )
    write_tables(results, args.out_dir)


if __name__ == "__main__":
    main()
