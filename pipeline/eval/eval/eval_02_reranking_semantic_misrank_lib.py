"""Library helpers for ``eval_02_reranking_semantic_misrank.py``.

Strict Same-PSPP pairwise ranking + misrank-query listwise metrics.

Left (all same-type pairs): Embedding / Stage1 / Stage2 pairwise accuracy.
Right (queries with emb(neg) >= emb(pos) pairs): Strict-pool nDCG@20 and
R-Precision for Stage1 / Stage2, with paired-bootstrap Δ CI.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from utils.rerank_metrics import METRIC_ORDER, metric_matrix_from_rows, score_of
from utils.same_pspp_eval import (
    load_joined,
    load_test,
    norm_link,
    pool_masks,
    query_metrics_for_pool,
)


def load_pred_scores(pred_path: str, score_key: str = "") -> Dict[str, Dict[Any, float]]:
    """pair_id -> {evidence_id -> model score}."""
    out: Dict[str, Dict[Any, float]] = {}
    with open(pred_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            scores = {}
            for item in row.get("results") or []:
                eid = item.get("evidence_id")
                if eid is None:
                    continue
                scores[eid] = float(score_of(item, score_key=score_key))
            out[row["pair_id"]] = scores
    return out


def strict_candidates(sample: dict) -> Tuple[List[dict], List[dict]]:
    gold = norm_link(sample.get("link"))
    pos: List[dict] = []
    neg: List[dict] = []
    for ev in sample.get("evidences") or []:
        if norm_link(ev.get("retrieved_link")) != gold:
            continue
        if ev.get("retrieved_score") is None:
            continue
        item = {
            "evidence_id": ev.get("evidence_id"),
            "emb_score": float(ev["retrieved_score"]),
            "label": bool(ev.get("label")),
        }
        (pos if item["label"] else neg).append(item)
    return pos, neg


def all_pairs(pos: Sequence[dict], neg: Sequence[dict]) -> List[Tuple[dict, dict]]:
    return [(p, n) for p in pos for n in neg]


def misranked_pairs(pos: Sequence[dict], neg: Sequence[dict]) -> List[Tuple[dict, dict]]:
    """emb(neg) >= emb(pos)."""
    return [(p, n) for p in pos for n in neg if n["emb_score"] >= p["emb_score"]]


def pair_correct(pos: dict, neg: dict, scores: Dict[Any, float], *, emb: bool = False) -> Optional[bool]:
    if emb:
        return bool(pos["emb_score"] > neg["emb_score"])
    sp = scores.get(pos["evidence_id"])
    sn = scores.get(neg["evidence_id"])
    if sp is None or sn is None:
        return None
    return bool(sp > sn)


def query_rate(
    pairs: Sequence[Tuple[dict, dict]],
    scores: Dict[Any, float],
    *,
    emb: bool = False,
) -> Optional[Tuple[float, int, int]]:
    n_ok = 0
    n = 0
    for pos, neg in pairs:
        flag = pair_correct(pos, neg, scores, emb=emb)
        if flag is None:
            continue
        n += 1
        if flag:
            n_ok += 1
    if n == 0:
        return None
    return n_ok / n, n_ok, n


def misrank_query_ids(test_path: str) -> Tuple[set[str], Dict[str, int]]:
    """Queries with ≥1 same-type emb-misranked pair; also per-query pair counts."""
    tests = load_test(test_path)
    ids: set[str] = set()
    n_mis: Dict[str, int] = {}
    n_all: Dict[str, int] = {}
    for pair_id, sample in tests.items():
        pos, neg = strict_candidates(sample)
        if not pos or not neg:
            continue
        pa = all_pairs(pos, neg)
        pm = misranked_pairs(pos, neg)
        n_all[pair_id] = len(pa)
        n_mis[pair_id] = len(pm)
        if pm:
            ids.add(pair_id)
    return ids, {"n_all_pairs": int(sum(n_all.values())), "n_misrank_pairs": int(sum(n_mis[q] for q in ids))}


def collect_pairwise_rows(
    test_path: str,
    stage_preds: Dict[str, str],
    score_key: str = "",
) -> List[dict]:
    """Per-query pairwise rates on all same-type pairs (left half of the table)."""
    tests = load_test(test_path)
    stage_scores = {
        name: load_pred_scores(path, score_key=score_key) for name, path in stage_preds.items()
    }
    rows: List[dict] = []
    for pair_id, sample in tests.items():
        pos, neg = strict_candidates(sample)
        if not pos or not neg:
            continue
        pairs = all_pairs(pos, neg)
        emb_stats = query_rate(pairs, {}, emb=True)
        if emb_stats is None:
            continue
        stages: Dict[str, dict] = {}
        skip = False
        for name, scores_by_qid in stage_scores.items():
            st = query_rate(pairs, scores_by_qid.get(pair_id) or {})
            if st is None:
                skip = True
                break
            rate, n_ok, n_scored = st
            stages[name] = {"rate": rate, "n_correct": n_ok, "n_pairs": n_scored}
        if skip:
            continue
        emb_rate, emb_ok, emb_n = emb_stats
        rows.append(
            {
                "pair_id": pair_id,
                "n_pos": len(pos),
                "n_neg": len(neg),
                "n_all_pairs": len(pairs),
                "n_misrank_pairs": len(misranked_pairs(pos, neg)),
                "embedding": {"rate": emb_rate, "n_correct": emb_ok, "n_pairs": emb_n},
                "stages": stages,
            }
        )
    return rows


def strict_metric_by_query(
    pred_path: str,
    test_path: str,
    score_key: str = "",
) -> Dict[str, Dict[str, float]]:
    """pair_id -> {metric_name: value} on the Strict Same-PSPP pool."""
    data = load_joined(pred_path, test_path, score_key=score_key)
    masks = pool_masks(data["labels"], data["same_mask"])
    rows, _, kept = query_metrics_for_pool(
        data["labels"], data["scores"], masks["strict"], pair_ids=data["pair_ids"]
    )
    out: Dict[str, Dict[str, float]] = {}
    for pair_id, row in zip(kept, rows):
        out[pair_id] = {name: float(row[name]) for name in METRIC_ORDER}
    return out


def aligned_metric_vectors(
    base: Dict[str, Dict[str, float]],
    new: Dict[str, Dict[str, float]],
    keep: set[str],
    metric_names: Sequence[str],
) -> Tuple[List[str], Dict[str, np.ndarray]]:
    shared = sorted(pid for pid in keep if pid in base and pid in new)
    vectors = {
        name: np.asarray([base[pid][name] for pid in shared], dtype=np.float64)
        for name in metric_names
    }
    vectors.update(
        {
            f"new::{name}": np.asarray([new[pid][name] for pid in shared], dtype=np.float64)
            for name in metric_names
        }
    )
    return shared, vectors


def macro_from_rates(rates: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(rates), dtype=np.float64)
    return {
        "n_queries": int(len(arr)),
        "mean": float(arr.mean()) if len(arr) else float("nan"),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else float("nan"),
    }


def paired_bootstrap_mean_delta(
    base_rates: np.ndarray,
    new_rates: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, float]:
    if base_rates.shape != new_rates.shape:
        raise ValueError("rate vectors must align")
    n = base_rates.shape[0]
    if n == 0:
        return {
            "point": float("nan"),
            "boot_mean": float("nan"),
            "boot_std": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "excludes_zero": False,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    deltas = new_rates[idx].mean(axis=1) - base_rates[idx].mean(axis=1)
    point = float(new_rates.mean() - base_rates.mean())
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "point": point,
        "boot_mean": float(deltas.mean()),
        "boot_std": float(deltas.std(ddof=1)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "excludes_zero": bool(low > 0.0 or high < 0.0),
    }


FOCUS_LISTWISE = ("nDCG@20", "R-Precision")


def summarize_main_table(
    pairwise_rows: Sequence[dict],
    stage1_path: str,
    stage2_path: str,
    test_path: str,
    score_key: str = "",
    n_boot: int = 1000,
    seed: int = 0,
    listwise_metrics: Sequence[str] = FOCUS_LISTWISE,
) -> Dict[str, Any]:
    emb_rates = [r["embedding"]["rate"] for r in pairwise_rows]
    all_s1 = [r["stages"]["stage1"]["rate"] for r in pairwise_rows]
    all_s2 = [r["stages"]["stage2"]["rate"] for r in pairwise_rows]

    mis_ids = {r["pair_id"] for r in pairwise_rows if r["n_misrank_pairs"] > 0}
    n_mis_pairs = int(sum(r["n_misrank_pairs"] for r in pairwise_rows if r["n_misrank_pairs"] > 0))

    s1_metrics = strict_metric_by_query(stage1_path, test_path, score_key=score_key)
    s2_metrics = strict_metric_by_query(stage2_path, test_path, score_key=score_key)
    shared, vectors = aligned_metric_vectors(s1_metrics, s2_metrics, mis_ids, listwise_metrics)

    misrank_block: Dict[str, Any] = {"n_queries": len(shared), "metrics": {}}
    for name in listwise_metrics:
        base = vectors[name]
        new = vectors[f"new::{name}"]
        delta = paired_bootstrap_mean_delta(base, new, n_boot=n_boot, seed=seed)
        misrank_block["metrics"][name] = {
            "stage1": macro_from_rates(base),
            "stage2": macro_from_rates(new),
            "delta_s2_minus_s1": delta,
        }

    return {
        "n_queries_all": len(pairwise_rows),
        "n_all_pairs": int(sum(r["n_all_pairs"] for r in pairwise_rows)),
        "n_queries_misrank": len(shared),
        "n_misrank_pairs": n_mis_pairs,
        "all_pairwise": {
            "embedding": macro_from_rates(emb_rates),
            "stage1": macro_from_rates(all_s1),
            "stage2": macro_from_rates(all_s2),
        },
        "misrank_listwise": misrank_block,
        "n_boot": n_boot,
        "seed": seed,
    }
