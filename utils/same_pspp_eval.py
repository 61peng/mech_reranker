"""Join rerank predictions with the retrieval test set for Same-PSPP pools.

Pools
  strict   gold-type positives and gold-type negatives only
  hardneg  every positive, plus gold-type negatives
"""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

from utils.rerank_metrics import METRIC_ORDER, metrics_for_labels, score_of


def norm_link(value) -> str:
    text = " ".join(str(value or "").split()).replace("->", "→")
    if "→" not in text:
        return text
    left, right = text.split("→", 1)
    return f"{left.strip()} → {right.strip()}"


def load_test(path: str) -> Dict[str, dict]:
    by_id = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = json.loads(line)
            by_id[sample["pair_id"]] = sample
    return by_id


def load_joined(pred_path: str, test_path: str, score_key: str = ""):
    tests = load_test(test_path)
    labels: List[np.ndarray] = []
    scores: List[np.ndarray] = []
    same_mask: List[np.ndarray] = []
    pair_ids: List[str] = []
    n_missing_test = n_missing_ev = n_label_mismatch = 0
    with open(pred_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pair_id = row["pair_id"]
            sample = tests.get(pair_id)
            if sample is None:
                n_missing_test += 1
                continue
            gold = norm_link(sample.get("link") or row.get("query_link"))
            by_eid = {
                ev.get("evidence_id"): ev
                for ev in sample.get("evidences") or []
                if isinstance(ev, dict)
            }
            lab = []
            sc = []
            same = []
            for item in row.get("results") or []:
                ev = by_eid.get(item.get("evidence_id"))
                if ev is None:
                    if "retrieved_link" in item or "label" in item:
                        ev = item
                    else:
                        n_missing_ev += 1
                        continue
                pred_label = bool(item.get("label"))
                gold_label = bool(ev.get("label"))
                if pred_label != gold_label:
                    n_label_mismatch += 1
                lab.append(1 if gold_label else 0)
                sc.append(score_of(item, score_key=score_key))
                link = ev.get("retrieved_link", item.get("retrieved_link"))
                same.append(norm_link(link) == gold)
            if not lab:
                continue
            labels.append(np.asarray(lab, dtype=np.int8))
            scores.append(np.asarray(sc, dtype=np.float64))
            same_mask.append(np.asarray(same, dtype=bool))
            pair_ids.append(pair_id)
    if not labels:
        raise RuntimeError(f"no queries joined from {pred_path}")
    return {
        "pair_ids": pair_ids,
        "labels": labels,
        "scores": scores,
        "same_mask": same_mask,
        "n_missing_test": n_missing_test,
        "n_missing_ev": n_missing_ev,
        "n_label_mismatch": n_label_mismatch,
    }


def order_labels(scores: np.ndarray, labels: np.ndarray) -> List[int]:
    index = np.arange(scores.shape[0])
    order = np.lexsort((index, -scores))
    return labels[order].tolist()


def pool_masks(labels, same_mask):
    strict = list(same_mask)
    hardneg = [(labels[i] == 1) | same_mask[i] for i in range(len(labels))]
    return {"strict": strict, "hardneg": hardneg}


def query_metrics_for_pool(labels, scores, mask, pair_ids: List[str] | None = None):
    """One metric dict per kept query. A query needs both classes in the pool.

    When ``pair_ids`` is given, also return the kept ids in the same order.
    """
    rows = []
    kept_ids: List[str] = []
    meta = {"n_pos": 0, "n_neg": 0, "n_cross_type_pos_excluded": 0}
    for i in range(len(labels)):
        chosen = mask[i]
        y = labels[i][chosen]
        n_pos = int(y.sum())
        n_neg = int(y.shape[0] - n_pos)
        if n_pos == 0 or n_neg == 0:
            continue
        metrics = metrics_for_labels(order_labels(scores[i][chosen], y))
        if metrics is None:
            continue
        rows.append(metrics)
        if pair_ids is not None:
            kept_ids.append(pair_ids[i])
        meta["n_pos"] += n_pos
        meta["n_neg"] += n_neg
        meta["n_cross_type_pos_excluded"] += int(((labels[i] == 1) & ~chosen).sum())
    if pair_ids is not None:
        return rows, meta, kept_ids
    return rows, meta
