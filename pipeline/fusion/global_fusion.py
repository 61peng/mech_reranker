"""Learnable global fusion of two frozen reranker logits.

``s = z(s_E) + softplus(theta) * z(s_RE)``. ``z`` is the z-score inside one
query's candidate list. Both inputs are ``yes_logit - no_logit``. A file that
only stores ``P(yes)`` is converted back to that logit before z-scoring.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from pipeline.fusion.fuse_relation_bce import finite_logit_cap, load_by_pair, rank_logit


def infer_kind(rows: Dict[str, dict]) -> str:
    """``logit`` when the file stores yes_logit - no_logit, else ``prob``."""
    for row in rows.values():
        for item in row["results"]:
            if "yes_prob" in item or "score_re" in item:
                return "logit"
            score = float(item["score"])
            if score < 0.0 or score > 1.0:
                return "logit"
    return "prob"


def raw_logit(item: dict, kind: str, cap: Optional[float]) -> float:
    if kind == "prob":
        return rank_logit(float(item["score"]), cap)
    if "score_re" in item:
        return float(item["score_re"])
    return float(item["score"])


def zscore(values: torch.Tensor) -> torch.Tensor:
    return (values - values.mean()) / (values.std(unbiased=False) + 1e-6)


def listwise_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    targets = labels / labels.sum().clamp_min(1)
    return -(targets * F.log_softmax(scores, dim=0)).sum()


def align_queries(
    rank_rows: Dict[str, dict],
    relation_rows: Dict[str, dict],
    rank_kind: str,
    relation_kind: str,
) -> Tuple[List[dict], dict]:
    missing = sorted(set(rank_rows) - set(relation_rows))
    if missing:
        raise ValueError(f"relation file is missing {len(missing)} pair_ids, first {missing[0]}")
    rank_cap = finite_logit_cap(rank_rows) if rank_kind == "prob" else None
    relation_cap = finite_logit_cap(relation_rows) if relation_kind == "prob" else None
    queries = []
    n_missing = n_candidates = n_positive_queries = 0
    for pair_id, rank_row in rank_rows.items():
        relation_by_id = {
            item["evidence_id"]: raw_logit(item, relation_kind, relation_cap)
            for item in relation_rows[pair_id]["results"]
        }
        scores_e = []
        scores_re = []
        labels = []
        evidence_ids = []
        for item in rank_row["results"]:
            evidence_id = item["evidence_id"]
            evidence_ids.append(evidence_id)
            scores_e.append(raw_logit(item, rank_kind, rank_cap))
            if evidence_id in relation_by_id:
                scores_re.append(relation_by_id[evidence_id])
            else:
                scores_re.append(0.0)
                n_missing += 1
            labels.append(1.0 if item.get("label") else 0.0)
            n_candidates += 1
        label_tensor = torch.tensor(labels, dtype=torch.float32)
        if float(label_tensor.sum()) > 0:
            n_positive_queries += 1
        score_e = torch.tensor(scores_e, dtype=torch.float32)
        score_re = torch.tensor(scores_re, dtype=torch.float32)
        queries.append({
            "pair_id": pair_id,
            "evidence_ids": evidence_ids,
            "score_e": score_e,
            "score_re": score_re,
            "z_e": zscore(score_e),
            "z_re": zscore(score_re),
            "labels": label_tensor,
        })
    meta = {
        "rank_kind": rank_kind,
        "relation_kind": relation_kind,
        "rank_logit_cap": rank_cap,
        "relation_logit_cap": relation_cap,
        "n_queries": len(queries),
        "n_queries_with_positive": n_positive_queries,
        "n_candidates": n_candidates,
        "n_missing_relation": n_missing,
    }
    return queries, meta


def fusion_scores(query: dict, lam: torch.Tensor) -> torch.Tensor:
    return query["z_e"] + lam * query["z_re"]


def train_lambda(
    queries: Sequence[dict],
    init_theta: float,
    lr: float,
    max_epochs: int,
    patience: int,
    tol: float,
) -> dict:
    trainable = [query for query in queries if float(query["labels"].sum()) > 0]
    if not trainable:
        raise ValueError("no query has a positive label")
    theta = torch.nn.Parameter(torch.tensor(float(init_theta)))
    optimizer = torch.optim.Adam([theta], lr=lr)
    history = []
    best_loss = math.inf
    best_theta = float(theta.detach())
    stall = 0
    for epoch in range(1, max_epochs + 1):
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float32)
        for query in trainable:
            lam = F.softplus(theta)
            total = total + listwise_loss(fusion_scores(query, lam), query["labels"])
        loss = total / len(trainable)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach())
        lam_value = float(F.softplus(theta).detach())
        history.append({"epoch": epoch, "loss": loss_value, "lambda": lam_value})
        if best_loss - loss_value > tol:
            best_loss = loss_value
            best_theta = float(theta.detach())
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                break
    return {
        "theta": best_theta,
        "lambda": float(F.softplus(torch.tensor(best_theta))),
        "final_epoch_theta": float(theta.detach()),
        "final_epoch_lambda": float(F.softplus(theta).detach()),
        "best_loss": best_loss,
        "epochs_ran": history[-1]["epoch"],
        "history": history,
        "n_train_queries": len(trainable),
    }


def fused_record(query: dict, lam: float, seed: int) -> dict:
    scores = fusion_scores(query, torch.tensor(float(lam)))
    rng = random.Random(f"{seed}\0{query['pair_id']}")
    rows = []
    for index, evidence_id in enumerate(query["evidence_ids"]):
        rows.append({
            "evidence_id": evidence_id,
            "label": bool(float(query["labels"][index]) > 0),
            "score_e": float(query["score_e"][index]),
            "score_re": float(query["score_re"][index]),
            "z_e": float(query["z_e"][index]),
            "z_re": float(query["z_re"][index]),
            "final_score": float(scores[index]),
            "tie_break": rng.random(),
        })
    rows.sort(key=lambda row: (row["final_score"], row["tie_break"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row.pop("tie_break")
        row["rank"] = rank
    return {"pair_id": query["pair_id"], "lambda": lam, "results": rows}


def calibration_metrics(queries: Sequence[dict], lam: float, seed: int) -> dict:
    from pipeline.eval.eval_rerank import metrics_for_labels

    totals = {}
    n_queries = 0
    for query in queries:
        labels = [1 if item["label"] else 0 for item in fused_record(query, lam, seed)["results"]]
        metrics = metrics_for_labels(labels)
        if metrics is None:
            continue
        n_queries += 1
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
    if n_queries == 0:
        return {}
    return {key: value / n_queries for key, value in totals.items()}
