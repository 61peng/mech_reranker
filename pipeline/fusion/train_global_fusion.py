#!/usr/bin/env python3
"""Train an MLP to fuse a frozen listwise LoRA and a frozen evidence gate.

Both models stay fixed, so their logits are read from score files instead of
being recomputed. The fused score of one candidate is

    z(s_LoRA) + MLP(s_LoRA, s_gate, logits, within-query z-scores)

The MLP is zero at initialization, so the ranking starts as the listwise
order. Only the MLP is updated, with the listwise softmax loss inside each
query. A held-out slice of these queries is for early stopping. The test set
is not read here.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.eval.eval_rerank import metrics_for_labels  # noqa: E402
from pipeline.fusion.fuse_relation_bce import finite_logit_cap, load_by_pair  # noqa: E402
from pipeline.fusion.global_fusion import infer_kind, listwise_loss, raw_logit  # noqa: E402

FEATURE_NAMES = [
    "rank_logit",
    "gate_margin",
    "positive_logit",
    "negative_logit",
    "z_rank",
    "z_gate",
]


class FusionMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def gate_parts(item: dict, kind: str, cap):
    if item.get("positive_logit") is not None and item.get("negative_logit") is not None:
        positive = float(item["positive_logit"])
        negative = float(item["negative_logit"])
        return positive - negative, positive, negative
    margin = raw_logit(item, kind, cap)
    return margin, margin, 0.0


def align_queries(rank_rows, gate_rows, rank_kind, gate_kind):
    rank_cap = finite_logit_cap(rank_rows) if rank_kind == "prob" else None
    gate_cap = finite_logit_cap(gate_rows) if gate_kind == "prob" else None
    shared = [pair_id for pair_id in rank_rows if pair_id in gate_rows]
    queries = []
    missing_evidence = 0
    for pair_id in shared:
        gate_by_id = {item["evidence_id"]: item for item in gate_rows[pair_id]["results"]}
        raw = []
        evidence_ids = []
        labels = []
        for item in rank_rows[pair_id]["results"]:
            evidence_id = item["evidence_id"]
            gate_item = gate_by_id.get(evidence_id)
            if gate_item is None:
                missing_evidence += 1
                continue
            margin, positive, negative = gate_parts(gate_item, gate_kind, gate_cap)
            raw.append((
                raw_logit(item, rank_kind, rank_cap),
                margin,
                positive,
                negative,
            ))
            evidence_ids.append(evidence_id)
            labels.append(1.0 if item.get("label") else 0.0)
        if not raw:
            continue
        queries.append({
            "pair_id": pair_id,
            "evidence_ids": evidence_ids,
            "labels": torch.tensor(labels, dtype=torch.float32),
            "raw": torch.tensor(raw, dtype=torch.float32),
        })
    meta = {
        "n_rank": len(rank_rows),
        "n_gate": len(gate_rows),
        "n_shared": len(queries),
        "n_candidates": sum(query["raw"].shape[0] for query in queries),
        "n_with_positive": sum(float(query["labels"].sum()) > 0 for query in queries),
        "missing_evidence": missing_evidence,
        "rank_kind": rank_kind,
        "gate_kind": gate_kind,
    }
    return queries, meta


def standardization(queries):
    raw = torch.cat([query["raw"] for query in queries], dim=0)
    mean = raw.mean(dim=0)
    std = raw.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


def zscore(values: torch.Tensor) -> torch.Tensor:
    return (values - values.mean()) / (values.std(unbiased=False) + 1e-6)


def features_of(query, mean, std):
    raw = (query["raw"] - mean) / std
    z_rank = zscore(query["raw"][:, 0])
    z_gate = zscore(query["raw"][:, 1])
    return torch.cat([raw, z_rank.unsqueeze(1), z_gate.unsqueeze(1)], dim=1)


def fused_scores(model, query, mean, std):
    features = features_of(query, mean, std)
    return zscore(query["raw"][:, 0]) + model(features)


def split_queries(queries, val_ratio, seed):
    order = list(range(len(queries)))
    random.Random(seed).shuffle(order)
    if val_ratio <= 0 or len(queries) < 2:
        return queries, []
    n_val = min(max(int(round(len(queries) * val_ratio)), 1), len(queries) - 1)
    val_ids = set(order[:n_val])
    train = [query for index, query in enumerate(queries) if index not in val_ids]
    val = [query for index, query in enumerate(queries) if index in val_ids]
    return train, val


def ranking_metrics(model, queries, mean, std):
    totals = {}
    count = 0
    for query in queries:
        if float(query["labels"].sum()) <= 0:
            continue
        scores = fused_scores(model, query, mean, std).detach()
        order = torch.argsort(scores, descending=True).tolist()
        labels = [int(query["labels"][index]) for index in order]
        metrics = metrics_for_labels(labels)
        if metrics is None:
            continue
        count += 1
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
    if count == 0:
        return {}
    return {key: value / count for key, value in totals.items()}


def mean_loss(model, queries, mean, std):
    usable = [query for query in queries if float(query["labels"].sum()) > 0]
    if not usable:
        raise ValueError("no query has a positive label")
    total = torch.zeros(())
    for query in usable:
        total = total + listwise_loss(fused_scores(model, query, mean, std), query["labels"])
    return total / len(usable), len(usable)


def train_mlp(train_queries, val_queries, hidden, lr, weight_decay, max_epochs, patience, batch_size):
    mean, std = standardization(train_queries)
    model = FusionMLP(len(FEATURE_NAMES), hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    usable = [query for query in train_queries if float(query["labels"].sum()) > 0]
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_loss = float("inf")
    stall = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(usable)).tolist()
        running = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            batch = [usable[index] for index in order[start:start + batch_size]]
            optimizer.zero_grad()
            loss, n_queries = mean_loss(model, batch, mean, std)
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * n_queries
            seen += n_queries
        model.eval()
        with torch.no_grad():
            val_loss = float(mean_loss(model, val_queries, mean, std)[0]) if val_queries else running / seen
        history.append({"epoch": epoch, "train_loss": running / seen, "val_loss": val_loss})
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, mean, std, best_loss, history


def save_checkpoint(path, model, mean, std, hidden, meta, history, metrics):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": mean,
            "std": std,
            "hidden": hidden,
            "feature_names": FEATURE_NAMES,
        },
        path,
    )
    sidecar = os.path.splitext(path)[0] + ".json"
    with open(sidecar, "w", encoding="utf-8") as handle:
        json.dump({**meta, "history": history, "val_metrics": metrics, "best_val_loss": history and min(row["val_loss"] for row in history)}, handle, indent=2)
    return sidecar


def load_checkpoint(path):
    blob = torch.load(path, map_location="cpu")
    model = FusionMLP(len(blob["feature_names"]), blob["hidden"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob["mean"], blob["std"]


def write_fused(path, queries, model, mean, std, seed):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for query in queries:
            scores = fused_scores(model, query, mean, std).detach()
            rng = random.Random(f"{seed}\0{query['pair_id']}")
            rows = []
            for index, evidence_id in enumerate(query["evidence_ids"]):
                rows.append({
                    "evidence_id": evidence_id,
                    "label": bool(float(query["labels"][index]) > 0),
                    "score_lora": float(query["raw"][index, 0]),
                    "score_gate": float(query["raw"][index, 1]),
                    "score": float(scores[index]),
                    "final_score": float(scores[index]),
                    "tie_break": rng.random(),
                })
            rows.sort(key=lambda row: (row["final_score"], row["tie_break"]), reverse=True)
            for rank, row in enumerate(rows, start=1):
                row.pop("tie_break")
                row["rank"] = rank
            handle.write(json.dumps({"pair_id": query["pair_id"], "results": rows}, ensure_ascii=False) + "\n")


def load_aligned(rank_jsonl, gate_jsonl, rank_kind, gate_kind):
    rank_rows = load_by_pair(rank_jsonl)
    gate_rows = load_by_pair(gate_jsonl)
    rank_kind = infer_kind(rank_rows) if rank_kind == "auto" else rank_kind
    gate_kind = infer_kind(gate_rows) if gate_kind == "auto" else gate_kind
    return align_queries(rank_rows, gate_rows, rank_kind, gate_kind)


def format_metrics(metrics):
    if not metrics:
        return ""
    return (
        f"Hit@1={100 * metrics['Hit@1']:.2f}  "
        f"MRR={100 * metrics['MRR']:.2f}  "
        f"nDCG@10={100 * metrics['nDCG@10']:.2f}"
    )


def command_train(args):
    queries, meta = load_aligned(args.rank_jsonl, args.gate_jsonl, args.rank_kind, args.gate_kind)
    train_queries, val_queries = split_queries(queries, args.val_ratio, args.seed)
    model, mean, std, best_loss, history = train_mlp(
        train_queries,
        val_queries,
        hidden=args.hidden,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
    )
    metrics = ranking_metrics(model, val_queries, mean, std)
    meta.update({
        "rank_jsonl": args.rank_jsonl,
        "gate_jsonl": args.gate_jsonl,
        "hidden": args.hidden,
        "lr": args.lr,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "n_train_queries": len(train_queries),
        "n_val_queries": len(val_queries),
        "epochs_ran": history[-1]["epoch"],
        "best_val_loss": best_loss,
    })
    sidecar = save_checkpoint(args.output, model, mean, std, args.hidden, meta, history, metrics)
    print(f"Rank scores: {meta['rank_kind']}  gate scores: {meta['gate_kind']}")
    print(f"Shared queries: {meta['n_shared']}  train: {len(train_queries)}  val: {len(val_queries)}")
    print(f"Candidates missing a gate score: {meta['missing_evidence']}")
    print(f"best val loss={best_loss:.6f}  epochs={history[-1]['epoch']}")
    print(f"Val {format_metrics(metrics)}")
    print(f"Saved to: {args.output}")
    print(f"Report: {sidecar}")


def command_apply(args):
    model, mean, std = load_checkpoint(args.checkpoint)
    queries, meta = load_aligned(args.rank_jsonl, args.gate_jsonl, args.rank_kind, args.gate_kind)
    write_fused(args.output, queries, model, mean, std, args.seed)
    print(f"Queries: {meta['n_shared']}  candidates: {meta['n_candidates']}")
    print(f"Saved to: {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Train or apply an MLP fusion of frozen listwise and gate scores.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--rank_jsonl", required=True)
    train.add_argument("--gate_jsonl", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--rank_kind", choices=["auto", "prob", "logit"], default="auto")
    train.add_argument("--gate_kind", choices=["auto", "prob", "logit"], default="auto")
    train.add_argument("--hidden", type=int, default=32)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--weight_decay", type=float, default=1e-4)
    train.add_argument("--max_epochs", type=int, default=100)
    train.add_argument("--patience", type=int, default=15)
    train.add_argument("--batch_size", type=int, default=128)
    train.add_argument("--val_ratio", type=float, default=0.02)
    train.add_argument("--seed", type=int, default=42)
    train.set_defaults(func=command_train)

    apply = subparsers.add_parser("apply")
    apply.add_argument("--rank_jsonl", required=True)
    apply.add_argument("--gate_jsonl", required=True)
    apply.add_argument("--checkpoint", required=True)
    apply.add_argument("--output", required=True)
    apply.add_argument("--rank_kind", choices=["auto", "prob", "logit"], default="auto")
    apply.add_argument("--gate_kind", choices=["auto", "prob", "logit"], default="auto")
    apply.add_argument("--seed", type=int, default=0)
    apply.set_defaults(func=command_apply)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
