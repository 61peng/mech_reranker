#!/usr/bin/env python3
"""Fusion residual on the frozen listwise logit.

Both rerankers stay frozen. The MLP reads both cached streams: the listwise
logit, the evidence-link logit, and both last-token hidden states. The score is

    s = s_listwise + MLP(z_listwise, z_link, h_listwise, h_link)

The last linear layer starts at zero, so training begins as pure listwise.
The evidence-link score changes the ranking only through the residual. The
loss is the listwise softmax inside each query. ``s`` is not z-scored.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.eval.eval_rerank import metrics_for_labels  # noqa: E402
from pipeline.fusion.train_residual_gate import (  # noqa: E402
    format_metrics,
    gather_hidden,
    load_pair,
    split_queries,
)
from pipeline.fusion.global_fusion import listwise_loss, zscore  # noqa: E402

HIDDEN_DIR = "data/pipeline_output/training/revision/fusion/hidden"
DEFAULT_LISTWISE = os.path.join(HIDDEN_DIR, "train_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl")
DEFAULT_LINK = os.path.join(
    HIDDEN_DIR, "train_Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_link_23756.jsonl"
)
DEFAULT_OUTPUT = "data/pipeline_output/training/revision/fusion/fusion_residual.pt"


class FusionResidual(nn.Module):
    def __init__(self, hidden_size=1024, proj_size=64, mlp_hidden=32, dropout=0.1):
        super().__init__()
        self.norm_e = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.norm_re = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.proj_e = nn.Linear(hidden_size, proj_size, bias=False)
        self.proj_re = nn.Linear(hidden_size, proj_size, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(proj_size * 2 + 2, mlp_hidden, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z_e, z_re, h_e, h_re):
        packed = torch.cat(
            [
                z_e.unsqueeze(1),
                z_re.unsqueeze(1),
                self.proj_e(self.norm_e(h_e)),
                self.proj_re(self.norm_re(h_re)),
            ],
            dim=1,
        )
        return self.mlp(packed).squeeze(-1)


def usable_queries(queries):
    return [query for query in queries if float(query["labels"].sum()) > 0]


def fuse_query(model, query, hidden_e, hidden_re, device):
    logit = query["score_e"].to(device)
    z_e = zscore(logit)
    z_re = zscore(query["score_re"].to(device))
    h_e = gather_hidden(hidden_e, query["row_e"]).to(device)
    h_re = gather_hidden(hidden_re, query["row_re"]).to(device)
    residual = model(z_e, z_re, h_e, h_re)
    return logit + residual, residual


def mean_loss(model, queries, hidden_e, hidden_re, device):
    usable = usable_queries(queries)
    if not usable:
        raise ValueError("no query has a positive label")
    total = torch.zeros((), device=device)
    residual_abs = torch.zeros((), device=device)
    n_residual = 0
    for query in usable:
        scores, residual = fuse_query(model, query, hidden_e, hidden_re, device)
        total = total + listwise_loss(scores, query["labels"].to(device))
        residual_abs = residual_abs + residual.detach().abs().sum()
        n_residual += residual.numel()
    return total / len(usable), len(usable), residual_abs / max(n_residual, 1)


def ranking_metrics(model, queries, hidden_e, hidden_re, device):
    totals = {}
    count = 0
    model.eval()
    with torch.no_grad():
        for query in usable_queries(queries):
            scores, _ = fuse_query(model, query, hidden_e, hidden_re, device)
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


def train_residual(train_queries, val_queries, hidden_e, hidden_re, args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = FusionResidual(args.hidden_size, args.proj_size, args.mlp_hidden, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    usable = usable_queries(train_queries)
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_loss = float("inf")
    best_metrics = {}
    stall = 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        order = torch.randperm(len(usable)).tolist()
        running = 0.0
        seen = 0
        for start in range(0, len(order), args.batch_size):
            batch = [usable[index] for index in order[start:start + args.batch_size]]
            optimizer.zero_grad()
            loss, n_queries, _ = mean_loss(model, batch, hidden_e, hidden_re, device)
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * n_queries
            seen += n_queries
        model.eval()
        with torch.no_grad():
            if val_queries:
                val_loss, _, val_residual = mean_loss(model, val_queries, hidden_e, hidden_re, device)
                val_loss = float(val_loss)
                val_residual = float(val_residual)
            else:
                val_loss = running / seen
                val_residual = float("nan")
        row = {
            "epoch": epoch,
            "train_loss": running / seen,
            "val_loss": val_loss,
            "val_mean_abs_residual": val_residual,
        }
        marker = ""
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_metrics = ranking_metrics(model, val_queries, hidden_e, hidden_re, device)
            stall = 0
            marker = "  *"
        else:
            stall += 1
        history.append(row)
        print(
            f"epoch {epoch}  train_loss={row['train_loss']:.6f}  "
            f"val_loss={val_loss:.6f}  mean_abs_residual={val_residual:.4f}{marker}",
            flush=True,
        )
        if stall >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_loss, best_metrics, history


def save_checkpoint(path, model, args, meta, history, metrics, best_loss):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    config = {
        "hidden_size": args.hidden_size,
        "proj_size": args.proj_size,
        "mlp_hidden": args.mlp_hidden,
        "dropout": args.dropout,
    }
    torch.save({"state_dict": model.state_dict(), "config": config}, path)
    sidecar = os.path.splitext(path)[0] + ".json"
    payload = {
        **meta,
        **config,
        "listwise_jsonl": args.listwise_jsonl,
        "link_jsonl": args.link_jsonl,
        "listwise_hidden": args.listwise_hidden,
        "link_hidden": args.link_hidden,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "device": args.device,
        "best_val_loss": best_loss,
        "epochs_ran": history[-1]["epoch"] if history else 0,
        "history": history,
        "val_metrics": metrics,
        "formula": "s = s_listwise + MLP(z_listwise, z_link, h_listwise, h_link)",
    }
    with open(sidecar, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return sidecar


def load_model(path, device):
    blob = torch.load(path, map_location="cpu")
    model = FusionResidual(**blob["config"])
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()
    return model


def write_fused(path, queries, model, hidden_e, hidden_re, device):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        with torch.no_grad():
            for query in queries:
                scores, residual = fuse_query(model, query, hidden_e, hidden_re, device)
                scores = scores.detach().cpu()
                residual = residual.detach().cpu()
                rows = []
                for index, evidence_id in enumerate(query["evidence_ids"]):
                    rows.append({
                        "evidence_id": evidence_id,
                        "label": bool(float(query["labels"][index]) > 0),
                        "score_listwise": float(query["score_e"][index]),
                        "score_link": float(query["score_re"][index]),
                        "residual": float(residual[index]),
                        "final_score": float(scores[index]),
                    })
                rows.sort(key=lambda row: row["final_score"], reverse=True)
                for rank, row in enumerate(rows, start=1):
                    row["rank"] = rank
                handle.write(json.dumps({"pair_id": query["pair_id"], "results": rows}, ensure_ascii=False) + "\n")


def command_train(args):
    queries, meta, hidden_e, hidden_re = load_pair(args)
    train_queries, val_queries = split_queries(queries, args.val_ratio, args.seed)
    probe = FusionResidual(args.hidden_size, args.proj_size, args.mlp_hidden, args.dropout)
    n_params = sum(parameter.numel() for parameter in probe.parameters())
    print(f"Trainable parameters: {n_params}")
    print(
        f"Shared queries: {meta['n_shared']}  candidates: {meta['n_candidates']}  "
        f"with positive: {meta['n_with_positive']}"
    )
    print(f"Train queries: {len(train_queries)}  val queries: {len(val_queries)}  device: {args.device}")
    print("Val queries were already seen by both rerankers. The val metrics are only for early stopping.")
    model, best_loss, metrics, history = train_residual(
        train_queries, val_queries, hidden_e, hidden_re, args
    )
    meta["n_train_queries"] = len(train_queries)
    meta["n_val_queries"] = len(val_queries)
    sidecar = save_checkpoint(args.output, model, args, meta, history, metrics, best_loss)
    print(f"best val loss={best_loss:.6f}  epochs={history[-1]['epoch']}")
    print(f"Val {format_metrics(metrics)}")
    print(f"Saved to: {args.output}")
    print(f"Report: {sidecar}")


def command_apply(args):
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    queries, meta, hidden_e, hidden_re = load_pair(args)
    write_fused(args.output, queries, model, hidden_e, hidden_re, device)
    print(f"Queries: {meta['n_shared']}  candidates: {meta['n_candidates']}")
    print(f"Saved to: {args.output}")


def build_parser():
    parser = argparse.ArgumentParser(description="Train a zero-init fusion residual on the listwise logit.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--listwise_jsonl", default=DEFAULT_LISTWISE)
    train.add_argument("--link_jsonl", default=DEFAULT_LINK)
    train.add_argument("--listwise_hidden", default="")
    train.add_argument("--link_hidden", default="")
    train.add_argument("--output", default=DEFAULT_OUTPUT)
    train.add_argument("--proj_size", type=int, default=64)
    train.add_argument("--mlp_hidden", type=int, default=32)
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--weight_decay", type=float, default=1e-4)
    train.add_argument("--max_epochs", type=int, default=100)
    train.add_argument("--patience", type=int, default=15)
    train.add_argument("--batch_size", type=int, default=128)
    train.add_argument("--val_ratio", type=float, default=0.02)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="cpu")
    train.set_defaults(func=command_train)

    apply = subparsers.add_parser("apply")
    apply.add_argument("--checkpoint", default=DEFAULT_OUTPUT)
    apply.add_argument("--listwise_jsonl", required=True)
    apply.add_argument("--link_jsonl", required=True)
    apply.add_argument("--listwise_hidden", default="")
    apply.add_argument("--link_hidden", default="")
    apply.add_argument("--output", required=True)
    apply.add_argument("--device", default="cpu")
    apply.set_defaults(func=command_apply)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
