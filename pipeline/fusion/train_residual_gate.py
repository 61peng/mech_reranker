#!/usr/bin/env python3
"""Train a residual gate on cached reranker logits and last-token hidden states.

The two Qwen3-Rerankers stay frozen. ``extract_fusion_hidden.py`` already ran
them, so this script never reads raw text and never loads those models. The
text is represented by the saved 1024-d last-token states. Only the gate is
trained:

    u_E  = W_E LayerNorm(h_E)     # 1024 -> 64
    u_RE = W_RE LayerNorm(h_RE)
    alpha = sigmoid(MLP(z_E, z_RE, u_E, u_RE))
    s = (1 - alpha) z_E + alpha z_RE

``z`` is the within-query z-score of ``log P(yes) - log P(no)``. ``s`` is not
z-scored again. Hidden states are layer-normalized so they do not drown the
two z-scores. The last linear weight starts at 0 and its bias stays fixed at
-4, so alpha begins near 0.018 and can move only when the features of that
candidate support it.

The gate is about 1.4e5 parameters. A step is two small matmuls on cached
vectors, which is why the default device is CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.eval.eval_rerank import metrics_for_labels  # noqa: E402
from pipeline.fusion.global_fusion import listwise_loss, zscore  # noqa: E402

HIDDEN_DIR = "data/pipeline_output/training/revision/fusion/hidden"
DEFAULT_LISTWISE = os.path.join(HIDDEN_DIR, "train_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl")
DEFAULT_LINK = os.path.join(
    HIDDEN_DIR, "train_Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_link_23756.jsonl"
)
DEFAULT_OUTPUT = "data/pipeline_output/training/revision/fusion/residual_gate.pt"


class ResidualGate(nn.Module):
    def __init__(self, hidden_size=1024, proj_size=64, mlp_hidden=32, dropout=0.1, gate_bias=-4.0):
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
        nn.init.constant_(self.mlp[-1].bias, gate_bias)
        self.mlp[-1].bias.requires_grad_(False)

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
        alpha = torch.sigmoid(self.mlp(packed).squeeze(-1))
        scores = z_e + alpha * (z_re - z_e)
        return scores, alpha


def hidden_path_for(jsonl_path, hidden_path):
    if hidden_path:
        return hidden_path
    if jsonl_path.endswith(".jsonl"):
        return jsonl_path[: -len(".jsonl")] + ".f16"
    return jsonl_path + ".f16"


def read_meta(hidden_path):
    meta_path = hidden_path[: -len(".f16")] + ".meta.json" if hidden_path.endswith(".f16") else hidden_path + ".meta.json"
    if not os.path.exists(meta_path):
        return {"hidden_size": 1024}
    with open(meta_path, encoding="utf-8") as handle:
        return json.load(handle)


def open_hidden(path, hidden_size):
    row_bytes = hidden_size * np.dtype(np.float16).itemsize
    nbytes = os.path.getsize(path)
    if nbytes % row_bytes != 0:
        raise ValueError(f"{path} size {nbytes} is not a multiple of hidden row {row_bytes}")
    n_rows = nbytes // row_bytes
    matrix = np.memmap(path, dtype=np.float16, mode="r", shape=(n_rows, hidden_size))
    return matrix, n_rows


def iter_records(path):
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number} is not valid JSON. Wait until extract_fusion_hidden.py finishes."
                ) from exc


def index_side(path):
    """Map pair_id -> evidence rows that have a hidden state."""
    queries = {}
    n_rows = 0
    n_missing = 0
    for record in iter_records(path):
        by_id = {}
        for item in record["results"]:
            if item.get("hidden_row") is None:
                n_missing += 1
                continue
            by_id[item["evidence_id"]] = {
                "score": float(item["score"]),
                "hidden_row": int(item["hidden_row"]),
                "label": bool(item.get("label", False)),
            }
            n_rows += 1
        queries[record["pair_id"]] = by_id
    return queries, {"n_queries": len(queries), "n_hidden": n_rows, "n_missing_hidden": n_missing}


def align_queries(listwise_index, link_index, n_listwise_rows, n_link_rows):
    shared = [pair_id for pair_id in listwise_index if pair_id in link_index]
    queries = []
    dropped_listwise = 0
    dropped_link = 0
    label_mismatch = 0
    for pair_id in shared:
        link_by_id = link_index[pair_id]
        evidence_ids = []
        labels = []
        score_e = []
        score_re = []
        row_e = []
        row_re = []
        for evidence_id, item in listwise_index[pair_id].items():
            other = link_by_id.get(evidence_id)
            if other is None:
                dropped_listwise += 1
                continue
            if item["hidden_row"] >= n_listwise_rows or other["hidden_row"] >= n_link_rows:
                raise ValueError(
                    f"hidden_row past the end of an .f16 file for {pair_id}. Extract is still writing."
                )
            if item["label"] != other["label"]:
                label_mismatch += 1
            evidence_ids.append(evidence_id)
            labels.append(1.0 if item["label"] else 0.0)
            score_e.append(item["score"])
            score_re.append(other["score"])
            row_e.append(item["hidden_row"])
            row_re.append(other["hidden_row"])
        dropped_link += sum(evidence_id not in listwise_index[pair_id] for evidence_id in link_by_id)
        if not evidence_ids:
            continue
        queries.append({
            "pair_id": pair_id,
            "evidence_ids": evidence_ids,
            "labels": torch.tensor(labels, dtype=torch.float32),
            "score_e": torch.tensor(score_e, dtype=torch.float32),
            "score_re": torch.tensor(score_re, dtype=torch.float32),
            "row_e": np.asarray(row_e, dtype=np.int64),
            "row_re": np.asarray(row_re, dtype=np.int64),
        })
    meta = {
        "n_listwise_queries": len(listwise_index),
        "n_link_queries": len(link_index),
        "n_shared": len(queries),
        "n_candidates": sum(query["labels"].shape[0] for query in queries),
        "n_with_positive": sum(float(query["labels"].sum()) > 0 for query in queries),
        "dropped_listwise_only": dropped_listwise,
        "dropped_link_only": dropped_link,
        "label_mismatch": label_mismatch,
    }
    return queries, meta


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


def gather_hidden(matrix, rows):
    return torch.from_numpy(np.asarray(matrix[rows], dtype=np.float32))


def fuse_query(model, query, hidden_e, hidden_re, device):
    z_e = zscore(query["score_e"].to(device))
    z_re = zscore(query["score_re"].to(device))
    h_e = gather_hidden(hidden_e, query["row_e"]).to(device)
    h_re = gather_hidden(hidden_re, query["row_re"]).to(device)
    return model(z_e, z_re, h_e, h_re)


def usable_queries(queries):
    return [query for query in queries if float(query["labels"].sum()) > 0]


def mean_loss(model, queries, hidden_e, hidden_re, device):
    usable = usable_queries(queries)
    if not usable:
        raise ValueError("no query has a positive label")
    total = torch.zeros((), device=device)
    alpha_sum = torch.zeros((), device=device)
    n_alpha = 0
    for query in usable:
        scores, alpha = fuse_query(model, query, hidden_e, hidden_re, device)
        total = total + listwise_loss(scores, query["labels"].to(device))
        alpha_sum = alpha_sum + alpha.detach().sum()
        n_alpha += alpha.numel()
    return total / len(usable), len(usable), alpha_sum / max(n_alpha, 1)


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


def format_metrics(metrics):
    if not metrics:
        return ""
    return (
        f"Hit@1={100 * metrics['Hit@1']:.2f}  "
        f"MRR={100 * metrics['MRR']:.2f}  "
        f"MAP={100 * metrics['MAP']:.2f}  "
        f"R-Precision={100 * metrics['R-Precision']:.2f}  "
        f"nDCG@10={100 * metrics['nDCG@10']:.2f}"
    )


def train_gate(train_queries, val_queries, hidden_e, hidden_re, args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = ResidualGate(
        hidden_size=args.hidden_size,
        proj_size=args.proj_size,
        mlp_hidden=args.mlp_hidden,
        dropout=args.dropout,
        gate_bias=args.gate_bias,
    ).to(device)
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
                val_loss, _, val_alpha = mean_loss(model, val_queries, hidden_e, hidden_re, device)
                val_loss = float(val_loss)
                val_alpha = float(val_alpha)
            else:
                val_loss = running / seen
                val_alpha = float("nan")
        row = {
            "epoch": epoch,
            "train_loss": running / seen,
            "val_loss": val_loss,
            "val_mean_alpha": val_alpha,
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
            f"val_loss={val_loss:.6f}  mean_alpha={val_alpha:.4f}{marker}",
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
        "gate_bias": args.gate_bias,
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
        "formula": "s = (1 - alpha) z(s_E) + alpha z(s_RE)",
        "alpha": "sigmoid(MLP(z_E, z_RE, W_E h_E, W_RE h_RE))",
    }
    with open(sidecar, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return sidecar


def load_model(path, device):
    blob = torch.load(path, map_location="cpu")
    model = ResidualGate(**blob["config"])
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()
    return model


def load_pair(args):
    listwise_hidden = hidden_path_for(args.listwise_jsonl, args.listwise_hidden)
    link_hidden = hidden_path_for(args.link_jsonl, args.link_hidden)
    args.listwise_hidden = listwise_hidden
    args.link_hidden = link_hidden
    listwise_meta = read_meta(listwise_hidden)
    link_meta = read_meta(link_hidden)
    hidden_size = int(listwise_meta["hidden_size"])
    if int(link_meta["hidden_size"]) != hidden_size:
        raise ValueError(
            f"hidden sizes differ: listwise {hidden_size}, link {link_meta['hidden_size']}"
        )
    args.hidden_size = hidden_size
    hidden_e, n_listwise_rows = open_hidden(listwise_hidden, hidden_size)
    hidden_re, n_link_rows = open_hidden(link_hidden, hidden_size)
    listwise_index, listwise_info = index_side(args.listwise_jsonl)
    link_index, link_info = index_side(args.link_jsonl)
    queries, meta = align_queries(listwise_index, link_index, n_listwise_rows, n_link_rows)
    meta.update({
        "listwise_index": listwise_info,
        "link_index": link_info,
        "n_listwise_hidden_rows": n_listwise_rows,
        "n_link_hidden_rows": n_link_rows,
        "hidden_size": hidden_size,
    })
    return queries, meta, hidden_e, hidden_re


def write_fused(path, queries, model, hidden_e, hidden_re, device):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        with torch.no_grad():
            for query in queries:
                z_e = zscore(query["score_e"])
                z_re = zscore(query["score_re"])
                scores, alpha = fuse_query(model, query, hidden_e, hidden_re, device)
                scores = scores.detach().cpu()
                alpha = alpha.detach().cpu()
                rows = []
                for index, evidence_id in enumerate(query["evidence_ids"]):
                    rows.append({
                        "evidence_id": evidence_id,
                        "label": bool(float(query["labels"][index]) > 0),
                        "score_e": float(query["score_e"][index]),
                        "score_re": float(query["score_re"][index]),
                        "z_e": float(z_e[index]),
                        "z_re": float(z_re[index]),
                        "alpha": float(alpha[index]),
                        "final_score": float(scores[index]),
                    })
                rows.sort(key=lambda row: row["final_score"], reverse=True)
                for rank, row in enumerate(rows, start=1):
                    row["rank"] = rank
                handle.write(json.dumps({"pair_id": query["pair_id"], "results": rows}, ensure_ascii=False) + "\n")


def command_train(args):
    queries, meta, hidden_e, hidden_re = load_pair(args)
    train_queries, val_queries = split_queries(queries, args.val_ratio, args.seed)
    model = ResidualGate(hidden_size=args.hidden_size, proj_size=args.proj_size, mlp_hidden=args.mlp_hidden)
    n_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"Trainable parameters: {n_params}")
    print(
        f"Shared queries: {meta['n_shared']}  candidates: {meta['n_candidates']}  "
        f"with positive: {meta['n_with_positive']}"
    )
    print(
        f"Dropped listwise-only: {meta['dropped_listwise_only']}  "
        f"link-only: {meta['dropped_link_only']}  label mismatch: {meta['label_mismatch']}"
    )
    print(f"Train queries: {len(train_queries)}  val queries: {len(val_queries)}  device: {args.device}")
    print("Val queries were already seen by both rerankers. The val metrics are only for early stopping.")
    model, best_loss, metrics, history = train_gate(train_queries, val_queries, hidden_e, hidden_re, args)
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
    parser = argparse.ArgumentParser(description="Train or apply the residual hidden-state gate.")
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
    train.add_argument("--gate_bias", type=float, default=-4.0)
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
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
