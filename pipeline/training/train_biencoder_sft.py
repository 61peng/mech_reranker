#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7"  # Adjust as needed, or switch to dynamic config
import json
import math
import random
from dataclasses import dataclass
from typing import List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from tqdm import tqdm


# =========================================================
# 0. Fixed config: edit only here
# =========================================================
CONFIG = {
    # Training mode: "pointwise" or "listwise"
    "train_mode": "listwise",

    # Model type: "matscibert" or "specter2"
    "model_type": "specter2",

    # Model paths
    "matscibert_model_name": "model/base_model/matscibert",
    "specter2_model_name": "model/base_model/specter2_base",   # For a local model, set to the local path

    # Data paths
    "pointwise_path": "data/pipeline_output/training/biencoder_pairs/balanced_query_doc_pairs.jsonl",
    "listwise_path": "data/pipeline_output/training/biencoder_pairs/listwise_groups.jsonl",

    # Output root directory
    "output_root": "model/trained_model/biencoder",

    # Auto-split validation set
    "dev_ratio": 0.1,
    "split_seed": 42,

    # Encoding
    "pooling": "mean",          # cls / mean / pooler
    "normalize": True,
    "query_max_length": 128,
    "doc_max_length": 256,

    # Training hyperparameters
    "num_epochs": 3,
    "train_batch_size": 32,     # pair batch for pointwise; group batch for listwise
    "eval_batch_size": 64,      # may be auto-overridden to a smaller value in listwise mode
    "gradient_accumulation_steps": 1,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "num_workers": 4,
    "bf16": True,
    "seed": 42,
    "log_steps": 50,

    # Initial value for the learnable temperature mapping cosine -> logits
    "init_scale": 20.0,

    # Prefer a smaller batch size in listwise mode
    "listwise_train_batch_size": 8,
    "listwise_eval_batch_size": 8,
}


# =========================================================
# 1. Utility functions
# =========================================================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(path: str, obj: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"Invalid JSON at line {line_idx} in {path}: {e}")
    return rows


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_train_dev(rows: List[Dict[str, Any]], dev_ratio: float, seed: int):
    rng = random.Random(seed)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    n_dev = max(1, int(len(rows) * dev_ratio))
    dev_idxs = set(idxs[:n_dev])
    train_rows = [rows[i] for i in range(len(rows)) if i not in dev_idxs]
    dev_rows = [rows[i] for i in range(len(rows)) if i in dev_idxs]
    return train_rows, dev_rows


def safe_mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


# =========================================================
# 2. Dataset
# =========================================================
class PointwiseDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return {
            "pair_id": row.get("pair_id", ""),
            "uid": row.get("uid", ""),
            "query": row["query"],
            "doc": row["doc"],
            "label": float(row["label"]),
        }


class ListwiseDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


@dataclass
class PointwiseBatch:
    query_input: Dict[str, torch.Tensor]
    doc_input: Dict[str, torch.Tensor]
    labels: torch.Tensor
    meta: List[Dict[str, Any]]


@dataclass
class ListwiseBatch:
    group_pair_ids: List[str]
    group_sizes: List[int]
    query_input: Dict[str, torch.Tensor]
    doc_input: Dict[str, torch.Tensor]
    labels: List[torch.Tensor]
    meta: List[List[Dict[str, Any]]]


class PointwiseCollator:
    def __init__(self, tokenizer, query_max_length=128, doc_max_length=256):
        self.tokenizer = tokenizer
        self.query_max_length = query_max_length
        self.doc_max_length = doc_max_length

    def __call__(self, features: List[Dict[str, Any]]) -> PointwiseBatch:
        queries = [x["query"] for x in features]
        docs = [x["doc"] for x in features]
        labels = torch.tensor([x["label"] for x in features], dtype=torch.float)

        query_input = self.tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=self.query_max_length,
            return_tensors="pt",
        )
        doc_input = self.tokenizer(
            docs,
            padding=True,
            truncation=True,
            max_length=self.doc_max_length,
            return_tensors="pt",
        )

        meta = [
            {
                "pair_id": x["pair_id"],
                "uid": x["uid"],
                "query": x["query"],
                "doc": x["doc"],
                "label": x["label"],
            }
            for x in features
        ]

        return PointwiseBatch(
            query_input=query_input,
            doc_input=doc_input,
            labels=labels,
            meta=meta,
        )


class ListwiseCollator:
    def __init__(self, tokenizer, query_max_length=128, doc_max_length=256):
        self.tokenizer = tokenizer
        self.query_max_length = query_max_length
        self.doc_max_length = doc_max_length

    def __call__(self, groups: List[Dict[str, Any]]) -> ListwiseBatch:
        flat_queries = []
        flat_docs = []
        group_sizes = []
        labels = []
        group_pair_ids = []
        meta = []

        for g in groups:
            query = g["query"]
            candidates = g["candidates"]

            group_pair_ids.append(g["pair_id"])
            group_sizes.append(len(candidates))

            cur_labels = []
            cur_meta = []

            for c in candidates:
                flat_queries.append(query)
                flat_docs.append(c["doc"])
                cur_labels.append(int(c["label"]))
                cur_meta.append({
                    "pair_id": g["pair_id"],
                    "uid": c.get("uid", ""),
                    "doc": c["doc"],
                    "label": int(c["label"]),
                    "evidence_id": c.get("evidence_id", None),
                })

            labels.append(torch.tensor(cur_labels, dtype=torch.float))
            meta.append(cur_meta)

        query_input = self.tokenizer(
            flat_queries,
            padding=True,
            truncation=True,
            max_length=self.query_max_length,
            return_tensors="pt",
        )
        doc_input = self.tokenizer(
            flat_docs,
            padding=True,
            truncation=True,
            max_length=self.doc_max_length,
            return_tensors="pt",
        )

        return ListwiseBatch(
            group_pair_ids=group_pair_ids,
            group_sizes=group_sizes,
            query_input=query_input,
            doc_input=doc_input,
            labels=labels,
            meta=meta,
        )


# =========================================================
# 3. Model
# =========================================================
class BiEncoderModel(nn.Module):
    def __init__(self, model_name: str, pooling="mean", normalize=True, init_scale=20.0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.pooling = pooling
        self.normalize = normalize
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(init_scale, dtype=torch.float)))

    def mean_pooling(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return summed / counts

    def encode(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = self.encoder(**inputs)

        if self.pooling == "cls":
            emb = outputs.last_hidden_state[:, 0]
        elif self.pooling == "mean":
            emb = self.mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        elif self.pooling == "pooler":
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                emb = outputs.pooler_output
            else:
                emb = outputs.last_hidden_state[:, 0]
        else:
            raise ValueError(f"Unsupported pooling: {self.pooling}")

        if self.normalize:
            emb = F.normalize(emb, p=2, dim=1)
        return emb

    def forward(self, query_input: Dict[str, torch.Tensor], doc_input: Dict[str, torch.Tensor]):
        q = self.encode(query_input)
        d = self.encode(doc_input)
        cosine = (q * d).sum(dim=1)
        scale = self.logit_scale.exp().clamp(max=100)
        logits = cosine * scale
        return {
            "query_emb": q,
            "doc_emb": d,
            "cosine": cosine,
            "logits": logits,
            "scale": scale,
        }


# =========================================================
# 4. Loss functions
# =========================================================
def move_to_device(batch_inputs: Dict[str, torch.Tensor], device: torch.device):
    return {k: v.to(device) for k, v in batch_inputs.items()}


def pointwise_loss_fn(logits: torch.Tensor, labels: torch.Tensor):
    return F.binary_cross_entropy_with_logits(logits, labels)


def listwise_loss_fn(flat_logits: torch.Tensor, group_sizes: List[int], group_labels: List[torch.Tensor]):
    losses = []
    offset = 0

    for size, labels in zip(group_sizes, group_labels):
        cur_logits = flat_logits[offset: offset + size]
        offset += size

        labels = labels.to(cur_logits.device)
        pos_count = int(labels.sum().item())

        if pos_count <= 0:
            continue

        target = labels / labels.sum()
        log_probs = F.log_softmax(cur_logits, dim=0)
        loss = -(target * log_probs).sum()
        losses.append(loss)

    if not losses:
        return flat_logits.new_tensor(0.0)
    return torch.stack(losses).mean()


# =========================================================
# 5. Metrics
# =========================================================
def compute_pointwise_metrics(logits: torch.Tensor, labels: torch.Tensor):
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).long()
    labels_int = labels.long()

    acc = (preds == labels_int).float().mean().item()

    tp = ((preds == 1) & (labels_int == 1)).sum().item()
    fp = ((preds == 1) & (labels_int == 0)).sum().item()
    fn = ((preds == 0) & (labels_int == 1)).sum().item()

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compute_ranking_metrics_for_group(scores: List[float], labels: List[int]):
    items = list(zip(scores, labels))
    items.sort(key=lambda x: x[0], reverse=True)

    hit1 = 1.0 if items and items[0][1] == 1 else 0.0

    mrr = 0.0
    for rank, (_, lab) in enumerate(items, start=1):
        if lab == 1:
            mrr = 1.0 / rank
            break

    num_pos = sum(labels)
    if num_pos == 0:
        ap = 0.0
    else:
        hit_count = 0
        precisions = []
        for rank, (_, lab) in enumerate(items, start=1):
            if lab == 1:
                hit_count += 1
                precisions.append(hit_count / rank)
        ap = sum(precisions) / num_pos if precisions else 0.0

    def dcg(rels):
        val = 0.0
        for i, rel in enumerate(rels, start=1):
            val += (2 ** rel - 1) / math.log2(i + 1)
        return val

    topk = 10
    rels = [lab for _, lab in items[:topk]]
    dcg_val = dcg(rels)

    ideal = sorted(labels, reverse=True)[:topk]
    idcg_val = dcg(ideal)
    ndcg10 = dcg_val / idcg_val if idcg_val > 0 else 0.0

    return {
        "hit1": hit1,
        "mrr": mrr,
        "map": ap,
        "ndcg10": ndcg10,
    }


# =========================================================
# 6. Training and evaluation
# =========================================================
def train_one_epoch_pointwise(model, loader, optimizer, scheduler, device, epoch, cfg):
    model.train()
    use_amp = cfg["bf16"] and device.type == "cuda"
    grad_accum_steps = cfg["gradient_accumulation_steps"]

    running_loss = 0.0
    running_count = 0

    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"Train Pointwise Epoch {epoch}")

    for step, batch in enumerate(pbar, start=1):
        query_input = move_to_device(batch.query_input, device)
        doc_input = move_to_device(batch.doc_input, device)
        labels = batch.labels.to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(query_input, doc_input)
            loss = pointwise_loss_fn(out["logits"], labels)
            loss = loss / grad_accum_steps

        loss.backward()

        if step % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        running_loss += loss.item() * grad_accum_steps
        running_count += 1

        if step % cfg["log_steps"] == 0:
            metrics = compute_pointwise_metrics(out["logits"].detach(), labels.detach())
            pbar.set_postfix({
                "loss": f"{running_loss / running_count:.4f}",
                "f1": f"{metrics['f1']:.4f}",
                "scale": f"{out['scale'].item():.2f}",
            })

    return {
        "train_loss": running_loss / max(running_count, 1),
    }


def train_one_epoch_listwise(model, loader, optimizer, scheduler, device, epoch, cfg):
    model.train()
    use_amp = cfg["bf16"] and device.type == "cuda"
    grad_accum_steps = cfg["gradient_accumulation_steps"]

    running_loss = 0.0
    running_count = 0

    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"Train Listwise Epoch {epoch}")

    for step, batch in enumerate(pbar, start=1):
        query_input = move_to_device(batch.query_input, device)
        doc_input = move_to_device(batch.doc_input, device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(query_input, doc_input)
            loss = listwise_loss_fn(out["logits"], batch.group_sizes, batch.labels)
            loss = loss / grad_accum_steps

        loss.backward()

        if step % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        running_loss += loss.item() * grad_accum_steps
        running_count += 1

        if step % cfg["log_steps"] == 0:
            pbar.set_postfix({
                "loss": f"{running_loss / running_count:.4f}",
                "scale": f"{out['scale'].item():.2f}",
            })

    return {
        "train_loss": running_loss / max(running_count, 1),
    }


@torch.no_grad()
def evaluate_pointwise(model, loader, device, bf16: bool):
    model.eval()
    use_amp = bf16 and device.type == "cuda"

    all_logits = []
    all_labels = []
    losses = []

    for batch in tqdm(loader, desc="Eval Pointwise", leave=False):
        query_input = move_to_device(batch.query_input, device)
        doc_input = move_to_device(batch.doc_input, device)
        labels = batch.labels.to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(query_input, doc_input)
            loss = pointwise_loss_fn(out["logits"], labels)

        losses.append(loss.item())
        all_logits.append(out["logits"].cpu())
        all_labels.append(labels.cpu())

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    metrics = compute_pointwise_metrics(logits, labels)
    metrics["loss"] = safe_mean(losses)
    return metrics


@torch.no_grad()
def evaluate_listwise(model, loader, device, bf16: bool):
    model.eval()
    use_amp = bf16 and device.type == "cuda"

    losses = []
    hit1_list = []
    mrr_list = []
    map_list = []
    ndcg_list = []

    for batch in tqdm(loader, desc="Eval Listwise", leave=False):
        query_input = move_to_device(batch.query_input, device)
        doc_input = move_to_device(batch.doc_input, device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(query_input, doc_input)
            loss = listwise_loss_fn(out["logits"], batch.group_sizes, batch.labels)

        losses.append(loss.item())

        offset = 0
        logits = out["logits"].detach().cpu()

        for size, labels in zip(batch.group_sizes, batch.labels):
            cur_scores = logits[offset: offset + size].tolist()
            cur_labels = labels.tolist()
            offset += size

            m = compute_ranking_metrics_for_group(cur_scores, cur_labels)
            hit1_list.append(m["hit1"])
            mrr_list.append(m["mrr"])
            map_list.append(m["map"])
            ndcg_list.append(m["ndcg10"])

    return {
        "loss": safe_mean(losses),
        "hit1": safe_mean(hit1_list),
        "mrr": safe_mean(mrr_list),
        "map": safe_mean(map_list),
        "ndcg10": safe_mean(ndcg_list),
    }


# =========================================================
# 7. Main
# =========================================================
def main():
    cfg = CONFIG.copy()

    if cfg["model_type"] == "matscibert":
        model_name = cfg["matscibert_model_name"]
    elif cfg["model_type"] == "specter2":
        model_name = cfg["specter2_model_name"]
    else:
        raise ValueError("model_type must be 'matscibert' or 'specter2'")

    if cfg["train_mode"] not in ["pointwise", "listwise"]:
        raise ValueError("train_mode must be 'pointwise' or 'listwise'")

    output_dir = os.path.join(cfg["output_root"], f"{cfg['model_type']}_{cfg['train_mode']}")
    ensure_dir(output_dir)
    save_json(os.path.join(output_dir, "config.json"), cfg)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print(f"Train mode   : {cfg['train_mode']}")
    print(f"Model type   : {cfg['model_type']}")
    print(f"Model path   : {model_name}")
    print(f"Device       : {device}")
    print(f"Output dir   : {output_dir}")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if cfg["train_mode"] == "pointwise":
        rows = load_jsonl(cfg["pointwise_path"])
        train_rows, dev_rows = split_train_dev(rows, cfg["dev_ratio"], cfg["split_seed"])

        print(f"[Pointwise] total={len(rows)} train={len(train_rows)} dev={len(dev_rows)}")

        train_dataset = PointwiseDataset(train_rows)
        dev_dataset = PointwiseDataset(dev_rows)

        collator = PointwiseCollator(
            tokenizer=tokenizer,
            query_max_length=cfg["query_max_length"],
            doc_max_length=cfg["doc_max_length"],
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg["train_batch_size"],
            shuffle=True,
            num_workers=cfg["num_workers"],
            pin_memory=True,
            collate_fn=collator,
        )
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=cfg["eval_batch_size"],
            shuffle=False,
            num_workers=cfg["num_workers"],
            pin_memory=True,
            collate_fn=collator,
        )

    else:
        rows = load_jsonl(cfg["listwise_path"])
        train_rows, dev_rows = split_train_dev(rows, cfg["dev_ratio"], cfg["split_seed"])

        print(f"[Listwise] total={len(rows)} train={len(train_rows)} dev={len(dev_rows)}")

        train_dataset = ListwiseDataset(train_rows)
        dev_dataset = ListwiseDataset(dev_rows)

        collator = ListwiseCollator(
            tokenizer=tokenizer,
            query_max_length=cfg["query_max_length"],
            doc_max_length=cfg["doc_max_length"],
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg["listwise_train_batch_size"],
            shuffle=True,
            num_workers=cfg["num_workers"],
            pin_memory=True,
            collate_fn=collator,
        )
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=cfg["listwise_eval_batch_size"],
            shuffle=False,
            num_workers=cfg["num_workers"],
            pin_memory=True,
            collate_fn=collator,
        )

    model = BiEncoderModel(
        model_name=model_name,
        pooling=cfg["pooling"],
        normalize=cfg["normalize"],
        init_scale=cfg["init_scale"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    total_train_steps = math.ceil(len(train_loader) / cfg["gradient_accumulation_steps"]) * cfg["num_epochs"]
    warmup_steps = int(total_train_steps * cfg["warmup_ratio"])

    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )

    best_score = -1.0
    history = []

    for epoch in range(1, cfg["num_epochs"] + 1):
        if cfg["train_mode"] == "pointwise":
            train_metrics = train_one_epoch_pointwise(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                epoch=epoch,
                cfg=cfg,
            )
            dev_metrics = evaluate_pointwise(
                model=model,
                loader=dev_loader,
                device=device,
                bf16=cfg["bf16"],
            )
            selection_score = dev_metrics["f1"]

            epoch_result = {
                "epoch": epoch,
                **train_metrics,
                "dev_loss": dev_metrics["loss"],
                "dev_acc": dev_metrics["acc"],
                "dev_precision": dev_metrics["precision"],
                "dev_recall": dev_metrics["recall"],
                "dev_f1": dev_metrics["f1"],
                "selection_score": selection_score,
            }

        else:
            train_metrics = train_one_epoch_listwise(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                epoch=epoch,
                cfg=cfg,
            )
            dev_metrics = evaluate_listwise(
                model=model,
                loader=dev_loader,
                device=device,
                bf16=cfg["bf16"],
            )
            selection_score = dev_metrics["ndcg10"]

            epoch_result = {
                "epoch": epoch,
                **train_metrics,
                "dev_loss": dev_metrics["loss"],
                "dev_hit1": dev_metrics["hit1"],
                "dev_mrr": dev_metrics["mrr"],
                "dev_map": dev_metrics["map"],
                "dev_ndcg10": dev_metrics["ndcg10"],
                "selection_score": selection_score,
            }

        history.append(epoch_result)
        save_json(os.path.join(output_dir, "history.json"), {"history": history})

        print(json.dumps(epoch_result, ensure_ascii=False, indent=2))

        if selection_score > best_score:
            best_score = selection_score
            ckpt_path = os.path.join(output_dir, "best.pt")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "best_score": best_score,
                    "model_name": model_name,
                },
                ckpt_path,
            )
            tokenizer.save_pretrained(os.path.join(output_dir, "tokenizer"))
            print(f"[Saved] New best checkpoint -> {ckpt_path}")

    print("=" * 80)
    print(f"Training done. Best selection_score = {best_score:.6f}")
    print(f"Output dir: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()