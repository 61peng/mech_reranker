#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import math
import time
import random
import argparse
from typing import Dict, List, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)

# optional adapters support
try:
    from adapters import AutoAdapterModel
    HAS_ADAPTERS = True
except Exception:
    HAS_ADAPTERS = False


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def train_val_split(rows: List[Dict[str, Any]], val_ratio: float, seed: int):
    rng = random.Random(seed)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    val_size = int(len(rows) * val_ratio)
    val_idxs = set(idxs[:val_size])
    train_rows = [rows[i] for i in range(len(rows)) if i not in val_idxs]
    val_rows = [rows[i] for i in range(len(rows)) if i in val_idxs]
    return train_rows, val_rows


class TripletDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], task_name: str):
        self.rows = rows
        self.task_name = task_name

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        return {
            "anchor": row["anchor"],
            "positive": row["positive"],
            "negative": row["negative"],
            "task_name": self.task_name,
            "pair_id": row.get("pair_id", ""),
        }


class MixedTripletDataset(Dataset):
    def __init__(
        self,
        qd_rows: List[Dict[str, Any]],
        ee_rows: List[Dict[str, Any]],
        qd_repeat: int = 1,
        ee_repeat: int = 1,
    ):
        self.samples = []
        for _ in range(max(1, qd_repeat)):
            self.samples.extend(
                [{"task_name": "query_doc", **r} for r in qd_rows]
            )
        for _ in range(max(1, ee_repeat)):
            self.samples.extend(
                [{"task_name": "evidence_evidence", **r} for r in ee_rows]
            )
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        row = self.samples[idx]
        return {
            "anchor": row["anchor"],
            "positive": row["positive"],
            "negative": row["negative"],
            "task_name": row["task_name"],
            "pair_id": row.get("pair_id", ""),
        }


class TripletCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def tokenize_texts(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        anchors = [x["anchor"] for x in batch]
        positives = [x["positive"] for x in batch]
        negatives = [x["negative"] for x in batch]
        task_names = [x["task_name"] for x in batch]
        pair_ids = [x["pair_id"] for x in batch]

        anchor_inputs = self.tokenize_texts(anchors)
        positive_inputs = self.tokenize_texts(positives)
        negative_inputs = self.tokenize_texts(negatives)

        return {
            "anchor_inputs": anchor_inputs,
            "positive_inputs": positive_inputs,
            "negative_inputs": negative_inputs,
            "task_names": task_names,
            "pair_ids": pair_ids,
        }


class SpecterContrastiveModel(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        proj_dim: int = 256,
        dropout: float = 0.1,
        use_adapters: str = "auto",
    ):
        super().__init__()

        self.model_name_or_path = model_name_or_path
        self.use_adapters = use_adapters

        self.encoder = self._load_encoder(model_name_or_path, use_adapters)
        hidden_size = self.encoder.config.hidden_size

        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, proj_dim),
        )

    def _load_encoder(self, model_name_or_path: str, use_adapters: str):
        if use_adapters == "true" or (use_adapters == "auto" and HAS_ADAPTERS):
            if HAS_ADAPTERS:
                try:
                    print(f"[Info] Trying AutoAdapterModel from: {model_name_or_path}")
                    return AutoAdapterModel.from_pretrained(model_name_or_path)
                except Exception as e:
                    print(f"[Warn] AutoAdapterModel load failed: {e}")
                    print("[Info] Falling back to AutoModel...")
        print(f"[Info] Loading AutoModel from: {model_name_or_path}")
        return AutoModel.from_pretrained(model_name_or_path)

    @staticmethod
    def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    def encode(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = self.encoder(**inputs)
        pooled = self.mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
        z = self.proj(pooled)
        z = F.normalize(z, p=2, dim=-1)
        return z

    def forward(self, anchor_inputs, positive_inputs, negative_inputs):
        z_anchor = self.encode(anchor_inputs)
        z_pos = self.encode(positive_inputs)
        z_neg = self.encode(negative_inputs)
        return z_anchor, z_pos, z_neg


def move_to_device(batch_inputs: Dict[str, torch.Tensor], device: torch.device):
    return {k: v.to(device) for k, v in batch_inputs.items()}


def bidirectional_inbatch_contrastive_loss(
    z_anchor: torch.Tensor,
    z_pos: torch.Tensor,
    temperature: float = 0.05,
) -> torch.Tensor:
    """
    anchor-pos 对角为正样本，batch 内其他为负样本
    """
    logits = torch.matmul(z_anchor, z_pos.transpose(0, 1)) / temperature
    labels = torch.arange(z_anchor.size(0), device=z_anchor.device)
    loss_a2p = F.cross_entropy(logits, labels)
    loss_p2a = F.cross_entropy(logits.transpose(0, 1), labels)
    return 0.5 * (loss_a2p + loss_p2a)


def cosine_triplet_loss(
    z_anchor: torch.Tensor,
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    sim_pos = F.cosine_similarity(z_anchor, z_pos, dim=-1)
    sim_neg = F.cosine_similarity(z_anchor, z_neg, dim=-1)
    loss = F.relu(margin - sim_pos + sim_neg)
    return loss.mean()


@torch.no_grad()
def evaluate(model, dataloader, device, temperature, margin):
    model.eval()

    total_loss = 0.0
    total_examples = 0
    total_correct = 0
    total_pos_sim = 0.0
    total_neg_sim = 0.0

    for batch in dataloader:
        anchor_inputs = move_to_device(batch["anchor_inputs"], device)
        positive_inputs = move_to_device(batch["positive_inputs"], device)
        negative_inputs = move_to_device(batch["negative_inputs"], device)

        z_anchor, z_pos, z_neg = model(anchor_inputs, positive_inputs, negative_inputs)

        loss_contrastive = bidirectional_inbatch_contrastive_loss(
            z_anchor, z_pos, temperature=temperature
        )
        loss_triplet = cosine_triplet_loss(
            z_anchor, z_pos, z_neg, margin=margin
        )
        loss = loss_contrastive + loss_triplet

        sim_pos = F.cosine_similarity(z_anchor, z_pos, dim=-1)
        sim_neg = F.cosine_similarity(z_anchor, z_neg, dim=-1)

        correct = (sim_pos > sim_neg).sum().item()
        bs = z_anchor.size(0)

        total_loss += loss.item() * bs
        total_examples += bs
        total_correct += correct
        total_pos_sim += sim_pos.sum().item()
        total_neg_sim += sim_neg.sum().item()

    return {
        "val_loss": total_loss / max(total_examples, 1),
        "pair_acc": total_correct / max(total_examples, 1),
        "avg_pos_sim": total_pos_sim / max(total_examples, 1),
        "avg_neg_sim": total_neg_sim / max(total_examples, 1),
    }


def save_checkpoint(model, tokenizer, output_dir, name, args, step, metrics=None):
    ckpt_dir = os.path.join(output_dir, name)
    os.makedirs(ckpt_dir, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "step": step,
            "args": vars(args),
            "metrics": metrics or {},
        },
        os.path.join(ckpt_dir, "model.pt"),
    )

    tokenizer.save_pretrained(ckpt_dir)

    with open(os.path.join(ckpt_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    if metrics is not None:
        with open(os.path.join(ckpt_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()

    # paths
    parser.add_argument("--model_name_or_path", type=str, default="model/specter2_base")
    parser.add_argument("--data_dir", type=str, default="dataset/processed_specter2")
    parser.add_argument("--output_dir", type=str, default="training/specter2_contrastive")

    # data files
    parser.add_argument("--query_triplets_file", type=str, default="query_doc_triplets.jsonl")
    parser.add_argument("--evidence_triplets_file", type=str, default="evidence_triplets.jsonl")

    # optional caps
    parser.add_argument("--max_query_triplets", type=int, default=None)
    parser.add_argument("--max_evidence_triplets", type=int, default=None)

    # repeat ratio for two tasks
    parser.add_argument("--qd_repeat", type=int, default=1)
    parser.add_argument("--ee_repeat", type=int, default=1)

    # train
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--log_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=1000)

    # losses
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.2)

    # model
    parser.add_argument("--proj_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use_adapters", type=str, default="auto", choices=["auto", "true", "false"])
    parser.add_argument("--gradient_checkpointing", action="store_true")

    # precision
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device = {device}")

    query_triplets_path = os.path.join(args.data_dir, args.query_triplets_file)
    evidence_triplets_path = os.path.join(args.data_dir, args.evidence_triplets_file)

    print(f"[Info] Loading query triplets from: {query_triplets_path}")
    qd_rows = load_jsonl(query_triplets_path, max_samples=args.max_query_triplets)
    print(f"[Info] query triplets: {len(qd_rows)}")

    print(f"[Info] Loading evidence triplets from: {evidence_triplets_path}")
    ee_rows = load_jsonl(evidence_triplets_path, max_samples=args.max_evidence_triplets)
    print(f"[Info] evidence triplets: {len(ee_rows)}")

    qd_train, qd_val = train_val_split(qd_rows, args.val_ratio, args.seed)
    ee_train, ee_val = train_val_split(ee_rows, args.val_ratio, args.seed)

    print(f"[Info] qd_train={len(qd_train)}, qd_val={len(qd_val)}")
    print(f"[Info] ee_train={len(ee_train)}, ee_val={len(ee_val)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    model = SpecterContrastiveModel(
        model_name_or_path=args.model_name_or_path,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
        use_adapters=args.use_adapters,
    )

    if args.gradient_checkpointing and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable()
        print("[Info] Gradient checkpointing enabled.")

    model.to(device)

    train_dataset = MixedTripletDataset(
        qd_rows=qd_train,
        ee_rows=ee_train,
        qd_repeat=args.qd_repeat,
        ee_repeat=args.ee_repeat,
    )

    val_qd_dataset = TripletDataset(qd_val, task_name="query_doc")
    val_ee_dataset = TripletDataset(ee_val, task_name="evidence_evidence")

    collator = TripletCollator(tokenizer, max_length=args.max_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    val_qd_loader = DataLoader(
        val_qd_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    val_ee_loader = DataLoader(
        val_ee_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_train_steps = math.ceil(len(train_loader) / args.grad_accum_steps) * args.epochs
    warmup_steps = int(total_train_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )

    if args.bf16:
        autocast_dtype = torch.bfloat16
        use_amp = True
    elif args.fp16:
        autocast_dtype = torch.float16
        use_amp = True
    else:
        autocast_dtype = None
        use_amp = False

    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

    print("[Info] Start training...")
    print(json.dumps(vars(args), ensure_ascii=False, indent=2))

    global_step = 0
    best_score = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_examples = 0
        start_time = time.time()

        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            anchor_inputs = move_to_device(batch["anchor_inputs"], device)
            positive_inputs = move_to_device(batch["positive_inputs"], device)
            negative_inputs = move_to_device(batch["negative_inputs"], device)

            with torch.cuda.amp.autocast(enabled=use_amp, dtype=autocast_dtype):
                z_anchor, z_pos, z_neg = model(anchor_inputs, positive_inputs, negative_inputs)

                loss_contrastive = bidirectional_inbatch_contrastive_loss(
                    z_anchor, z_pos, temperature=args.temperature
                )
                loss_triplet = cosine_triplet_loss(
                    z_anchor, z_pos, z_neg, margin=args.margin
                )

                loss = loss_contrastive + loss_triplet
                loss = loss / args.grad_accum_steps

            if args.fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            bs = z_anchor.size(0)
            epoch_loss += loss.item() * args.grad_accum_steps * bs
            epoch_examples += bs

            if step % args.grad_accum_steps == 0:
                if args.fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % args.log_steps == 0:
                    sim_pos = F.cosine_similarity(z_anchor, z_pos, dim=-1).mean().item()
                    sim_neg = F.cosine_similarity(z_anchor, z_neg, dim=-1).mean().item()
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"[Train] epoch={epoch} step={global_step} "
                        f"loss={(loss.item() * args.grad_accum_steps):.4f} "
                        f"contrastive={loss_contrastive.item():.4f} "
                        f"triplet={loss_triplet.item():.4f} "
                        f"pos_sim={sim_pos:.4f} neg_sim={sim_neg:.4f} "
                        f"lr={lr_now:.8f}"
                    )

                if global_step % args.save_steps == 0:
                    save_checkpoint(
                        model=model,
                        tokenizer=tokenizer,
                        output_dir=args.output_dir,
                        name=f"checkpoint-step-{global_step}",
                        args=args,
                        step=global_step,
                    )

        train_loss = epoch_loss / max(epoch_examples, 1)

        qd_metrics = evaluate(
            model=model,
            dataloader=val_qd_loader,
            device=device,
            temperature=args.temperature,
            margin=args.margin,
        )
        ee_metrics = evaluate(
            model=model,
            dataloader=val_ee_loader,
            device=device,
            temperature=args.temperature,
            margin=args.margin,
        )

        # 综合指标：两个验证集 pair_acc 平均
        score = 0.5 * (qd_metrics["pair_acc"] + ee_metrics["pair_acc"])

        elapsed = time.time() - start_time
        print("=" * 100)
        print(
            f"[Epoch {epoch}] train_loss={train_loss:.4f} | "
            f"QD val_loss={qd_metrics['val_loss']:.4f}, pair_acc={qd_metrics['pair_acc']:.4f}, "
            f"pos_sim={qd_metrics['avg_pos_sim']:.4f}, neg_sim={qd_metrics['avg_neg_sim']:.4f} | "
            f"EE val_loss={ee_metrics['val_loss']:.4f}, pair_acc={ee_metrics['pair_acc']:.4f}, "
            f"pos_sim={ee_metrics['avg_pos_sim']:.4f}, neg_sim={ee_metrics['avg_neg_sim']:.4f} | "
            f"time={elapsed/60:.2f} min"
        )
        print("=" * 100)

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "qd_metrics": qd_metrics,
            "ee_metrics": ee_metrics,
            "score": score,
        }

        save_checkpoint(
            model=model,
            tokenizer=tokenizer,
            output_dir=args.output_dir,
            name="last",
            args=args,
            step=global_step,
            metrics=metrics,
        )

        if score > best_score:
            best_score = score
            save_checkpoint(
                model=model,
                tokenizer=tokenizer,
                output_dir=args.output_dir,
                name="best",
                args=args,
                step=global_step,
                metrics=metrics,
            )
            print(f"[Info] New best model saved. score={best_score:.4f}")

    print("[Info] Training finished.")


if __name__ == "__main__":
    main()