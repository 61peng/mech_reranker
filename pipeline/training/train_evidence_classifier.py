#!/usr/bin/env python3
"""Train the frozen-LoRA gate head as a binary evidence classifier.

Each row of ``train_evidence_link.jsonl`` is one candidate. The text is the
same instruction, target relation, and evidence document used for relation
BCE. The label is 1 when the row is in ``positive_messages``, otherwise 0.
Only the classification head is trained. After training, the validation file
is scored again and each row's positive-class probability is written out.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter

import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import Dataset
from transformers import TrainingArguments, set_seed

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.build_prompt import format_instruction  # noqa: E402


def load_link_classifier_module():
    path = os.path.join(PROJECT_ROOT, "pipeline", "training", "train_link_classifier.py")
    spec = importlib.util.spec_from_file_location("train_link_classifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def example_from_row(row):
    instruction = ""
    query = ""
    for message in row.get("messages") or []:
        role = message.get("role")
        if role == "system":
            instruction = message.get("content") or ""
        elif role == "user":
            query = message.get("content") or ""
    positive = row.get("positive_messages") or []
    negative = row.get("negative_messages") or []
    if positive:
        label = 1
        document = positive[0][0].get("content") or ""
    elif negative:
        label = 0
        document = negative[0][0].get("content") or ""
    else:
        return None
    query = " ".join(str(query).split())
    document = "\n".join(" ".join(line.split()) for line in str(document).splitlines() if line.strip())
    if not query or not document:
        return None
    return format_instruction(instruction, query, document), label


class EvidenceClsDataset(Dataset):
    """Random access by byte offset, so the 1.2GB jsonl stays on disk."""

    def __init__(self, path: str):
        self.path = path
        self.offsets = []
        self.labels = []
        self.line_numbers = []
        skipped = 0
        with open(path, "rb") as handle:
            line_number = 0
            while True:
                offset = handle.tell()
                raw = handle.readline()
                if not raw:
                    break
                line_number += 1
                if not raw.strip():
                    continue
                parsed = example_from_row(json.loads(raw))
                if parsed is None:
                    skipped += 1
                    continue
                self.offsets.append(offset)
                self.labels.append(parsed[1])
                self.line_numbers.append(line_number)
        self.skipped = skipped
        self._handle = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index: int):
        if self._handle is None:
            self._handle = open(self.path, "rb")
        self._handle.seek(self.offsets[index])
        text, label = example_from_row(json.loads(self._handle.readline()))
        return {"text": text, "label_id": label, "line_number": self.line_numbers[index]}


def build_model_class(base_cls):
    class EvidenceGateModel(base_cls):
        def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            return evidence_gate_forward(self, input_ids, attention_mask, labels)

    return EvidenceGateModel


def evidence_gate_forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
    with torch.no_grad():
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        last_hidden = outputs.hidden_states[-1]
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
    pooled = pooled.detach()

    if self.layer_type in ["one", "two"]:
        logits = self.classifier(self.dropout(pooled))
    elif self.layer_type == "gate":
        x = self.norm(pooled)
        hidden = self.classifier(x)
        gate = self.gate(x)
        x = x + gate * hidden
        x = self.dropout(x)
        logits = self.out_proj(x)
    else:
        raise ValueError(f"Unsupported layer_type: {self.layer_type}")

    loss = None
    if labels is not None:
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits.float(), labels)
    return {"loss": loss, "logits": logits}


def write_positive_scores(dataset: EvidenceClsDataset, predictions, output_path: str):
    logits = predictions.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    positive_logit = logits[:, 1]
    positive_score = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].tolist()
    labels = predictions.label_ids
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for index, score in enumerate(positive_score):
            row = {
                "line_number": dataset.line_numbers[index],
                "label": int(labels[index]),
                "pred": int(logits[index].argmax()),
                "positive_logit": float(positive_logit[index]),
                "positive_score": float(score),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Train a binary gate head on evidence-link rows.")
    parser.add_argument("--model_path", default="model/base_model/Qwen3-Reranker-0.6B")
    parser.add_argument(
        "--adapter_path",
        default="model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735",
    )
    parser.add_argument(
        "--train_jsonl",
        default="data/pipeline_output/training/revision/evidence_relation_cls/train_evidence_link.jsonl",
    )
    parser.add_argument(
        "--val_jsonl",
        default="data/pipeline_output/training/revision/evidence_relation_cls/val_evidence_link.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default="model/trained_model/revision/Qwen3-Reranker-0.6B_evidence_link_classifier_gate",
    )
    parser.add_argument("--layer_type", default="gate", choices=["one", "two", "gate"])
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--eval_steps", type=int, default=2000)
    parser.add_argument("--save_steps", type=int, default=2000)
    parser.add_argument(
        "--score_jsonl",
        default="",
        help="Validation positive scores. Defaults to <output_dir>/val_positive_scores.jsonl.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    link_cls = load_link_classifier_module()
    model_cls = build_model_class(link_cls.QwenWithQueryLinkHead)
    id2label = {0: "negative", 1: "positive"}
    label2id = {"negative": 0, "positive": 1}

    print("Indexing train jsonl...")
    train_dataset = EvidenceClsDataset(args.train_jsonl)
    print("Indexing val jsonl...")
    val_dataset = EvidenceClsDataset(args.val_jsonl)
    label_counter = Counter(train_dataset.labels)
    class_weights = torch.tensor(
        [
            len(train_dataset) / (2 * label_counter[0]),
            len(train_dataset) / (2 * label_counter[1]),
        ],
        dtype=torch.float,
    )

    print("=" * 80)
    print(f"Train samples: {len(train_dataset)}  skipped: {train_dataset.skipped}")
    print(f"Val samples:   {len(val_dataset)}  skipped: {val_dataset.skipped}")
    print(f"Train negative: {label_counter[0]}  positive: {label_counter[1]}")
    print(f"Class weights: negative={class_weights[0]:.4f}  positive={class_weights[1]:.4f}")
    print(f"Layer type:    {args.layer_type}")
    print(f"Adapter:       {args.adapter_path}")
    print("=" * 80)

    tokenizer = link_cls.AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.bf16:
        torch_dtype = torch.bfloat16
    elif args.fp16:
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    model = model_cls(
        base_model_name_or_path=args.model_path,
        adapter_path=args.adapter_path,
        num_labels=2,
        dropout=args.dropout,
        layer_type=args.layer_type,
        torch_dtype=torch_dtype,
        class_weights=class_weights,
    )
    collator = link_cls.DataCollatorForQueryLinkCls(tokenizer=tokenizer, max_length=args.max_length)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        bf16=args.bf16,
        fp16=(args.fp16 and not args.bf16),
        report_to="none",
        remove_unused_columns=False,
        save_safetensors=False,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_grad_norm=1.0,
        dataloader_num_workers=0,
    )
    trainer = link_cls.QueryLinkClsTrainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        compute_metrics=link_cls.compute_metrics,
    )
    trainer.train()
    trainer.save_model(args.output_dir)

    meta = {
        "num_labels": 2,
        "label2id": label2id,
        "id2label": {str(key): value for key, value in id2label.items()},
        "base_model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "task_type": "evidence_binary_classification",
        "positive_score": "softmax probability of the positive class",
        "max_length": args.max_length,
        "layer_type": args.layer_type,
        "train_jsonl": args.train_jsonl,
        "val_jsonl": args.val_jsonl,
        "class_weights": {"negative": float(class_weights[0]), "positive": float(class_weights[1])},
    }
    with open(os.path.join(args.output_dir, "label_map.json"), "w", encoding="utf-8") as handle:
        json.dump({"label2id": label2id, "id2label": meta["id2label"]}, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "link_cls_meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)

    prediction = trainer.predict(val_dataset)
    score_path = args.score_jsonl or os.path.join(args.output_dir, "val_positive_scores.jsonl")
    write_positive_scores(val_dataset, prediction, score_path)
    report = classification_report(
        prediction.label_ids,
        prediction.predictions.argmax(axis=-1),
        target_names=["negative", "positive"],
        digits=4,
        zero_division=0,
    )
    print("\nValidation classification report:\n")
    print(report)
    print(f"Positive scores: {score_path}")
    with open(os.path.join(args.output_dir, "classification_report.txt"), "w", encoding="utf-8") as handle:
        handle.write(report)


if __name__ == "__main__":
    main()
