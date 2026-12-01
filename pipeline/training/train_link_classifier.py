import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

import json
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score, classification_report
from collections import Counter
from utils.build_prompt import build_query_cls_prompt


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


class QueryLinkClsDataset(Dataset):
    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        x = self.data[idx]

        text = str(x.get("text", "")).strip()
        if not text:
            cause_aspect = str(x.get("cause_aspect", "")).strip()
            effect_aspect = str(x.get("effect_aspect", "")).strip()
            parts = []
            if cause_aspect:
                parts.append(f"[CAUSE] {cause_aspect}")
            if effect_aspect:
                parts.append(f"[EFFECT] {effect_aspect}")
            text = " ".join(parts).strip()

        return {
            "text": build_query_cls_prompt(text),
            "label_id": int(x["label_id"]),
            "meta": {
                "pair_id": x.get("pair_id", ""),
                "label_text": x.get("label_text", ""),
            },
        }


@dataclass
class DataCollatorForQueryLinkCls:
    tokenizer: AutoTokenizer
    max_length: int = 512

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [f["text"] for f in features]
        labels = torch.tensor([f["label_id"] for f in features], dtype=torch.long)

        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc


class QwenWithQueryLinkHead(nn.Module):
    def __init__(
        self,
        base_model_name_or_path: str,
        adapter_path: str,
        num_labels: int,
        dropout: float = 0.2,
        layer_type: str = "one",
        torch_dtype: torch.dtype = torch.bfloat16,
        class_weights=None,
    ):
        super().__init__()

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name_or_path,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )

        self.backbone = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            is_trainable=False,
        )

        hidden_size = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.layer_type = layer_type
        self.num_labels = num_labels

        if layer_type == "one":
            self.classifier = nn.Linear(hidden_size, num_labels)

        elif layer_type == "two":
            mid_size = hidden_size // 2
            self.classifier = nn.Sequential(
                nn.Linear(hidden_size, mid_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mid_size, num_labels),
            )

        elif layer_type == "gate":
            mid_size = hidden_size // 2
            self.norm = nn.LayerNorm(hidden_size)

            self.classifier = nn.Sequential(
                nn.Linear(hidden_size, mid_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mid_size, hidden_size),
            )

            self.gate = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.Sigmoid()
            )

            self.out_proj = nn.Linear(hidden_size, num_labels)

        else:
            raise ValueError(f"Unsupported layer_type: {layer_type}")

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        last_hidden = outputs.hidden_states[-1]  # [B, L, H]

        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

        if self.layer_type in ["one", "two"]:
            logits = self.classifier(self.dropout(pooled))
        elif self.layer_type == "gate":
            x = self.norm(pooled)
            h = self.classifier(x)
            g = self.gate(x)
            x = x + g * h
            x = self.dropout(x)
            logits = self.out_proj(x)
        else:
            raise ValueError(f"Unsupported layer_type: {self.layer_type}")

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
            loss = loss_fct(logits, labels)

        return {"loss": loss, "logits": logits}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    micro_f1 = f1_score(labels, preds, average="micro")
    weighted_f1 = f1_score(labels, preds, average="weighted")

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "weighted_f1": weighted_f1,
    }


class QueryLinkClsTrainer(Trainer):
    def save_model(self, output_dir=None, _internal_call=False):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        if self.model.layer_type in ["one", "two"]:
            torch.save(
                self.model.classifier.state_dict(),
                os.path.join(output_dir, "classifier.pt")
            )
        elif self.model.layer_type == "gate":
            torch.save(
                {
                    "norm": self.model.norm.state_dict(),
                    "classifier": self.model.classifier.state_dict(),
                    "gate": self.model.gate.state_dict(),
                    "out_proj": self.model.out_proj.state_dict(),
                },
                os.path.join(output_dir, "classifier.pt")
            )
        else:
            raise ValueError(f"Unsupported layer_type: {self.model.layer_type}")

        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)


def print_label_distribution(name: str, data: List[Dict[str, Any]], id2label: Dict[int, str]):
    counter = Counter()
    for x in data:
        counter[int(x["label_id"])] += 1

    print(f"\n{name} label distribution:")
    for i in sorted(id2label.keys()):
        print(f"  {i} ({id2label[i]}): {counter[i]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="model/Qwen3-Reranker-4B")
    parser.add_argument("--adapter_path", type=str, default="pipeline/training/Qwen3-Reranker-4B_listwise_lora/v1-20260327-202051/checkpoint-729")
    parser.add_argument("--train_jsonl", type=str, default="data/pipeline_output/training/query_link_classification/train.jsonl")
    parser.add_argument("--val_jsonl", type=str, default="data/pipeline_output/training/query_link_classification/val.jsonl")
    parser.add_argument("--label_map", type=str, default="data/pipeline_output/training/query_link_classification/label_map.json")
    parser.add_argument("--output_dir", type=str, default="pipeline/training/Qwen3-Reranker-4B_query_link_classifier")
    parser.add_argument("--layer_type", type=str, default="two", choices=["one", "two", "gate"])

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_train_epochs", type=int, default=15)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--bf16", action="store_true", help="Use bfloat16")
    parser.add_argument("--fp16", action="store_true", help="Use float16 if bf16 is not enabled")

    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=100)

    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.label_map, "r", encoding="utf-8") as f:
        label_info = json.load(f)

    label2id = label_info["label2id"]
    raw_id2label = label_info["id2label"]
    if isinstance(next(iter(raw_id2label.keys())), str):
        id2label = {int(k): v for k, v in raw_id2label.items()}
    else:
        id2label = raw_id2label
    num_labels = len(label2id)

    train_data = load_jsonl(args.train_jsonl)
    val_data = load_jsonl(args.val_jsonl)

    print("=" * 80)
    print(f"Train samples: {len(train_data)}")
    print(f"Val samples:   {len(val_data)}")
    print(f"Num labels:    {num_labels}")
    print(f"Model path:    {args.model_path}")
    print(f"Adapter path:  {args.adapter_path}")
    print(f"Layer type:    {args.layer_type}")
    print("=" * 80)

    print_label_distribution("Train", train_data, id2label)
    print_label_distribution("Val", val_data, id2label)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.bf16:
        torch_dtype = torch.bfloat16
    elif args.fp16:
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    label_counter = Counter(int(x["label_id"]) for x in train_data)
    class_weights = []
    for i in range(num_labels):
        class_weights.append(len(train_data) / (num_labels * label_counter[i]))
    class_weights = torch.tensor(class_weights, dtype=torch.float)

    model = QwenWithQueryLinkHead(
        base_model_name_or_path=args.model_path,
        adapter_path=args.adapter_path,
        num_labels=num_labels,
        dropout=args.dropout,
        layer_type=args.layer_type,
        torch_dtype=torch_dtype,
        class_weights=class_weights,
    )

    train_dataset = QueryLinkClsDataset(train_data)
    val_dataset = QueryLinkClsDataset(val_data)
    data_collator = DataCollatorForQueryLinkCls(
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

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
        save_total_limit=5,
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
    )

    trainer = QueryLinkClsTrainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.output_dir)

    with open(os.path.join(args.output_dir, "link_cls_meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_labels": num_labels,
                "label2id": label2id,
                "id2label": id2label,
                "base_model_path": args.model_path,
                "adapter_path": args.adapter_path,
                "task_type": "query_link_classification",
                "max_length": args.max_length,
                "layer_type": args.layer_type,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    pred_output = trainer.predict(val_dataset)
    preds = pred_output.predictions.argmax(axis=-1)
    golds = pred_output.label_ids

    report = classification_report(
        golds,
        preds,
        target_names=[id2label[i] for i in range(num_labels)],
        digits=4,
        zero_division=0,
    )
    print("\nValidation classification report:\n")
    print(report)

    with open(os.path.join(args.output_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()