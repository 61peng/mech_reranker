#!/usr/bin/env python3
"""Score test candidates with the binary evidence gate head.

The prompt matches ``train_evidence_classifier.py``. The query is the target
relation. ``--fields text_link`` puts ``[LINK] <retrieved_link>`` before the
evidence text. The backbone LoRA stays frozen. ``--classifier_path`` is the
gate checkpoint, either a ``checkpoint-*`` directory or a ``classifier.pt``.

``score`` is the positive-class logit minus the negative-class logit, which
``eval_rerank.py`` sorts on. Both class logits and softmax probabilities are
stored on each candidate.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.fusion.run_relation_bce import (  # noqa: E402
    batched,
    iter_jsonl,
    load_done_pair_ids,
    target_relation,
)
from pipeline.training.revision.generate_evidence_relation_cls import (  # noqa: E402
    normalize_link,
)
from utils.build_prompt import (  # noqa: E402
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_TEST_PATH,
    build_doc_text,
    format_instruction,
)
from utils.relation_bce import INSTRUCTIONS, evidence_document  # noqa: E402


class GateHead(nn.Module):
    def __init__(self, hidden_size: int, num_labels: int = 2, dropout: float = 0.2):
        super().__init__()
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
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size, num_labels)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        x = self.norm(pooled)
        hidden = self.classifier(x)
        gate = self.gate(x)
        x = x + gate * hidden
        x = self.dropout(x)
        return self.out_proj(x)


def resolve_classifier_path(path: str) -> str:
    path = path.rstrip("/")
    if os.path.isdir(path):
        path = os.path.join(path, "classifier.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"classifier not found: {path}")
    return path


def output_path_for(classifier_path: str, input_path: str, output_dir: str) -> str:
    path = classifier_path.rstrip("/")
    if os.path.basename(path) == "classifier.pt":
        path = os.path.dirname(path)
    name = os.path.basename(path)
    if name.startswith("checkpoint-"):
        step = name.split("-", 1)[1]
        run = os.path.basename(os.path.dirname(path))
        tag = f"{run}_{step}"
    else:
        tag = name
    stem = os.path.basename(input_path).split(".")[0]
    return os.path.join(output_dir, f"{stem}_{tag}.jsonl")


class GatedEvidenceClassifier:
    def __init__(self, model_name: str, adapter_path: str, classifier_path: str, max_length: int, dtype: str, device_map: str):
        torch_dtype = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16}.get(dtype, torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False).eval()
        self.max_length = max_length
        hidden = self.model.config.hidden_size
        self.head = GateHead(hidden)
        state = torch.load(classifier_path, map_location="cpu")
        self.head.norm.load_state_dict(state["norm"])
        self.head.classifier.load_state_dict(state["classifier"])
        self.head.gate.load_state_dict(state["gate"])
        self.head.out_proj.load_state_dict(state["out_proj"])
        device = next(self.model.parameters()).device
        self.head.to(device=device, dtype=torch.float32).eval()

    @torch.no_grad()
    def compute_class_scores(self, prompts: List[str]) -> Tuple[List[float], List[float], List[float], List[float]]:
        inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
        last_hidden = outputs.hidden_states[-1]
        mask = inputs["attention_mask"].unsqueeze(-1).to(last_hidden.dtype)
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        logits = self.head(pooled.float())
        probabilities = torch.softmax(logits, dim=-1)
        negative_logit = logits[:, 0].tolist()
        positive_logit = logits[:, 1].tolist()
        negative_score = probabilities[:, 0].tolist()
        positive_score = probabilities[:, 1].tolist()
        return negative_logit, positive_logit, negative_score, positive_score


def score_query(sample, classifier: GatedEvidenceClassifier, batch_size: int, fields: str):
    target = target_relation(sample, {})
    instruction = INSTRUCTIONS[fields]
    pending = []
    results = []
    missing = 0
    for evidence in sample.get("evidences") or []:
        if not isinstance(evidence, dict):
            continue
        text = " ".join(build_doc_text(evidence).split())
        if not text:
            continue
        link = normalize_link(evidence.get("retrieved_link"))
        if not target or (fields == "text_link" and not link):
            missing += 1
            results.append({
                "evidence_id": evidence.get("evidence_id"),
                "score": 0.0,
                "negative_logit": None,
                "positive_logit": None,
                "negative_score": None,
                "positive_score": None,
                "label": bool(evidence.get("label", False)),
                "missing_relation": True,
            })
            continue
        document = evidence_document("", text, fields, link)
        pending.append((evidence, format_instruction(instruction, target, document)))

    for chunk in batched(pending, batch_size):
        negative_logit, positive_logit, negative_score, positive_score = classifier.compute_class_scores(
            [prompt for _, prompt in chunk]
        )
        for (evidence, _), neg_logit, pos_logit, neg_score, pos_score in zip(
            chunk, negative_logit, positive_logit, negative_score, positive_score
        ):
            results.append({
                "evidence_id": evidence.get("evidence_id"),
                "score": float(pos_logit) - float(neg_logit),
                "negative_logit": float(neg_logit),
                "positive_logit": float(pos_logit),
                "negative_score": float(neg_score),
                "positive_score": float(pos_score),
                "label": bool(evidence.get("label", False)),
                "missing_relation": False,
            })
    return {"pair_id": sample["pair_id"], "results": results}, missing


def main():
    parser = argparse.ArgumentParser(description="Infer the binary evidence gate head on the test set.")
    parser.add_argument("--input_path", default=DEFAULT_RERANK_TEST_PATH)
    parser.add_argument("--model_name", default="model/base_model/Qwen3-Reranker-0.6B")
    parser.add_argument(
        "--adapter_path",
        default="model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735",
    )
    parser.add_argument(
        "--classifier_path",
        required=True,
        help="Gate checkpoint directory or classifier.pt. Validation macro F1 was highest at checkpoint-32000.",
    )
    parser.add_argument("--output_dir", default="data/pipeline_output/rerank/revision/ours")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--fields",
        default="text_link",
        choices=sorted(INSTRUCTIONS),
        help="Must match training. The saved head was trained with text_link.",
    )
    args = parser.parse_args()

    classifier_path = resolve_classifier_path(args.classifier_path)
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = output_path_for(classifier_path, args.input_path, args.output_dir)
    done = load_done_pair_ids(output_path)
    print(f"Classifier: {classifier_path}")
    print(f"Document fields: {args.fields}")
    print(f"Output path: {output_path}")
    print(f"Already done pair_ids: {len(done)}")

    classifier = GatedEvidenceClassifier(
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        classifier_path=classifier_path,
        max_length=args.max_length,
        dtype=args.dtype,
        device_map=args.device_map,
    )

    total = skipped = written = missing = 0
    n_samples = sum(1 for _ in open(args.input_path, encoding="utf-8"))
    with open(output_path, "a", encoding="utf-8") as handle:
        for sample in tqdm(iter_jsonl(args.input_path), total=n_samples, desc="Gate classifier"):
            total += 1
            if sample["pair_id"] in done:
                skipped += 1
                continue
            record, n_missing = score_query(sample, classifier, args.batch_size, args.fields)
            missing += n_missing
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written % 20 == 0:
                handle.flush()
                os.fsync(handle.fileno())
                print(f"written={written}, total={total}, skipped={skipped}, missing={missing}")

    print(f"Done. total={total}, skipped={skipped}, written={written}, missing={missing}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
