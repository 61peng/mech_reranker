"""Query-level ranking eval for a swift reranker.

This module does not change the loss or the collator. A training plugin calls
``evaluation_loop`` when ``--val_dataset`` is a jsonl whose rows carry
``pair_id``. Rows are grouped back into queries and scored with
``pipeline/eval/eval_rerank.py``. ``ndcg`` and ``mrr`` alias ``nDCG@20`` and
``MRR``. Each eval also writes one score file for every query.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional

import torch

from swift.trainers.reranker_trainer import RerankerTrainer

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_RANK_CACHE: Dict[tuple, List[tuple]] = {}


def _existing_file(path: str) -> str:
    if path and os.path.isfile(path):
        return path
    rooted = os.path.join(_ROOT, path) if path else ""
    if rooted and os.path.isfile(rooted):
        return rooted
    return ""


def _val_dataset_path(trainer) -> str:
    env_path = _existing_file(os.environ.get("RERANK_EVAL_JSONL", "").strip())
    if env_path:
        return env_path
    paths = getattr(trainer.args, "val_dataset", None) or []
    if isinstance(paths, str):
        paths = [paths]
    for path in paths:
        found = _existing_file(path) if isinstance(path, str) else ""
        if found:
            return found
    # Trainer arguments drop val_dataset. The pipeline writes it to args.json.
    output_dir = getattr(trainer.args, "output_dir", "") or ""
    args_path = os.path.join(output_dir, "args.json")
    if os.path.isfile(args_path):
        with open(args_path, encoding="utf-8") as handle:
            saved = json.load(handle)
        saved_paths = saved.get("val_dataset") or []
        if isinstance(saved_paths, str):
            saved_paths = [saved_paths]
        for path in saved_paths:
            found = _existing_file(path) if isinstance(path, str) else ""
            if found:
                return found
    return ""


def _pair_id(row: Dict[str, Any]):
    return row.get("pair_id") or (row.get("metadata") or {}).get("pair_id")


def _is_listwise_query(row: Dict[str, Any]) -> bool:
    n_pos = len(row.get("positive_messages") or [])
    n_neg = len(row.get("negative_messages") or [])
    return n_pos + n_neg > 1


def _is_swift_ranking_file(path: str) -> bool:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            return bool(_pair_id(row)) and "messages" in row
    return False


def _encode_document(template, instruction: str, query: str, document: str) -> List[int]:
    encoded = template.encode({
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": query},
        ],
        "positive_messages": [[{"role": "assistant", "content": document}]],
    })
    input_ids = encoded["input_ids"]
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    if not input_ids or isinstance(input_ids[0], list):
        raise ValueError("reranker template did not return one token-id sequence")
    return input_ids


def _instruction_query(row: Dict[str, Any]):
    instruction = ""
    query = ""
    for message in row.get("messages") or []:
        role = message.get("role")
        if role == "system":
            instruction = message.get("content") or ""
        elif role == "user":
            query = message.get("content") or ""
    return instruction, query


def _documents(row: Dict[str, Any]):
    """(label, document, evidence_id) in swift encode order: positives, then negatives."""
    stored = (row.get("metadata") or {}).get("evidence_ids") or []
    documents = []
    cursor = 0
    for label, key in ((1, "positive_messages"), (0, "negative_messages")):
        for bundle in row.get(key) or []:
            document = ""
            if isinstance(bundle, list) and bundle:
                document = bundle[0].get("content") or ""
            if stored and cursor < len(stored):
                evidence_id = stored[cursor]
            elif not _is_listwise_query(row) and row.get("evidence_id") is not None:
                evidence_id = row.get("evidence_id")
            else:
                evidence_id = cursor
            documents.append((label, document, evidence_id))
            cursor += 1
    return documents


def _ranking_groups(template, path: str):
    key = (os.path.abspath(path), int(template.max_length or 0))
    cached = _RANK_CACHE.get(key)
    if cached is not None:
        return cached

    grouped: Dict[str, Dict[str, list]] = {}
    order: List[str] = []
    n_docs = 0
    n_skipped = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pair_id = _pair_id(row)
            instruction, query = _instruction_query(row)
            documents = [(label, document, evidence_id)
                         for label, document, evidence_id in _documents(row)
                         if document]
            if not pair_id or not query or not documents:
                n_skipped += 1
                continue
            # A listwise row is already one query. Pointwise rows share a pair_id.
            group_key = f"{len(order)}:{pair_id}" if _is_listwise_query(row) else pair_id
            if group_key not in grouped:
                grouped[group_key] = {"pair_id": pair_id, "labels": [], "sequences": [], "evidence_ids": []}
                order.append(group_key)
            bucket = grouped[group_key]
            for label, document, evidence_id in documents:
                bucket["sequences"].append(_encode_document(template, instruction, query, document))
                bucket["labels"].append(label)
                bucket["evidence_ids"].append(evidence_id)
                n_docs += 1
    groups = [(grouped[key]["pair_id"], grouped[key]) for key in order]
    print(
        f"[rank-eval] tokenized {n_docs} documents, {len(groups)} queries from {path}, skipped {n_skipped}",
        flush=True,
    )
    _RANK_CACHE[key] = groups
    return groups


def _score_sequences(model, tokenizer, sequences: List[List[int]], batch_size: int) -> List[float]:
    from swift.utils import get_last_valid_indices

    device = next(model.parameters()).device
    scores: List[float] = []
    total = len(sequences)
    for start in range(0, total, batch_size):
        chunk = sequences[start:start + batch_size]
        batch = tokenizer.pad({"input_ids": chunk}, padding=True, return_tensors="pt")
        batch = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
        with torch.inference_mode():
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        if logits.dim() == 3 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        if logits.dim() != 2:
            raise ValueError(f"expected yes-no scores [batch, seq], got {tuple(logits.shape)}")
        index = get_last_valid_indices(batch["attention_mask"]).to(logits.device)
        chosen = logits[torch.arange(logits.size(0), device=logits.device), index]
        scores.extend(chosen.float().cpu().tolist())
        done = min(start + batch_size, total)
        if done == total or done % (batch_size * 50) == 0:
            print(f"[rank-eval] scored {done}/{total}", flush=True)
    return scores


def _prediction_path(trainer, step: int) -> str:
    output_dir = (getattr(trainer.args, "output_dir", "") or "").rstrip("/")
    run_name = os.path.basename(output_dir)
    parent_name = os.path.basename(os.path.dirname(output_dir))
    if re.match(r"^v\d+-\d{8}-", run_name) and parent_name:
        run_name = parent_name
    folder = os.environ.get("RERANK_EVAL_OUTPUT_DIR", "data/pipeline_output/rerank/revision/ours")
    if not os.path.isabs(folder):
        folder = os.path.join(_ROOT, folder)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"test_{run_name}_{step}.jsonl")


def _build_records(groups, scores: List[float]) -> List[Dict[str, Any]]:
    """Build the same query records that are written to disk and scored by eval_rerank."""
    from utils.rerank_metrics import labels_for_record, metrics_for_labels, METRIC_ORDER

    records = []
    offset = 0
    for pair_id, bucket in groups:
        labels = bucket["labels"]
        evidence_ids = bucket["evidence_ids"]
        group_scores = scores[offset:offset + len(labels)]
        offset += len(labels)
        if len(group_scores) != len(labels):
            raise RuntimeError(f"{pair_id} has {len(labels)} labels and {len(group_scores)} scores")
        results = []
        for evidence_id, label, score in zip(evidence_ids, labels, group_scores):
            probability = 1.0 / (1.0 + math.exp(-score))
            results.append({
                "evidence_id": evidence_id,
                "score": score,
                "score_re": score,
                "yes_prob": probability,
                "label": bool(label),
                "missing_relation": False,
            })
        # Same order as the written jsonl / eval_rerank stable ties.
        results.sort(key=lambda item: (item["evidence_id"] is None, item["evidence_id"]))
        records.append({"pair_id": pair_id, "results": results})
    return records


def _mean_metrics_from_records(records: List[Dict[str, Any]]):
    from utils.rerank_metrics import METRIC_ORDER, labels_for_record, metrics_for_labels

    totals = {name: 0.0 for name in METRIC_ORDER}
    count = 0
    for record in records:
        query_metrics = metrics_for_labels(labels_for_record(record))
        if query_metrics is None:
            continue
        count += 1
        for name in METRIC_ORDER:
            totals[name] += float(query_metrics[name])
    if count == 0:
        raise RuntimeError("ranking eval found no query with a positive label")
    metrics = {name: totals[name] / count * 100.0 for name in METRIC_ORDER}
    metrics["ndcg"] = metrics["nDCG@20"]
    metrics["mrr"] = metrics["MRR"]
    return metrics, count


def _write_predictions(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _rank_eval_metrics(trainer, path: str) -> Dict[str, float]:
    batch_size = int(os.environ.get("RERANK_EVAL_BATCH_SIZE", "64"))
    template = trainer.template
    tokenizer = template.tokenizer
    model = trainer.accelerator.unwrap_model(trainer.model)
    was_training = model.training
    was_checkpointing = bool(getattr(model, "is_gradient_checkpointing", False))
    config = getattr(model, "config", None)
    previous_cache = getattr(config, "use_cache", None) if config is not None else None

    started = time.time()
    model.eval()
    if was_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if config is not None:
        config.use_cache = True
    try:
        groups = _ranking_groups(template, path)
        sequences = [ids for _, bucket in groups for ids in bucket["sequences"]]
        scores = _score_sequences(model, tokenizer, sequences, batch_size)
        # Rank/write with the same evidence_id order and metric code as eval_rerank.py.
        records = _build_records(groups, scores)
        metrics, n_queries = _mean_metrics_from_records(records)
        prediction_path = _prediction_path(trainer, int(getattr(trainer.state, "global_step", 0)))
        _write_predictions(prediction_path, records)
        print(f"[rank-eval] wrote {prediction_path}", flush=True)
    finally:
        if config is not None:
            config.use_cache = previous_cache
        if was_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            kwargs = getattr(trainer.args, "gradient_checkpointing_kwargs", None)
            if kwargs:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
            else:
                model.gradient_checkpointing_enable()
        if was_training:
            model.train()

    metrics["n_queries"] = float(n_queries)
    step = int(getattr(trainer.state, "global_step", 0))
    shown = " ".join(f"{name}={metrics[name]:.4f}" for name in metrics if name != "n_queries")
    print(
        f"[rank-eval] step={step} n_queries={n_queries} seconds={time.time() - started:.1f} {shown}",
        flush=True,
    )
    return metrics


def evaluation_loop(
    self,
    dataloader,
    description: str,
    prediction_loss_only: Optional[bool] = None,
    ignore_keys: Optional[List[str]] = None,
    metric_key_prefix: str = "eval",
):
    path = _val_dataset_path(self)
    if not path or not _is_swift_ranking_file(path):
        return RerankerTrainer._query_rank_eval_original(
            self,
            dataloader,
            description,
            prediction_loss_only=prediction_loss_only,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

    import numpy as np
    from transformers.trainer_utils import EvalLoopOutput

    metrics = _rank_eval_metrics(self, path)
    n_queries = int(metrics.pop("n_queries"))
    prefixed = {f"{metric_key_prefix}_{name}": value for name, value in metrics.items()}
    return EvalLoopOutput(
        predictions=np.empty((0,)),
        label_ids=None,
        metrics=prefixed,
        num_samples=n_queries,
    )

