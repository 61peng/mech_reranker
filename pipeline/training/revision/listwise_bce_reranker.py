#!/usr/bin/env python3
"""Listwise ranking plus pointwise BCE on the same yes/no logit.

Register this file alone:

    --external_plugins pipeline/training/revision/listwise_bce_reranker.py
    --loss_type listwise_bce

Do not load ``pointwise_reranker_collator.py`` or ``type_contrast_reranker.py``
in the same command. Those plugins replace the same collator.

Training samples the official listwise groups (``MAX_POSITIVE_SAMPLES``,
``MAX_NEGATIVE_SAMPLES``). Every score in that group is the generative
reranker logit ``log P(yes) - log P(no)``. The loss is

    L = L_listwise + LISTWISE_BCE_WEIGHT * BCEWithLogits(logit, label)

``RERANKER_POS_WEIGHT`` is the positive-class weight inside BCE.

Evaluation scores every candidate of a query once. ``ndcg20`` is nDCG@20
in percent, using the same binary DCG as ``pipeline/eval/eval_rerank.py``.
Use it as ``--metric_for_best_model ndcg20`` with ``--greater_is_better true``.
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from swift.loss import BaseLoss, loss_map
from swift.template.base import Template
from swift.trainers.reranker_trainer import RerankerTrainer
from swift.utils import get_logger

logger = get_logger()

STASH: Dict[str, Any] = {"eval": False, "spans": None}
Span = Tuple[int, int, int]


def document_scores(outputs) -> torch.Tensor:
    logits = outputs.logits
    if logits.dim() == 3:
        logits = logits[:, -1, :]
    scores = logits.squeeze(-1).float()
    if scores.dim() != 1:
        raise ValueError(f"expected one score per document, got shape {tuple(outputs.logits.shape)}")
    return scores


def official_listwise(scores: torch.Tensor, labels: torch.Tensor, temperature: float, min_group_size: int) -> torch.Tensor:
    """Each 1 starts a group that runs until the next 1. The positive is index 0."""
    labels = labels.view(-1)
    positive_indices = torch.nonzero(labels == 1, as_tuple=False).squeeze(-1)
    if positive_indices.numel() == 0:
        return scores.sum() * 0.0
    if positive_indices.dim() == 0:
        positive_indices = positive_indices.unsqueeze(0)
    terms = []
    for i, pos_idx in enumerate(positive_indices.tolist()):
        group_end = positive_indices[i + 1].item() if i + 1 < len(positive_indices) else labels.numel()
        if group_end - pos_idx < min_group_size:
            continue
        group = scores[pos_idx:group_end] / temperature
        target = torch.zeros(1, dtype=torch.long, device=scores.device)
        terms.append(F.cross_entropy(group.unsqueeze(0), target))
    if not terms:
        return scores.sum() * 0.0
    return torch.stack(terms).mean()


def full_listwise(scores: torch.Tensor, spans: Sequence[Span], temperature: float, min_group_size: int) -> torch.Tensor:
    """Each positive against every negative of the same query."""
    terms = []
    for start, pos_end, end in spans:
        negatives = scores[pos_end:end]
        for index in range(start, pos_end):
            group = torch.cat([scores[index:index + 1], negatives], dim=0)
            if group.numel() < min_group_size:
                continue
            target = torch.zeros(1, dtype=torch.long, device=scores.device)
            terms.append(F.cross_entropy((group / temperature).unsqueeze(0), target))
    if not terms:
        return scores.sum() * 0.0
    return torch.stack(terms).mean()


def bce_loss(scores: torch.Tensor, labels: torch.Tensor, pos_weight: float) -> torch.Tensor:
    targets = labels.to(device=scores.device, dtype=scores.dtype).reshape(-1)
    weight = torch.tensor([pos_weight], device=scores.device, dtype=scores.dtype)
    return nn.BCEWithLogitsLoss(pos_weight=weight)(scores, targets)


def ndcg_at_k(scores: torch.Tensor, spans: Sequence[Span], k: int = 20) -> List[float]:
    """Binary nDCG@k in percent. Positives occupy ``[start, pos_end)``."""
    values = []
    for start, pos_end, end in spans:
        n_pos = pos_end - start
        n = end - start
        if n_pos <= 0 or n <= 0:
            continue
        group = scores[start:end]
        labels = torch.zeros(n, device=group.device, dtype=group.dtype)
        labels[:n_pos] = 1
        order = torch.argsort(group, descending=True, stable=True)
        top = labels[order][:k]
        positions = torch.arange(top.numel(), device=group.device, dtype=group.dtype)
        discounts = torch.log2(positions + 2)
        dcg = torch.sum(top / discounts)
        ideal = min(n_pos, k)
        ideal_positions = torch.arange(ideal, device=group.device, dtype=group.dtype)
        idcg = torch.sum(1.0 / torch.log2(ideal_positions + 2))
        values.append(float((dcg / idcg).item()) * 100.0)
    return values


def _candidate(row: Dict[str, Any], index: int) -> Dict[str, Any]:
    return {
        key: row[key][index]
        for key in row.keys()
        if isinstance(row[key], list) and index < len(row[key]) and row[key][index] is not None
    }


def _collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
    if not self.is_training:
        return Template._reranker_data_collator_listwise_bce_official(self, batch, padding_to=padding_to)

    max_positive = int(os.environ.get("MAX_POSITIVE_SAMPLES", "1"))
    max_negative = int(os.environ.get("MAX_NEGATIVE_SAMPLES", "7"))
    labels_list: List[int] = []
    new_batch: List[Dict[str, Any]] = []
    spans: List[Span] = []

    for row in batch:
        labels = row.pop("labels", None)
        if not labels:
            continue
        positive_num = sum(int(x) for x in labels)
        negative_num = len(labels) - positive_num
        if positive_num == 0 or negative_num == 0:
            continue
        if STASH["eval"]:
            start = len(new_batch)
            for index in range(positive_num):
                new_batch.append(_candidate(row, index))
                labels_list.append(1)
            for index in range(negative_num):
                new_batch.append(_candidate(row, index + positive_num))
                labels_list.append(0)
            spans.append((start, start + positive_num, len(new_batch)))
            continue
        n_pos = min(positive_num, max_positive)
        n_neg = min(negative_num, max_negative)
        for index in random.sample(range(positive_num), n_pos):
            new_batch.append(_candidate(row, index))
            labels_list.append(1)
            for neg_index in random.sample(range(negative_num), n_neg):
                new_batch.append(_candidate(row, neg_index + positive_num))
                labels_list.append(0)

    res = self._data_collator(new_batch, padding_to=padding_to)
    res["num_samples"] = len(new_batch)
    if labels_list:
        res["labels"] = torch.tensor(labels_list, dtype=torch.long)
    if spans:
        res["query_spans"] = spans
    return res


def _compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    STASH["spans"] = inputs.pop("query_spans", None)
    return RerankerTrainer._compute_loss_listwise_bce_official(
        self,
        model,
        inputs,
        return_outputs=return_outputs,
        num_items_in_batch=num_items_in_batch,
    )


def _init_trainer(self, *args, **kwargs):
    RerankerTrainer._init_listwise_bce_official(self, *args, **kwargs)
    workers = getattr(self.args, "dataloader_num_workers", 0) or 0
    if workers != 0:
        logger.info("listwise_bce sets dataloader_num_workers to 0 so validation scores each full query")
        self.args.dataloader_num_workers = 0


def _evaluation_loop(self, *args, **kwargs):
    STASH["eval"] = True
    try:
        return RerankerTrainer._evaluation_loop_listwise_bce_official(self, *args, **kwargs)
    finally:
        STASH["eval"] = False
        STASH["spans"] = None


class ListwiseBCELoss(BaseLoss):
    """Official listwise CE plus a fixed-weight BCE on the same scores."""

    def __call__(self, outputs, labels, num_items_in_batch=None, loss_scale=None, **kwargs) -> torch.Tensor:
        scores = document_scores(outputs)
        labels = labels.view(-1).to(device=scores.device)
        temperature = float(os.environ.get("LISTWISE_RERANKER_TEMPERATURE", "1.0"))
        min_group_size = int(os.environ.get("LISTWISE_RERANKER_MIN_GROUP_SIZE", "2"))
        bce_weight = float(os.environ.get("LISTWISE_BCE_WEIGHT", "0.1"))
        pos_weight = float(os.environ.get("RERANKER_POS_WEIGHT", "10.925982"))
        spans = STASH.get("spans")
        if spans:
            listwise = full_listwise(scores, spans, temperature, min_group_size)
        else:
            listwise = official_listwise(scores, labels, temperature, min_group_size)
        bce = bce_loss(scores, labels, pos_weight)
        mode = "eval" if STASH.get("eval") else "train"
        metrics = self.trainer.custom_metrics[mode]
        metrics["listwise"].update(listwise.detach())
        metrics["bce"].update(bce.detach())
        if spans:
            ndcg = ndcg_at_k(scores.detach(), spans, 20)
            if ndcg:
                metrics["ndcg20"].update(ndcg)
        return listwise + bce_weight * bce


if not hasattr(Template, "_reranker_data_collator_listwise_bce_official"):
    Template._reranker_data_collator_listwise_bce_official = Template._reranker_data_collator
Template._reranker_data_collator = _collator

if not hasattr(RerankerTrainer, "_compute_loss_listwise_bce_official"):
    RerankerTrainer._compute_loss_listwise_bce_official = RerankerTrainer.compute_loss
    RerankerTrainer._evaluation_loop_listwise_bce_official = RerankerTrainer.evaluation_loop
    RerankerTrainer._init_listwise_bce_official = RerankerTrainer.__init__
RerankerTrainer.compute_loss = _compute_loss
RerankerTrainer.evaluation_loop = _evaluation_loop
RerankerTrainer.__init__ = _init_trainer

loss_map["listwise_bce"] = ListwiseBCELoss
