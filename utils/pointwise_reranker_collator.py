"""Pointwise relation BCE for Qwen3-Reranker.

Register with ``--external_plugins utils/pointwise_reranker_collator.py`` and
``--loss_type relation_bce``. Load this file alone. The listwise and contrast
plugins replace the same collator.

Swift's official collator builds ``positive, its negatives`` groups and drops
a row that has no positive. This plugin emits each document with its own
0/1 label. The loss is

    BCEWithLogits(logit_yes - logit_no, label, pos_weight)

``RERANKER_POS_WEIGHT`` is the positive-class weight (default 11.747565333739816,
the train-split negative/positive count). It keeps every row. The sigmoid is
then shifted above the real positive rate, so use the score as a ranking
feature rather than a calibrated probability.

A row may also carry ``positive_channel`` or ``negative_channel`` as the
per-sample loss weight. When those values are present, the loss multiplies
each document's BCE by that weight and does not apply ``RERANKER_POS_WEIGHT``.

When ``--val_dataset`` is a pointwise jsonl whose rows carry ``pair_id``,
each eval step scores that file with the in-memory model and groups rows back
into queries. Metrics are the ``METRIC_ORDER`` names from
``pipeline/eval/eval_rerank.py``, as percentages. ``ndcg`` and ``mrr`` are
aliases of ``nDCG@20`` and ``MRR``, so either ``--metric_for_best_model``
name selects on the query-level score. Predictions are written as one query
per line, in the same shape as the rerank test jsonl. A val file without
``pair_id`` keeps the original loss loop.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn.functional as F
from torch import nn

from swift.loss import BaseLoss, loss_map
from swift.template.base import Template
from swift.trainers.reranker_trainer import RerankerTrainer

STASH: Dict[str, Any] = {"weights": None}


def _candidate(row: Dict[str, Any], index: int) -> Dict[str, Any]:
    return {
        key: row[key][index]
        for key in row.keys()
        if isinstance(row[key], list) and index < len(row[key]) and row[key][index] is not None
    }


def _pointwise_collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
    if not self.is_training:
        return Template._reranker_data_collator_pointwise_original(self, batch, padding_to=padding_to)

    labels_list: List[int] = []
    weight_list: List[float] = []
    new_batch: List[Dict[str, Any]] = []
    for row in batch:
        labels = row.pop("labels", None)
        sample_weights = row.pop("sample_weights", None)
        if not labels:
            continue
        for index, label in enumerate(labels):
            new_batch.append(_candidate(row, index))
            labels_list.append(int(label))
            if sample_weights is not None:
                weight_list.append(float(sample_weights[index]))

    res = self._data_collator(new_batch, padding_to=padding_to)
    res["num_samples"] = len(new_batch)
    if labels_list:
        res["labels"] = torch.tensor(labels_list, dtype=torch.long)
    if weight_list:
        if len(weight_list) != len(labels_list):
            raise ValueError("sample_weights and labels have different lengths")
        res["sample_weights"] = torch.tensor(weight_list, dtype=torch.float)
    return res


def _encode_with_sample_weights(self, inputs):
    encoded = Template._reranker_encode_pointwise_bce_original(self, inputs)
    if self.is_training and isinstance(encoded, dict):
        weights = []
        for item in list(inputs.positive) + list(inputs.negative):
            if item.channel is None or item.channel == "":
                weights.append(None)
            else:
                weights.append(float(item.channel))
        if any(weight is not None for weight in weights):
            if any(weight is None for weight in weights):
                raise ValueError("some candidates in the row have no sample weight")
            encoded["sample_weights"] = weights
    return encoded


def _compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    STASH["weights"] = inputs.pop("sample_weights", None)
    return RerankerTrainer._compute_loss_pointwise_bce_original(
        self,
        model,
        inputs,
        return_outputs=return_outputs,
        num_items_in_batch=num_items_in_batch,
    )


class RelationBCELoss(BaseLoss):
    """BCE on the yes/no logit.

    Per-sample weights replace ``pos_weight`` when the batch carries them.
    Otherwise every positive is scaled by ``RERANKER_POS_WEIGHT``.
    """

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs) -> torch.Tensor:
        logits = outputs.logits
        if logits.dim() == 2 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        logits = logits.float()
        if logits.dim() != 1:
            raise ValueError(f"expected one score per document, got shape {tuple(outputs.logits.shape)}")
        targets = labels.to(device=logits.device, dtype=logits.dtype).reshape(-1)
        if targets.shape != logits.shape:
            raise ValueError(f"label shape {tuple(targets.shape)} != score shape {tuple(logits.shape)}")
        weights = STASH.get("weights")
        if weights is None:
            weight = float(os.environ.get("RERANKER_POS_WEIGHT", "11.747565333739816"))
            pos_weight = torch.tensor([weight], device=logits.device, dtype=logits.dtype)
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)(logits, targets)
        weights = weights.to(device=logits.device, dtype=logits.dtype).reshape(-1)
        if weights.shape != logits.shape:
            raise ValueError(f"weight shape {tuple(weights.shape)} != score shape {tuple(logits.shape)}")
        per_sample = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return (per_sample * weights).mean()


loss_map["relation_bce"] = RelationBCELoss

if not hasattr(Template, "_reranker_data_collator_pointwise_original"):
    Template._reranker_data_collator_pointwise_original = Template._reranker_data_collator
Template._reranker_data_collator = _pointwise_collator

if not hasattr(Template, "_reranker_encode_pointwise_bce_original"):
    Template._reranker_encode_pointwise_bce_original = Template._reranker_encode
Template._reranker_encode = _encode_with_sample_weights

if not hasattr(RerankerTrainer, "_compute_loss_pointwise_bce_original"):
    RerankerTrainer._compute_loss_pointwise_bce_original = RerankerTrainer.compute_loss
RerankerTrainer.compute_loss = _compute_loss


from utils.query_rank_eval import evaluation_loop  # noqa: E402

if not hasattr(RerankerTrainer, "_query_rank_eval_original"):
    RerankerTrainer._query_rank_eval_original = RerankerTrainer.evaluation_loop
RerankerTrainer.evaluation_loop = evaluation_loop

