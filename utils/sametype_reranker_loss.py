"""Weighted listwise plus multi-positive reranker loss for ms-swift.

Register with ``--external_plugins utils/sametype_reranker_loss.py`` and
``--loss_type sametype_reranker``.

Swift's default collator builds one group per positive, and resamples
negatives for each of them. This plugin packs the sampled positives and one
shared negative set into a single group, labels ``[1, 1, ..., 0, 0, ...]``.
The loss is then

    L = w_list * L_list + w_multi * L_multi

L_list is the original listwise cross-entropy, applied to each positive
against the shared negatives. L_multi puts every positive and those negatives
in one softmax, so cross-type and same-type positives are trained together.

Environment variables:
    LISTWISE_RERANKER_TEMPERATURE   softmax temperature (default 1.0)
    LISTWISE_RERANKER_MIN_GROUP_SIZE
                                    skip a group smaller than this (default 2)
    RERANKER_LISTWISE_WEIGHT        weight of L_list (default 1.0)
    RERANKER_MULTIPOS_WEIGHT        weight of L_multi (default 1.0)
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from swift.loss import BaseLoss, loss_map
from swift.template.base import Template


def document_scores(outputs) -> torch.Tensor:
    """One score per document: log P(yes) - log P(no), already the lm_head output."""
    logits = outputs.logits
    if logits.dim() == 3:
        logits = logits[:, -1, :]
    scores = logits.squeeze(-1).float()
    if scores.dim() != 1:
        raise ValueError(f"expected one score per document, got shape {tuple(logits.shape)}")
    return scores


def iter_groups(labels: torch.Tensor):
    """Yield (pos_start, pos_end, group_end) for labels laid out as 1s then 0s."""
    labels = labels.view(-1)
    n = labels.numel()
    i = 0
    while i < n:
        if labels[i] != 1:
            i += 1
            continue
        j = i + 1
        while j < n and labels[j] == 1:
            j += 1
        k = j
        while k < n and labels[k] == 0:
            k += 1
        yield i, j, k
        i = k


def group_losses(scores: torch.Tensor, labels: torch.Tensor, temperature: float, min_group_size: int):
    """Return (listwise mean, multi-positive mean, n_groups)."""
    listwise_terms = []
    multi_terms = []
    for pos_start, pos_end, group_end in iter_groups(labels):
        n_pos = pos_end - pos_start
        n_neg = group_end - pos_end
        if n_pos + n_neg < min_group_size or n_pos == 0 or n_neg == 0:
            continue
        neg = scores[pos_end:group_end]
        pos = scores[pos_start:pos_end]
        # Original listwise: each positive is the class-0 target against the shared negatives.
        for p in range(n_pos):
            group = torch.cat([pos[p:p + 1], neg], dim=0) / temperature
            target = torch.zeros(1, dtype=torch.long, device=scores.device)
            listwise_terms.append(F.cross_entropy(group.unsqueeze(0), target))
        # All positives and the shared negatives in one softmax.
        all_scores = torch.cat([pos, neg], dim=0) / temperature
        log_prob = pos / temperature - torch.logsumexp(all_scores, dim=0)
        multi_terms.append(-log_prob.mean())

    if not listwise_terms:
        zero = scores.sum() * 0.0
        return zero, zero, 0
    return torch.stack(listwise_terms).mean(), torch.stack(multi_terms).mean(), len(multi_terms)


class SameTypeRerankerLoss(BaseLoss):
    """w_list * single-positive listwise + w_multi * multi-positive InfoNCE."""

    def __call__(self, outputs, labels, num_items_in_batch=None, loss_scale=None, **kwargs) -> torch.Tensor:
        scores = document_scores(outputs)
        labels = labels.view(-1).to(device=scores.device)
        temperature = float(os.environ.get("LISTWISE_RERANKER_TEMPERATURE", "1.0"))
        min_group_size = int(os.environ.get("LISTWISE_RERANKER_MIN_GROUP_SIZE", "2"))
        w_list = float(os.environ.get("RERANKER_LISTWISE_WEIGHT", "1.0"))
        w_multi = float(os.environ.get("RERANKER_MULTIPOS_WEIGHT", "1.0"))
        listwise, multi, _ = group_losses(scores, labels, temperature, min_group_size)
        return w_list * listwise + w_multi * multi


def _candidate(row: Dict[str, Any], index: int) -> Dict[str, Any]:
    return {
        key: row[key][index]
        for key in row.keys()
        if isinstance(row[key], list) and row[key][index] is not None
    }


def _shared_negative_collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
    """One group per query: sampled positives, then one shared negative set."""
    if not self.is_training:
        return Template._reranker_data_collator_original(self, batch, padding_to=padding_to)

    max_positive_samples = int(os.environ.get("MAX_POSITIVE_SAMPLES", 1))
    max_negative_samples = int(os.environ.get("MAX_NEGATIVE_SAMPLES", 7))
    labels_list: List[int] = []
    new_batch: List[Dict[str, Any]] = []
    for row in batch:
        labels = row.pop("labels", None)
        if not labels:
            continue
        positive_num = sum(1 for x in labels if x == 1)
        negative_num = len(labels) - positive_num
        n_pos = min(positive_num, max_positive_samples)
        n_neg = min(negative_num, max_negative_samples)
        if n_pos == 0 or n_neg == 0:
            continue
        for i in random.sample(range(positive_num), n_pos):
            new_batch.append(_candidate(row, i))
            labels_list.append(1)
        for j in random.sample(range(negative_num), n_neg):
            new_batch.append(_candidate(row, j + positive_num))
            labels_list.append(0)

    num_samples = len(new_batch)
    res = self._data_collator(new_batch, padding_to=padding_to)
    res["num_samples"] = num_samples
    if labels_list:
        res["labels"] = torch.tensor(labels_list, dtype=torch.long)
    return res


if not hasattr(Template, "_reranker_data_collator_original"):
    Template._reranker_data_collator_original = Template._reranker_data_collator
    Template._reranker_data_collator = _shared_negative_collator

loss_map["sametype_reranker"] = SameTypeRerankerLoss
