"""Listwise ranking plus PSPP-type-conditioned representation contrast.

Register with ``--external_plugins utils/type_contrast_reranker.py`` and
``--loss_type type_contrast_reranker``.

Each training row keeps source types on ``positive_channel`` and
``negative_channel``. A channel is ``{"types": [...], "text": ...}``: one
surface text keeps every source type it appeared under. The collator still
builds the official listwise groups
(one positive, its own negatives). It then appends one contrast tuple:

- anchor positive ``e_a+``
- another positive ``e_p+``
- negatives whose source type equals ``e_p+``

A cross-type pair is preferred when one exists. Queries that lack two
positives, or a same-type negative for the second positive, keep the listwise
term and skip the contrast term.

The contrast term uses a projection head on the last non-padding hidden state.
The head is trained and saved as ``ctr_proj.pt``. Inference does not load it;
the reranker score stays ``log P(yes) - log P(no)``.

Environment variables:
    LISTWISE_RERANKER_TEMPERATURE   listwise softmax temperature (default 1.0)
    LISTWISE_RERANKER_MIN_GROUP_SIZE
    CTR_LOSS_WEIGHT                 alpha on the contrast term (default 0.1)
    CTR_TEMPERATURE                 contrast temperature tau (default 0.1)
    CTR_NEGATIVE_SAMPLES            negatives in one contrast tuple (default 10)
    MAX_POSITIVE_SAMPLES / MAX_NEGATIVE_SAMPLES
                                    official listwise sampling caps
"""

from __future__ import annotations

import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from swift.loss import BaseLoss, loss_map
from swift.template.base import Template
from swift.trainers.reranker_trainer import RerankerTrainer
from swift.utils import get_last_valid_indices, get_logger

logger = get_logger()

STASH: Dict[str, Any] = {}
PROJ_NAME = "ctr_proj"


class ProjectionHead(nn.Module):
    """Small MLP used only while training the contrast term."""

    def __init__(self, hidden_size: int, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, proj_dim),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(hidden.float()), dim=-1)


def document_scores(outputs) -> torch.Tensor:
    logits = outputs.logits
    if logits.dim() == 3:
        logits = logits[:, -1, :]
    scores = logits.squeeze(-1).float()
    if scores.dim() != 1:
        raise ValueError(f"expected one score per document, got shape {tuple(scores.shape)}")
    return scores


def listwise_loss(scores: torch.Tensor, labels: torch.Tensor, temperature: float, min_group_size: int) -> torch.Tensor:
    """Official listwise CE: each 1 starts a group that runs until the next 1."""
    labels = labels.view(-1)
    positive_indices = torch.nonzero(labels == 1, as_tuple=False).squeeze(-1)
    if positive_indices.numel() == 0:
        return scores.sum() * 0.0
    if positive_indices.dim() == 0:
        positive_indices = positive_indices.unsqueeze(0)
    terms = []
    for i, pos_idx in enumerate(positive_indices.tolist()):
        group_end = positive_indices[i + 1].item() if i + 1 < len(positive_indices) else labels.numel()
        if group_end - pos_idx < min_group_size or labels[pos_idx] != 1:
            continue
        group = scores[pos_idx:group_end] / temperature
        target = torch.zeros(1, dtype=torch.long, device=scores.device)
        terms.append(F.cross_entropy(group.unsqueeze(0), target))
    if not terms:
        return scores.sum() * 0.0
    return torch.stack(terms).mean()


def contrast_loss(z: torch.Tensor, groups: List[Dict[str, Any]], temperature: float) -> torch.Tensor:
    """InfoNCE with anchor, one positive, and same-source-type negatives."""
    terms = []
    for group in groups:
        if group.get("anchor") is None:
            continue
        anchor = z[group["anchor"]]
        positive = z[group["positive"]]
        negatives = z[group["negatives"]]
        sim_pos = torch.dot(anchor, positive) / temperature
        sim_neg = negatives @ anchor / temperature
        logits = torch.cat([sim_pos.view(1), sim_neg], dim=0)
        target = torch.zeros(1, dtype=torch.long, device=z.device)
        terms.append(F.cross_entropy(logits.unsqueeze(0), target))
    if not terms:
        return z.sum() * 0.0
    return torch.stack(terms).mean()


def norm_link(value) -> str:
    text = " ".join(str(value or "").split())
    if "→" not in text:
        return text
    left, right = text.split("→", 1)
    return f"{left.strip()} → {right.strip()}"


def parse_source(value):
    """Return ``(types, text_key)`` from a string, a type list, or ``{types, text}``."""
    text = ""
    raw_types: List[Any]
    if isinstance(value, dict):
        raw_types = list(value.get("types") or [])
        text = str(value.get("text") or "")
    elif isinstance(value, (list, tuple)):
        raw_types = list(value)
    else:
        raw_types = [value] if value else []
    types = []
    for item in raw_types:
        source_type = norm_link(item)
        if source_type and source_type not in types:
            types.append(source_type)
    return types, text


def _same_text(left: str, right: str) -> bool:
    return bool(left) and left == right


def pick_contrast(pos_sources: List[Any], neg_sources: List[Any], k: int):
    """Return original-row indexes (anchor, positive, negatives).

    Identical texts cannot form the anchor/positive pair. Negatives in the
    returned group are unique by text and do not repeat either side of that
    pair. A positive may carry several source types; negatives are drawn from
    a type the anchor does not have when that type exists.
    """
    positives = [parse_source(value) for value in pos_sources]
    negatives = [parse_source(value) for value in neg_sources]
    neg_by = defaultdict(list)
    for j, (types, _) in enumerate(negatives):
        for source_type in types:
            neg_by[source_type].append(j)

    def has_negative(types):
        return any(neg_by.get(source_type) for source_type in types)

    eligible = [i for i, (types, _) in enumerate(positives) if has_negative(types)]
    if len(positives) < 2 or not eligible:
        return None

    def different_item(left, right):
        if left == right:
            return False
        if _same_text(positives[left][1], positives[right][1]):
            return False
        return True

    cross = [
        i for i in eligible
        if any(different_item(i, other) and set(positives[other][0]) != set(positives[i][0]) for other in range(len(positives)))
    ]
    positive_index = random.choice(cross or eligible)
    positive_types, positive_text = positives[positive_index]
    anchors = [
        i for i in range(len(positives))
        if different_item(positive_index, i) and set(positives[i][0]) != set(positive_types)
    ]
    if not anchors:
        anchors = [i for i in range(len(positives)) if different_item(positive_index, i)]
    if not anchors:
        return None
    anchor_index = random.choice(anchors)
    anchor_types, anchor_text = positives[anchor_index]
    preferred = [source_type for source_type in positive_types if source_type not in set(anchor_types) and neg_by.get(source_type)]
    match_types = preferred or [source_type for source_type in positive_types if neg_by.get(source_type)]
    banned = {text for text in (positive_text, anchor_text) if text}
    pool = []
    seen_text = set()
    seen_index = set()
    for source_type in match_types:
        for j in neg_by[source_type]:
            if j in seen_index:
                continue
            seen_index.add(j)
            text = negatives[j][1]
            if text and (text in banned or text in seen_text):
                continue
            if text:
                seen_text.add(text)
            pool.append(j)
    if not pool:
        return None
    chosen = random.sample(pool, min(k, len(pool)))
    return anchor_index, positive_index, chosen


def _candidate(row: Dict[str, Any], index: int) -> Dict[str, Any]:
    return {
        key: row[key][index]
        for key in row.keys()
        if isinstance(row[key], list) and index < len(row[key]) and row[key][index] is not None
    }


def _contrast_collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
    if not self.is_training or not any(isinstance(row.get("source_types"), list) for row in batch):
        return Template._reranker_data_collator_official(self, batch, padding_to=padding_to)

    max_positive = int(os.environ.get("MAX_POSITIVE_SAMPLES", 1))
    max_negative = int(os.environ.get("MAX_NEGATIVE_SAMPLES", 7))
    contrast_negatives = int(os.environ.get("CTR_NEGATIVE_SAMPLES", 10))
    labels_list: List[int] = []
    new_batch: List[Dict[str, Any]] = []
    segments: List[Dict[str, Any]] = []

    for row in batch:
        labels = row.pop("labels", None)
        source_types = row.pop("source_types", None)
        if not labels or not source_types or len(source_types) != len(labels):
            continue
        positive_num = sum(1 for x in labels if x == 1)
        negative_num = len(labels) - positive_num
        n_pos = min(positive_num, max_positive)
        n_neg = min(negative_num, max_negative)
        if n_pos == 0 or n_neg == 0:
            continue

        listwise_start = len(new_batch)
        for i in random.sample(range(positive_num), n_pos):
            new_batch.append(_candidate(row, i))
            labels_list.append(1)
            for j in random.sample(range(negative_num), n_neg):
                new_batch.append(_candidate(row, j + positive_num))
                labels_list.append(0)
        listwise_end = len(new_batch)

        segment: Dict[str, Any] = {"listwise": (listwise_start, listwise_end), "anchor": None}
        picked = pick_contrast(source_types[:positive_num], source_types[positive_num:], contrast_negatives)
        if picked is not None:
            anchor_index, positive_index, negative_indexes = picked
            offset = len(new_batch)
            for index in [anchor_index, positive_index, *[j + positive_num for j in negative_indexes]]:
                new_batch.append(_candidate(row, index))
                labels_list.append(1 if index < positive_num else 0)
            segment["anchor"] = offset
            segment["positive"] = offset + 1
            segment["negatives"] = list(range(offset + 2, offset + 2 + len(negative_indexes)))
        segments.append(segment)

    res = self._data_collator(new_batch, padding_to=padding_to)
    res["num_samples"] = len(new_batch)
    if labels_list:
        res["labels"] = torch.tensor(labels_list, dtype=torch.long)
    res["contrast_segments"] = segments
    return res


def _encode_with_source_types(self, inputs):
    encoded = Template._reranker_encode_official(self, inputs)
    if self.is_training and isinstance(encoded, dict):
        encoded["source_types"] = [(item.channel or "") for item in list(inputs.positive) + list(inputs.negative)]
    return encoded


def _find_lm_head(model):
    seen = set()
    queue = [model]
    while queue:
        module = queue.pop(0)
        if id(module) in seen:
            continue
        seen.add(id(module))
        if hasattr(module, "lm_head") and isinstance(module.lm_head, nn.Module):
            return module.lm_head
        queue.extend(child for _, child in module.named_children())
    raise RuntimeError("could not find lm_head for the contrast hidden state")


def _unwrap(trainer):
    model = trainer.model
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None:
        model = accelerator.unwrap_model(model)
    return model


def _install_head(trainer):
    model = _unwrap(trainer)
    if getattr(model, PROJ_NAME, None) is not None:
        return getattr(model, PROJ_NAME)
    hidden_size = int(model.config.hidden_size)
    device = next(model.parameters()).device
    head = ProjectionHead(hidden_size).to(device=device)
    adapter_dirs = list(getattr(trainer.args, "adapters", None) or [])
    for adapter_dir in adapter_dirs:
        path = os.path.join(adapter_dir, "ctr_proj.pt")
        if os.path.exists(path):
            head.load_state_dict(torch.load(path, map_location="cpu"))
            logger.info(f"Loaded contrast projection head from {path}")
            break
    model.add_module(PROJ_NAME, head)
    logger.info(f"Contrast projection head: hidden {hidden_size} -> 128")
    return head


def _create_optimizer(self, model=None):
    _install_head(self)
    return RerankerTrainer._create_optimizer_official(self, model)


def _save(self, output_dir, state_dict=None):
    RerankerTrainer._save_official(self, output_dir, state_dict)
    head = getattr(_unwrap(self), PROJ_NAME, None)
    if head is None:
        return
    path = os.path.join(output_dir, "ctr_proj.pt")
    torch.save(head.state_dict(), path)
    logger.info(f"Saved contrast projection head to {path}")


def _capture_hidden(module, args):
    STASH["hidden"] = args[0]
    return None


def _compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    STASH["segments"] = inputs.pop("contrast_segments", None)
    STASH["attention_mask"] = inputs.get("attention_mask")
    lm_head = _find_lm_head(model)
    handle = lm_head.register_forward_pre_hook(_capture_hidden)
    try:
        return RerankerTrainer._compute_loss_official(
            self, model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
    finally:
        handle.remove()


class TypeContrastRerankerLoss(BaseLoss):
    """L_listwise on the ranking slice plus alpha * L_ctr on the projection."""

    def __call__(self, outputs, labels, num_items_in_batch=None, loss_scale=None, **kwargs) -> torch.Tensor:
        scores = document_scores(outputs)
        labels = labels.view(-1).to(device=scores.device)
        temperature = float(os.environ.get("LISTWISE_RERANKER_TEMPERATURE", "1.0"))
        min_group_size = int(os.environ.get("LISTWISE_RERANKER_MIN_GROUP_SIZE", "2"))
        alpha = float(os.environ.get("CTR_LOSS_WEIGHT", "0.1"))
        tau = float(os.environ.get("CTR_TEMPERATURE", "0.1"))
        segments = STASH.get("segments") or []

        listwise_terms = []
        for segment in segments:
            start, end = segment["listwise"]
            listwise_terms.append(listwise_loss(scores[start:end], labels[start:end], temperature, min_group_size))
        if listwise_terms:
            listwise = torch.stack(listwise_terms).mean()
        else:
            listwise = listwise_loss(scores, labels, temperature, min_group_size)

        hidden = STASH.get("hidden")
        attention_mask = STASH.get("attention_mask")
        contrast_groups = [segment for segment in segments if segment.get("anchor") is not None]
        if alpha == 0.0 or hidden is None or not contrast_groups:
            return listwise

        if attention_mask is None:
            pooled = hidden[:, -1, :]
        else:
            index = get_last_valid_indices(attention_mask).to(hidden.device)
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), index]
        head = _install_head(self.trainer)
        projected = head(pooled)
        return listwise + alpha * contrast_loss(projected, contrast_groups, tau)


if not hasattr(Template, "_reranker_data_collator_official"):
    Template._reranker_data_collator_official = Template._reranker_data_collator
if not hasattr(Template, "_reranker_encode_official"):
    Template._reranker_encode_official = Template._reranker_encode
Template._reranker_data_collator = _contrast_collator
Template._reranker_encode = _encode_with_source_types

if not hasattr(RerankerTrainer, "_create_optimizer_official"):
    RerankerTrainer._create_optimizer_official = RerankerTrainer.create_optimizer
    RerankerTrainer._save_official = RerankerTrainer._save
    RerankerTrainer._compute_loss_official = RerankerTrainer.compute_loss
RerankerTrainer.create_optimizer = _create_optimizer
RerankerTrainer._save = _save
RerankerTrainer.compute_loss = _compute_loss

loss_map["type_contrast_reranker"] = TypeContrastRerankerLoss
