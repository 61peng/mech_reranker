"""Listwise training that mixes hard negatives with regular negatives.

Register this file alone:

    --external_plugins pipeline/training/revision/listwise_hardneg.py
    --loss_type listwise_reranker

It keeps the official listwise loss. For rows in the hard-negative index, each
sampled positive gets ``HARD_NEGATIVE_SAMPLES`` negatives from the hard prefix
and the rest from the regular pool, capped by ``MAX_NEGATIVE_SAMPLES``. The
test-set ranking eval from ``listwise_rank_eval.py`` is included.
"""

from __future__ import annotations

import json
import os
import random
import sys

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pipeline.training.revision.listwise_hardneg_sampling import (  # noqa: E402
    group_key,
    sample_negative_offsets,
)
from swift.template.base import Template  # noqa: E402
from swift.trainers.reranker_trainer import RerankerTrainer  # noqa: E402
from utils.query_rank_eval import evaluation_loop  # noqa: E402

_INDEX = None
_INDEX_LOADED = False
_LOGGED = False


def _index():
    global _INDEX, _INDEX_LOADED
    if _INDEX_LOADED:
        return _INDEX
    path = os.environ.get(
        "LISTWISE_HARDNEG_INDEX",
        "data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_index.json",
    )
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            _INDEX = {key: int(value) for key, value in json.load(handle).items()}
        print(f"[hard-neg] loaded {len(_INDEX)} queries from {path}", flush=True)
    else:
        _INDEX = {}
        print(f"[hard-neg] index not found: {path}", flush=True)
    _INDEX_LOADED = True
    return _INDEX


def _user_text(inputs) -> str:
    for message in inputs.chosen.messages or []:
        if message.get("role") == "user":
            return message.get("content") or ""
    return ""


def _assistant_text(item) -> str:
    for message in reversed(item.messages or []):
        if message.get("role") == "assistant":
            return message.get("content") or ""
    return ""


def _encode_with_hard_mask(self, inputs):
    query = _user_text(inputs)
    positives = [_assistant_text(item) for item in inputs.positive]
    negatives = [_assistant_text(item) for item in inputs.negative]
    encoded = Template._reranker_encode_listwise_hardneg_original(self, inputs)
    if not self.is_training or not isinstance(encoded, dict):
        return encoded
    n_hard = _index().get(group_key(query, positives, negatives))
    labels = encoded.get("labels") or []
    if n_hard is None or n_hard > len(negatives) or len(labels) != len(positives) + len(negatives):
        return encoded
    encoded["is_hard"] = [0] * len(positives) + [1] * n_hard + [0] * (len(negatives) - n_hard)
    return encoded


def _take(row, index):
    picked = {}
    for key, value in row.items():
        if isinstance(value, list) and index < len(value) and value[index] is not None:
            picked[key] = value[index]
    return picked


def _positive_count(labels) -> int:
    count = 0
    for label in labels:
        if int(label) != 1:
            break
        count += 1
    return count


def _mixed_collator(self, batch, *, padding_to=None):
    global _LOGGED
    max_positive_samples = int(os.environ.get("MAX_POSITIVE_SAMPLES", "7"))
    max_negative_samples = int(os.environ.get("MAX_NEGATIVE_SAMPLES", "10"))
    hard_slots = int(os.environ.get("HARD_NEGATIVE_SAMPLES", "5"))
    if not _LOGGED:
        print(
            f"[hard-neg] each positive samples {hard_slots} hard + "
            f"{max(0, max_negative_samples - hard_slots)} regular negatives, "
            f"up to {max_negative_samples}",
            flush=True,
        )
        _LOGGED = True

    labels_list = []
    new_batch = []
    for row in batch:
        labels = row.pop("labels", None) or []
        is_hard = row.pop("is_hard", None) or []
        positive_num = _positive_count(labels)
        negative_num = len(labels) - positive_num
        if positive_num <= 0 or negative_num <= 0:
            continue
        n_hard = sum(int(flag) for flag in is_hard[positive_num:positive_num + negative_num])
        n_easy = negative_num - n_hard
        max_positive = min(positive_num, max_positive_samples)
        for positive_index in random.sample(range(positive_num), max_positive):
            new_batch.append(_take(row, positive_index))
            labels_list.append(1)
            for negative_offset in sample_negative_offsets(n_hard, n_easy, max_negative_samples, hard_slots):
                new_batch.append(_take(row, positive_num + negative_offset))
                labels_list.append(0)
    result = self._data_collator(new_batch, padding_to=padding_to)
    result["num_samples"] = len(new_batch)
    if labels_list:
        result["labels"] = torch.tensor(labels_list, dtype=torch.long)
    return result


def _collator(self, batch, *, padding_to=None):
    if self.is_training and batch and isinstance(batch[0], dict) and "is_hard" in batch[0]:
        return _mixed_collator(self, batch, padding_to=padding_to)
    return Template._reranker_data_collator_listwise_hardneg_original(self, batch, padding_to=padding_to)


if not hasattr(Template, "_reranker_encode_listwise_hardneg_original"):
    Template._reranker_encode_listwise_hardneg_original = Template._reranker_encode
Template._reranker_encode = _encode_with_hard_mask

if not hasattr(Template, "_reranker_data_collator_listwise_hardneg_original"):
    Template._reranker_data_collator_listwise_hardneg_original = Template._reranker_data_collator
Template._reranker_data_collator = _collator

if not hasattr(RerankerTrainer, "_query_rank_eval_original"):
    RerankerTrainer._query_rank_eval_original = RerankerTrainer.evaluation_loop
RerankerTrainer.evaluation_loop = evaluation_loop
