"""Sample listwise negatives from a hard pool and a regular pool.

A negative is hard when its score is higher than the lowest positive in the
same query. Each positive still receives ``MAX_NEGATIVE_SAMPLES`` negatives.
``HARD_NEGATIVE_SAMPLES`` of those come from the hard pool. If that pool is
short, the rest of the quota is filled from regular negatives. If the regular
pool is short, the leftover quota is filled from the hard pool.
"""

from __future__ import annotations

import hashlib
import random
from typing import List, Sequence


def group_key(query: str, positives: Sequence[str], negatives: Sequence[str]) -> str:
    digest = hashlib.sha1()
    digest.update(query.encode("utf-8"))
    digest.update(b"\0POS\0")
    for text in positives:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    digest.update(b"\0NEG\0")
    for text in negatives:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def sample_negative_offsets(n_hard: int, n_easy: int, max_negative: int, hard_slots: int) -> List[int]:
    """Offsets into a negative list stored as hard negatives, then regular ones."""
    if max_negative <= 0 or n_hard + n_easy <= 0:
        return []
    hard_slots = max(0, min(int(hard_slots), int(max_negative)))
    n_hard_take = min(hard_slots, n_hard)
    n_easy_take = min(max_negative - n_hard_take, n_easy)
    short = max_negative - n_hard_take - n_easy_take
    if short > 0 and n_hard > n_hard_take:
        n_hard_take += min(short, n_hard - n_hard_take)
    elif short > 0 and n_easy > n_easy_take:
        n_easy_take += min(short, n_easy - n_easy_take)
    chosen = random.sample(range(n_hard), n_hard_take) if n_hard_take else []
    if n_easy_take:
        chosen.extend(random.sample(range(n_hard, n_hard + n_easy), n_easy_take))
    random.shuffle(chosen)
    return chosen
