"""Query-level test eval for official listwise training.

Register with ``--external_plugins pipeline/training/revision/listwise_rank_eval.py``
and ``--loss_type listwise_reranker``. Load this file alone. It does not replace
the listwise collator or the listwise loss.

``--val_dataset`` is one query per line, the same schema as swift's
``val_dataset.jsonl``, and it must carry ``pair_id``. Each eval step scores
every positive and negative in the row, logs the ``eval_rerank.py`` metrics,
and writes one score file per checkpoint. Swift's own eval still samples
``MAX_POSITIVE_SAMPLES`` and ``MAX_NEGATIVE_SAMPLES``, so this loop does not
use that sample.
"""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from swift.trainers.reranker_trainer import RerankerTrainer  # noqa: E402
from utils.query_rank_eval import evaluation_loop  # noqa: E402

if not hasattr(RerankerTrainer, "_query_rank_eval_original"):
    RerankerTrainer._query_rank_eval_original = RerankerTrainer.evaluation_loop
RerankerTrainer.evaluation_loop = evaluation_loop
