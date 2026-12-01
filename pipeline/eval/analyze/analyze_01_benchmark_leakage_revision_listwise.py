#!/usr/bin/env python3
"""Revision listwise train/test leakage (paper-level split).

Wrapper around analyze_01_benchmark_leakage.py with revision step7 defaults.

Writes: data/analysis/01_benchmark_leakage_revision_listwise/

Run (GPU / long job — not for login node):
  python -u pipeline/eval/analyze/analyze_01_benchmark_leakage_revision_listwise.py
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_TARGET = _REPO / "pipeline/eval/analyze/analyze_01_benchmark_leakage.py"

DEFAULTS = [
    "--train-selected",
    "data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl",
    "--test-selected",
    "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl",
    "--train-dataset",
    "data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl",
    "--test-dataset",
    "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl",
    "--output-dir",
    "data/analysis/01_benchmark_leakage_revision_listwise",
]


def main() -> None:
    # Keep any user argv overrides after our defaults by putting defaults first
    # only when the flag is absent.
    argv = sys.argv[1:]
    merged = list(DEFAULTS)
    # If user already passed flags, append theirs after (argparse last-wins for store).
    merged.extend(argv)
    sys.argv = [str(_TARGET), *merged]
    runpy.run_path(str(_TARGET), run_name="__main__")


if __name__ == "__main__":
    main()
