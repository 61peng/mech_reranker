#!/usr/bin/env python3
"""Build rerank-ready JSONL for the four stage-1 candidate pools.

Joins each retrieval list with the stage-1 gold union so that:
  - every evidence has ``evidence_id`` / ``label``
  - every query has ``cause_aspect`` / ``effect_aspect`` (for build_query_text)

Outputs under ``--out-dir``:

  rer_qwen_test.jsonl   (step7 RER + Qwen3-Embedding-8B)
  der_qwen_test.jsonl   (step8 DER + Qwen3-Embedding-8B)
  rer_bm25_test.jsonl
  der_bm25_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))
from eval_03_end_to_end_stage1_candidate_recall import (  # noqa: E402
    DEFAULT_BM25_EVIDENCE,
    DEFAULT_BM25_RELATION,
    DEFAULT_STEP7,
    DEFAULT_STEP8,
    evidence_key,
    iter_jsonl,
    load_positives,
)

EvidenceKey = Tuple[str, str, str]
_CAUSE_EFFECT_RE = re.compile(
    r"^\[CAUSE\]\s*(.*?)\s*\[EFFECT\]\s*(.*)\s*$",
    re.DOTALL | re.IGNORECASE,
)

DEFAULT_OUT = _REPO / "data/pipeline_output/rerank/revision/end2end_inputs"


def parse_cause_effect(row: dict) -> tuple[str, str]:
    cause = row.get("cause_aspect")
    effect = row.get("effect_aspect")
    if cause is not None and str(cause).strip() and effect is not None and str(effect).strip():
        return str(cause).strip(), str(effect).strip()
    pair_text = str(row.get("pair_text") or "")
    m = _CAUSE_EFFECT_RE.match(pair_text)
    if not m:
        raise ValueError(f"Cannot parse cause/effect for pair_id={row.get('pair_id')}")
    return m.group(1).strip(), m.group(2).strip()


def convert_row(row: dict, gold: Set[EvidenceKey], source: str) -> dict:
    cause, effect = parse_cause_effect(row)
    evidences = []
    for i, ev in enumerate(row.get("evidences") or []):
        key = evidence_key(ev)
        item = dict(ev)
        if "evidence_id" not in item or item.get("evidence_id") is None:
            item["evidence_id"] = i
        item["label"] = bool(key is not None and key in gold)
        evidences.append(item)
    return {
        "pair_id": row["pair_id"],
        "doi": row.get("doi"),
        "journal": row.get("journal"),
        "link": row.get("link"),
        "aspect_idx": row.get("aspect_idx"),
        "cause_aspect": cause,
        "effect_aspect": effect,
        "pair_text": row.get("pair_text"),
        "num_evidences": len(evidences),
        "stage1_source": source,
        "evidences": evidences,
    }


def write_converted(src: Path, dst: Path, gold_by_q: Dict[str, Set[EvidenceKey]], source: str) -> None:
    n = 0
    n_pos = 0
    with dst.open("w", encoding="utf-8") as fout:
        for row in iter_jsonl(src):
            pair_id = row["pair_id"]
            out = convert_row(row, gold_by_q.get(pair_id, set()), source)
            n_pos += sum(1 for ev in out["evidences"] if ev["label"])
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            n += 1
    print(f"[{source}] wrote {dst} n={n} labeled_pos_in_pool={n_pos}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", nargs="+", default=[str(DEFAULT_STEP7), str(DEFAULT_STEP8)])
    parser.add_argument("--rer-qwen", default=str(DEFAULT_STEP7))
    parser.add_argument("--der-qwen", default=str(DEFAULT_STEP8))
    parser.add_argument("--rer-bm25", default=str(DEFAULT_BM25_RELATION))
    parser.add_argument("--der-bm25", default=str(DEFAULT_BM25_EVIDENCE))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gold = load_positives([Path(p) for p in args.gold])
    print(f"gold queries={len(gold)} positives={sum(len(v) for v in gold.values())}")

    specs = [
        ("rer_qwen", Path(args.rer_qwen), out_dir / "rer_qwen_test.jsonl"),
        ("der_qwen", Path(args.der_qwen), out_dir / "der_qwen_test.jsonl"),
        ("rer_bm25", Path(args.rer_bm25), out_dir / "rer_bm25_test.jsonl"),
        ("der_bm25", Path(args.der_bm25), out_dir / "der_bm25_test.jsonl"),
    ]
    for source, src, dst in specs:
        if not src.is_file():
            raise FileNotFoundError(src)
        write_converted(src, dst, gold, source)


if __name__ == "__main__":
    main()
