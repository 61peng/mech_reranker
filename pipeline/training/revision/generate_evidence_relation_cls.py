#!/usr/bin/env python3
"""Binary samples: does this evidence's causal relation help the target relation?

Each train.jsonl evidence becomes one row. The evidence relation is looked up
from step1 pair_dataset.jsonl by retrieved_pair_id. Both relations are written
as ``[CAUSE] ... [EFFECT] ...``. The evidence link type is stored separately
as ``evidence_link``. An evidence is dropped when its DOI is a test-set query DOI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, Optional, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.build_prompt import build_doc_text  # noqa: E402


def normalize_doi(doi: Optional[str]) -> str:
    text = str(doi or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi.org/"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text.replace("/", "_")


def normalize_link(link: Optional[str]) -> str:
    text = " ".join(str(link or "").split()).replace("->", "→")
    text = text.replace(" → ", "→").replace("→", " → ")
    return " ".join(text.split())


def relation_text(cause: Any, effect: Any) -> str:
    cause = " ".join(str(cause or "").split())
    effect = " ".join(str(effect or "").split())
    if not cause or not effect:
        return ""
    return f"[CAUSE] {cause} [EFFECT] {effect}"


def load_test_dois(path: str) -> set:
    dois = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            doi = normalize_doi(json.loads(line).get("doi"))
            if doi:
                dois.add(doi)
    return dois


def load_pair_index(pair_root: str):
    by_id: Dict[str, Tuple[str, str]] = {}
    by_key: Dict[Tuple[str, Any, str], Tuple[str, str]] = {}
    ambiguous = set()
    n_rows = n_id_collision = 0
    for journal in sorted(os.listdir(pair_root)):
        path = os.path.join(pair_root, journal, "pair_dataset.jsonl")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                n_rows += 1
                relation = (row.get("cause_aspect") or "", row.get("effect_aspect") or "")
                pair_id = row.get("pair_id")
                if pair_id:
                    if pair_id in by_id and by_id[pair_id] != relation:
                        n_id_collision += 1
                    by_id[pair_id] = relation
                key = (
                    normalize_doi(row.get("doi")),
                    row.get("aspect_idx"),
                    normalize_link(row.get("link")),
                )
                if key in by_key and by_key[key] != relation:
                    ambiguous.add(key)
                else:
                    by_key[key] = relation
    for key in ambiguous:
        by_key.pop(key, None)
    return by_id, by_key, n_rows, n_id_collision


def lookup_relation(evidence: Dict[str, Any], by_id, by_key) -> Optional[Tuple[str, str]]:
    pair_id = evidence.get("retrieved_pair_id")
    if pair_id and pair_id in by_id:
        return by_id[pair_id]
    key = (
        normalize_doi(evidence.get("retrieved_doi")),
        evidence.get("retrieved_aspect_idx"),
        normalize_link(evidence.get("retrieved_link")),
    )
    if key[0] and key in by_key:
        return by_key[key]
    return None


def main():
    parser = argparse.ArgumentParser(description="Build binary evidence-relation classification rows.")
    parser.add_argument(
        "--train_jsonl",
        default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl",
    )
    parser.add_argument(
        "--test_jsonl",
        default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl",
    )
    parser.add_argument(
        "--pair_root",
        default="data/pipeline_output/retrieval/step1_pair_data",
    )
    parser.add_argument(
        "--output",
        default="data/pipeline_output/training/revision/evidence_relation_cls/train.jsonl",
    )
    args = parser.parse_args()

    test_dois = load_test_dois(args.test_jsonl)
    by_id, by_key, n_pairs, n_id_collision = load_pair_index(args.pair_root)
    print(f"Test query DOIs: {len(test_dois)}")
    print(f"Step1 pairs: {n_pairs}, indexed ids: {len(by_id)}, id collisions: {n_id_collision}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    dropped = Counter()
    n_queries = n_rows = n_pos = n_empty_link = 0
    with open(args.train_jsonl, encoding="utf-8") as src, open(args.output, "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            sample = json.loads(line)
            n_queries += 1
            target = relation_text(sample.get("cause_aspect"), sample.get("effect_aspect"))
            if not target:
                relation = by_id.get(sample.get("pair_id"))
                target = relation_text(*(relation or ("", "")))
            if not target:
                dropped["empty_target"] += len(sample.get("evidences") or [])
                continue
            for evidence in sample.get("evidences") or []:
                if not isinstance(evidence, dict):
                    dropped["bad_evidence"] += 1
                    continue
                statement = " ".join(build_doc_text(evidence).split())
                if not statement:
                    dropped["empty_text"] += 1
                    continue
                doi = normalize_doi(evidence.get("retrieved_doi"))
                if doi and doi in test_dois:
                    dropped["test_doi"] += 1
                    continue
                if not doi:
                    dropped["empty_doi"] += 1
                    continue
                relation = lookup_relation(evidence, by_id, by_key)
                evidence_relation = relation_text(*(relation or ("", "")))
                if not evidence_relation:
                    dropped["missing_relation"] += 1
                    continue
                label = bool(evidence.get("label", False))
                link = normalize_link(evidence.get("retrieved_link"))
                n_empty_link += int(not link)
                row = {
                    "pair_id": sample.get("pair_id"),
                    "evidence_id": evidence.get("evidence_id"),
                    "retrieved_pair_id": evidence.get("retrieved_pair_id"),
                    "retrieved_doi": evidence.get("retrieved_doi"),
                    "evidence_link": link,
                    "evidence_text": statement,
                    "evidence_relation": evidence_relation,
                    "target_relation": target,
                    "label": label,
                }
                dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_rows += 1
                n_pos += int(label)

    summary = {
        "train_jsonl": args.train_jsonl,
        "test_jsonl": args.test_jsonl,
        "pair_root": args.pair_root,
        "output": args.output,
        "num_queries": n_queries,
        "num_samples": n_rows,
        "num_positive": n_pos,
        "num_negative": n_rows - n_pos,
        "num_empty_link": n_empty_link,
        "test_query_dois": len(test_dois),
        "dropped": dict(dropped),
    }
    summary_path = os.path.splitext(args.output)[0] + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"Queries: {n_queries}")
    print(f"Samples: {n_rows}  positive: {n_pos}  negative: {n_rows - n_pos}")
    print(f"Empty evidence_link: {n_empty_link}")
    for reason, count in dropped.most_common():
        print(f"Dropped {reason}: {count}")
    print(f"Saved to: {args.output}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
