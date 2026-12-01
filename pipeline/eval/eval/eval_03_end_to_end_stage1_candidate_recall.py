#!/usr/bin/env python3
"""Stage-1 candidate recall (DER / RER) for MatMech-EvR.

Reproduces the first-stage recall table used in the paper revision:

  DER = Direct Evidence Retrieval
  RER = Relation-based Evidence Retrieval (retrieve relations, then fill evidences)

Gold positives are the union of ``label=True`` evidences across the listed gold
files. Identity is ``(retrieved_pair_id, type, whitespace-normalized text)``,
where text prefers ``statement`` and falls back to ``original_context``.

Default inputs match the four files used for the published numbers:

  gold / RER-Qwen : step7_relabel_dataset/revision/test.jsonl
  gold / DER-Qwen : step8_retrieval_baseline/final/test_top200.jsonl
  DER-BM25        : step8_bm25_retrieval/evidence_top200.jsonl
  RER-BM25        : step8_bm25_retrieval/relation_top200.jsonl

Outputs (under ``--out-dir``):

  gold_positives.jsonl   per-query positive set (for end-to-end reuse)
  gold_summary.json      gold coverage stats
  stage1_recall.json     micro/macro Recall@K + hit counts
  stage1_recall.csv/.md/.tex
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

EvidenceKey = Tuple[str, str, str]

DEFAULT_STEP7 = (
    _REPO / "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
)
DEFAULT_STEP8 = (
    _REPO / "data/pipeline_output/retrieval/step8_retrieval_baseline/final/test_top200.jsonl"
)
DEFAULT_BM25_EVIDENCE = (
    _REPO / "data/pipeline_output/retrieval/step8_bm25_retrieval/evidence_top200.jsonl"
)
DEFAULT_BM25_RELATION = (
    _REPO / "data/pipeline_output/retrieval/step8_bm25_retrieval/relation_top200.jsonl"
)
DEFAULT_OUT = _REPO / "data/analysis/03_end_to_end_stage1_recall"
DEFAULT_KS = (50, 100, 150, 200)


def norm_text(text) -> str:
    return " ".join(str(text or "").split())


def evidence_text(ev: dict) -> str:
    statement = ev.get("statement")
    if statement is not None and str(statement).strip():
        return str(statement)
    return str(ev.get("original_context") or "")


def evidence_key(ev: dict) -> Optional[EvidenceKey]:
    pair_id = ev.get("retrieved_pair_id") or ""
    etype = (ev.get("type") or "").lower()
    text = norm_text(evidence_text(ev))
    if not pair_id or not text:
        return None
    return (pair_id, etype, text)


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_positives(paths: Sequence[Path]) -> Dict[str, Set[EvidenceKey]]:
    gold: Dict[str, Set[EvidenceKey]] = defaultdict(set)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Gold file not found: {path}")
        for row in iter_jsonl(path):
            pair_id = row.get("pair_id") or ""
            for ev in row.get("evidences") or []:
                if ev.get("label") is not True:
                    continue
                key = evidence_key(ev)
                if key is not None:
                    gold[pair_id].add(key)
    return gold


def ranked_keys(evidences: Sequence[dict]) -> List[Optional[EvidenceKey]]:
    return [evidence_key(ev) for ev in evidences]


def load_ranked(path: Path) -> Dict[str, List[Optional[EvidenceKey]]]:
    out: Dict[str, List[Optional[EvidenceKey]]] = {}
    for row in iter_jsonl(path):
        out[row.get("pair_id") or ""] = ranked_keys(row.get("evidences") or [])
    return out


def recall_against_gold(
    retrieved_by_query: Dict[str, List[Optional[EvidenceKey]]],
    gold: Dict[str, Set[EvidenceKey]],
    ks: Sequence[int],
) -> dict:
    n_pos = 0
    hits = {k: 0 for k in ks}
    macro = {k: [] for k in ks}
    n_queries = 0
    for pair_id, gold_set in gold.items():
        if not gold_set:
            continue
        n_queries += 1
        n_pos += len(gold_set)
        ranked = retrieved_by_query.get(pair_id) or []
        for k in ks:
            top = {item for item in ranked[:k] if item is not None}
            hit = sum(1 for item in gold_set if item in top)
            hits[k] += hit
            macro[k].append(hit / len(gold_set))
    out = {
        "n_queries_with_gold": n_queries,
        "n_positive": n_pos,
    }
    for k in ks:
        out[f"recall_micro@{k}"] = (hits[k] / n_pos) if n_pos else None
        out[f"recall_macro@{k}"] = (
            sum(macro[k]) / len(macro[k]) if macro[k] else None
        )
        out[f"n_hit@{k}"] = hits[k]
    return out


def write_gold_positives(path: Path, gold: Dict[str, Set[EvidenceKey]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for pair_id in sorted(gold):
            positives = sorted(gold[pair_id])
            f.write(
                json.dumps(
                    {
                        "pair_id": pair_id,
                        "n_positive": len(positives),
                        "positives": [
                            {
                                "retrieved_pair_id": p,
                                "type": t,
                                "text": text,
                            }
                            for p, t, text in positives
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{100.0 * x:.2f}"


def write_tables(out_dir: Path, runs: List[dict], ks: Sequence[int]) -> None:
    csv_path = out_dir / "stage1_recall.csv"
    fields = [
        "family",
        "model",
        "path",
        "n_queries_with_gold",
        "n_positive",
        *[f"recall_macro@{k}" for k in ks],
        *[f"recall_micro@{k}" for k in ks],
        *[f"n_hit@{k}" for k in ks],
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in runs:
            w.writerow({k: row.get(k) for k in fields})

    md = [
        "# Stage-1 candidate recall (DER / RER)",
        "",
        "Macro-averaged Recall@K (%). Gold = union of `label=True` evidences.",
        "",
        "| Family | Model | "
        + " | ".join(f"R@{k}" for k in ks)
        + " |",
        "|---|---|"
        + "|".join(["---:" for _ in ks])
        + "|",
    ]
    for row in runs:
        md.append(
            "| {} | {} | {} |".format(
                row["family"],
                row["model"],
                " | ".join(pct(row[f"recall_macro@{k}"]) for k in ks),
            )
        )
    md.append("")
    (out_dir / "stage1_recall.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    tex = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{First-stage candidate recall on MatMech-EvR. "
        r"DER denotes Direct Evidence Retrieval, and RER denotes "
        r"Relation-based Evidence Retrieval. Results are macro-averaged "
        r"Recall@K (\%).}",
        r"\label{tab:stage1_recall}",
        r"\begin{tabular}{l" + "c" * len(ks) + "}",
        r"\toprule",
        r"Retrieval model & "
        + " & ".join(f"R@{k}" for k in ks)
        + r" \\",
        r"\midrule",
    ]
    last_family = None
    for row in runs:
        if last_family is not None and row["family"] != last_family:
            tex.append(r"\midrule")
        if row["family"] != last_family:
            tex.append(rf"\multicolumn{{{1 + len(ks)}}}{{c}}{{\textit{{{row['family']}}}}} \\")
        tex.append(
            row["model"]
            + " & "
            + " & ".join(pct(row[f"recall_macro@{k}"]) for k in ks)
            + r" \\"
        )
        last_family = row["family"]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (out_dir / "stage1_recall.tex").write_text("\n".join(tex), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gold",
        nargs="+",
        default=[str(DEFAULT_STEP7), str(DEFAULT_STEP8)],
        help="JSONL files whose label=True evidences form the gold union",
    )
    parser.add_argument("--rer-qwen", default=str(DEFAULT_STEP7))
    parser.add_argument("--der-qwen", default=str(DEFAULT_STEP8))
    parser.add_argument("--rer-bm25", default=str(DEFAULT_BM25_RELATION))
    parser.add_argument("--der-bm25", default=str(DEFAULT_BM25_EVIDENCE))
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_paths = [Path(p) for p in args.gold]
    gold = load_positives(gold_paths)
    n_pos = sum(len(v) for v in gold.values())
    write_gold_positives(out_dir / "gold_positives.jsonl", gold)

    gold_summary = {
        "definition": (
            "union of label=True evidences; identity is "
            "(retrieved_pair_id, type, whitespace-normalized statement|original_context)"
        ),
        "files": [str(p) for p in gold_paths],
        "n_queries": len(gold),
        "n_positive": n_pos,
        "gold_positives_path": str(out_dir / "gold_positives.jsonl"),
    }
    (out_dir / "gold_summary.json").write_text(
        json.dumps(gold_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    runs_spec = [
        ("DER", "BM25", Path(args.der_bm25)),
        ("DER", "Qwen3-Embedding-8B", Path(args.der_qwen)),
        ("RER", "BM25", Path(args.rer_bm25)),
        ("RER", "Qwen3-Embedding-8B", Path(args.rer_qwen)),
    ]
    # Paper table order: DER block then RER block; within each BM25 then Qwen.
    run_rows = []
    summary_runs = {}
    for family, model, path in runs_spec:
        if not path.is_file():
            raise FileNotFoundError(f"Retrieval file not found: {path}")
        ranked = load_ranked(path)
        block = recall_against_gold(ranked, gold, args.ks)
        row = {
            "family": family,
            "model": model,
            "path": str(path),
            **block,
        }
        run_rows.append(row)
        summary_runs[f"{family}_{model}"] = row
        print(
            f"[{family}] {model}: positives={block['n_positive']} "
            + " ".join(
                f"R@{k}={pct(block[f'recall_macro@{k}'])}" for k in args.ks
            )
        )

    payload = {
        "gold": gold_summary,
        "ks": list(args.ks),
        "runs": summary_runs,
    }
    (out_dir / "stage1_recall.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_tables(out_dir, run_rows, args.ks)
    print(f"Wrote gold + recall tables under {out_dir}")


if __name__ == "__main__":
    main()
