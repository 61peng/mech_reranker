#!/usr/bin/env python3
"""Cross-journal rerank evaluation (reviewer Q1 leakage/split control).

Uses the **original draft** gate models / test set (**no step7 relabel**).
Distinct from leave-one-out / OOD generalization (section 04).

Compute ranking metrics per journal, then aggregate into in-domain
(train_journals) vs out-of-domain (held_out_journals) using the journal-level
split meta file.

Example:
  .venv/bin/python -u pipeline/eval/eval/eval_01_benchmark_cross_journal.py \\
    --pred data/pipeline_output/rerank/revision/reviewer1/test_Qwen3-Reranker-0.6B_journal_level_query_link_classifier_gate_best.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_META = (
    ROOT
    / "data/pipeline_output/retrieval/step4_selected_query"
    / "selected_train_queries_journal_level_meta.json"
)
DEFAULT_TEST_SELECTED = (
    ROOT
    / "data/pipeline_output/retrieval/step4_selected_query/draft"
    / "selected_test_queries.jsonl"
)
DEFAULT_PRED = (
    ROOT
    / "data/pipeline_output/rerank/revision/reviewer1"
    / "test_Qwen3-Reranker-8B_journal_level_query_link_classifier_gate_best.jsonl"
)

K_LIST = [1, 5, 10, 20, 100]
NDCG_KS = [10, 20]
PRINT_ORDER = [
    "Hit@1",
    "Hit@5",
    "Hit@10",
    "Hit@20",
    "P@1",
    "P@5",
    "P@10",
    "P@20",
    "Recall@5",
    "Recall@10",
    "Recall@20",
    "Recall@100",
    "MRR",
    "MAP",
    "R-Precision",
    "nDCG@10",
    "nDCG@20",
]


def key3(pid: str) -> str:
    parts = str(pid).split("__")
    return "__".join(parts[:3]) if len(parts) >= 3 else str(pid)


def bare_doi(doi: str) -> str:
    """Drop a leading ``10.xxxx_`` / ``10.xxxx/`` publisher prefix."""
    d = (doi or "").strip()
    if d.startswith("10.") and "_" in d:
        return d.split("_", 1)[1]
    if d.startswith("10.") and "/" in d:
        return d.split("/", 1)[1].replace("/", "_")
    return d


def bare_key3(pid: str) -> str:
    parts = str(pid).split("__")
    if not parts:
        return ""
    head = bare_doi(parts[0])
    if len(parts) >= 3:
        return "__".join([head, parts[1], parts[2]])
    return head


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_pair_id_to_journal(
    test_selected: Path,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return (exact map, bare-doi map).

    The bare map indexes ``<doi-without-10.xxxx>_ _<link>__<idx>`` so a pred
    pair_id that dropped the publisher prefix still resolves to a journal.
    Ambiguous bare keys (two journals) are omitted.
    """
    pid2j: Dict[str, str] = {}
    bare2j: Dict[str, str] = {}
    bare_conflict: set = set()
    with test_selected.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = row["pair_id"]
            journal = row.get("journal")
            if not journal:
                continue
            pid2j[pid] = journal
            pid2j[key3(pid)] = journal
            bk = bare_key3(pid)
            prev = bare2j.get(bk)
            if prev is None:
                bare2j[bk] = journal
            elif prev != journal:
                bare_conflict.add(bk)
    for bk in bare_conflict:
        bare2j.pop(bk, None)
    if bare_conflict:
        print(f"Dropped {len(bare_conflict)} ambiguous bare pair-id keys")
    return pid2j, bare2j


def resolve_journal(
    pair_id: str,
    pid2j: Dict[str, str],
    bare2j: Dict[str, str],
) -> Tuple[Optional[str], bool]:
    """Return (journal, prefix_recovered).

    prefix_recovered is true when the exact pair_id missed and the match
    used the DOI with its publisher prefix stripped or filled in.
    """
    journal = pid2j.get(pair_id) or pid2j.get(key3(pair_id))
    if journal:
        return journal, False
    journal = bare2j.get(bare_key3(pair_id))
    if journal:
        return journal, True
    return None, False


def score_of(res: Dict[str, Any]) -> float:
    return float(res.get("final_score", res.get("score_lora", res.get("score", 0.0))))


def metrics_for_labels(labels: Sequence[int]) -> Optional[Dict[str, float]]:
    total_true = sum(labels)
    if total_true == 0:
        return None

    out: Dict[str, float] = {}
    for k in K_LIST:
        top_k = labels[:k]
        true_in_top_k = sum(top_k)
        out[f"P@{k}"] = true_in_top_k / k
        out[f"Recall@{k}"] = true_in_top_k / total_true
        out[f"Hit@{k}"] = 1.0 if true_in_top_k > 0 else 0.0

    try:
        out["MRR"] = 1.0 / (labels.index(1) + 1)
    except ValueError:
        out["MRR"] = 0.0

    avg_precision = 0.0
    true_hits = 0
    for i, lab in enumerate(labels):
        if lab == 1:
            true_hits += 1
            avg_precision += true_hits / (i + 1)
    out["MAP"] = avg_precision / total_true
    out["R-Precision"] = sum(labels[:total_true]) / total_true

    for k_ndcg in NDCG_KS:
        top_k = labels[:k_ndcg]
        dcg = sum(1.0 / math.log2(i + 2) for i, lab in enumerate(top_k) if lab == 1)
        ideal = sorted(labels, reverse=True)[:k_ndcg]
        idcg = sum(1.0 / math.log2(i + 2) for i, lab in enumerate(ideal) if lab == 1)
        out[f"nDCG@{k_ndcg}"] = (dcg / idcg) if idcg > 0 else 0.0
    return out


def average_metrics(
    per_query: Sequence[Dict[str, float]],
) -> Tuple[Dict[str, float], int]:
    n = len(per_query)
    if n == 0:
        return {}, 0
    sums: Dict[str, float] = defaultdict(float)
    for m in per_query:
        for k, v in m.items():
            sums[k] += v
    return {k: v / n for k, v in sums.items()}, n


def domain_of(journal: str, train_journals: set, held_out_journals: set) -> str:
    if journal in train_journals:
        return "in_domain"
    if journal in held_out_journals:
        return "out_of_domain"
    return "other"


def print_block(title: str, metrics: Dict[str, float], n: int) -> None:
    print(f"\n{title}  (n={n})")
    print("-" * 40)
    if n == 0:
        print("(no queries)")
        return
    print(f"{'Metric':<15} | {'Score':<10}")
    print("-" * 40)
    for name in PRINT_ORDER:
        if name in metrics:
            print(f"{name:<15} | {metrics[name] * 100:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-journal rerank evaluation")
    parser.add_argument("--pred", type=Path, default=DEFAULT_PRED, help="Rerank jsonl")
    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META,
        help="Journal-level split meta (train_journals / held_out_journals)",
    )
    parser.add_argument(
        "--test-selected",
        type=Path,
        default=DEFAULT_TEST_SELECTED,
        help="Selected test queries jsonl (provides journal per pair_id)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/analysis/01_benchmark_cross_journal",
        help="Root dir for outputs; each run writes under <output-dir>/<run-name>/",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Subfolder / file prefix for this model (default: pred jsonl stem)",
    )
    args = parser.parse_args()

    if not args.pred.is_file():
        raise FileNotFoundError(args.pred)
    if not args.meta.is_file():
        raise FileNotFoundError(args.meta)
    if not args.test_selected.is_file():
        raise FileNotFoundError(args.test_selected)

    meta = load_json(args.meta)
    train_journals = list(meta["train_journals"])
    held_out_journals = list(meta["held_out_journals"])
    train_set = set(train_journals)
    held_set = set(held_out_journals)

    pid2j, bare2j = load_pair_id_to_journal(args.test_selected)

    # journal / domain -> list of per-query metric dicts
    by_journal: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    by_domain: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    all_metrics: List[Dict[str, float]] = []
    n_skip_no_pos = 0
    n_missing_journal = 0
    n_prefix_recovered = 0

    with args.pred.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            pair_id = data["pair_id"]
            journal, prefix_recovered = resolve_journal(pair_id, pid2j, bare2j)
            if journal is None:
                n_missing_journal += 1
                continue
            if prefix_recovered:
                n_prefix_recovered += 1

            results = sorted(data["results"], key=score_of, reverse=True)
            labels = [1 if res.get("label") else 0 for res in results]
            qm = metrics_for_labels(labels)
            if qm is None:
                n_skip_no_pos += 1
                continue

            by_journal[journal].append(qm)
            by_domain[domain_of(journal, train_set, held_set)].append(qm)
            all_metrics.append(qm)

    # ---- aggregates ----
    overall, n_overall = average_metrics(all_metrics)
    in_dom, n_in = average_metrics(by_domain.get("in_domain", []))
    out_dom, n_out = average_metrics(by_domain.get("out_of_domain", []))
    other, n_other = average_metrics(by_domain.get("other", []))

    per_journal: Dict[str, Any] = {}
    # report train journals first, then held-out, then any leftover
    ordered_journals = (
        [j for j in train_journals if j in by_journal]
        + [j for j in held_out_journals if j in by_journal]
        + sorted(j for j in by_journal if j not in train_set | held_set)
    )
    for journal in ordered_journals:
        m, n = average_metrics(by_journal[journal])
        per_journal[journal] = {
            "domain": domain_of(journal, train_set, held_set),
            "n_queries": n,
            "metrics": m,
        }

    summary = {
        "meta": {
            "pred": str(args.pred),
            "journal_meta": str(args.meta),
            "test_selected": str(args.test_selected),
            "train_journals": train_journals,
            "held_out_journals": held_out_journals,
            "n_skip_no_positive": n_skip_no_pos,
            "n_missing_journal": n_missing_journal,
            "n_prefix_recovered": n_prefix_recovered,
        },
        "overall": {"n_queries": n_overall, "metrics": overall},
        "in_domain": {
            "journals": train_journals,
            "n_queries": n_in,
            "metrics": in_dom,
        },
        "out_of_domain": {
            "journals": held_out_journals,
            "n_queries": n_out,
            "metrics": out_dom,
        },
        "other": {"n_queries": n_other, "metrics": other},
        "per_journal": per_journal,
    }

    # ---- stdout ----
    print(f"Pred: {args.pred}")
    print(f"Meta: {args.meta}")
    print(
        f"Evaluated {n_overall} queries "
        f"(skip_no_pos={n_skip_no_pos}, missing_journal={n_missing_journal}, "
        f"prefix_recovered={n_prefix_recovered})"
    )
    print_block("OVERALL", overall, n_overall)
    print_block("IN-DOMAIN (train_journals)", in_dom, n_in)
    print_block("OUT-OF-DOMAIN (held_out_journals)", out_dom, n_out)
    if n_other:
        print_block("OTHER", other, n_other)

    print("\n" + "=" * 60)
    print("PER-JOURNAL")
    print("=" * 60)
    for journal in ordered_journals:
        info = per_journal[journal]
        tag = {
            "in_domain": "in",
            "out_of_domain": "out",
            "other": "other",
        }[info["domain"]]
        print_block(f"[{tag}] {journal}", info["metrics"], info["n_queries"])

    # ---- write outputs (one subdir per model / run) ----
    run_name = (args.run_name or args.pred.stem).strip()
    if not run_name:
        raise ValueError("--run-name resolved to empty string")
    out_dir: Path = args.output_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary["meta"]["run_name"] = run_name
    summary["meta"]["output_dir"] = str(out_dir)

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    md: List[str] = []
    md.append(f"# Cross-journal evaluation — `{run_name}`\n")
    md.append(f"- Run name: `{run_name}`")
    md.append(f"- Pred: `{args.pred}`")
    md.append(f"- Meta: `{args.meta}`")
    md.append(f"- Test selected: `{args.test_selected}`")
    md.append(f"- Evaluated queries: **{n_overall}**")
    md.append(f"- Skip (no positive): {n_skip_no_pos}")
    md.append(f"- Missing journal: {n_missing_journal}")
    md.append(f"- DOI prefix recovered: {n_prefix_recovered}\n")

    def md_table(title: str, metrics: Dict[str, float], n: int) -> None:
        md.append(f"## {title}\n")
        md.append(f"n_queries = {n}\n")
        if n == 0:
            md.append("_no queries_\n")
            return
        md.append("| metric | score (%) |")
        md.append("| --- | ---: |")
        for name in PRINT_ORDER:
            if name in metrics:
                md.append(f"| {name} | {metrics[name] * 100:.2f} |")
        md.append("")

    md_table("Overall", overall, n_overall)
    md_table("In-domain (`train_journals`)", in_dom, n_in)
    md_table("Out-of-domain (`held_out_journals`)", out_dom, n_out)

    md.append("## Per journal\n")
    md.append("| journal | domain | n | Hit@1 | Recall@10 | MRR | nDCG@10 |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for journal in ordered_journals:
        info = per_journal[journal]
        m = info["metrics"]
        md.append(
            f"| {journal} | {info['domain']} | {info['n_queries']} | "
            f"{m.get('Hit@1', 0) * 100:.2f} | "
            f"{m.get('Recall@10', 0) * 100:.2f} | "
            f"{m.get('MRR', 0) * 100:.2f} | "
            f"{m.get('nDCG@10', 0) * 100:.2f} |"
        )
    md.append("")

    with (out_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"\nWrote {out_dir / 'summary.json'}")
    print(f"Wrote {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
