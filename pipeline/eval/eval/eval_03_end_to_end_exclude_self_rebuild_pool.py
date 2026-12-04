#!/usr/bin/env python3
"""03 end-to-end control: RER Top-200 with same pair_id (self) filtered out.

Rebuilds Relation-based Evidence Retrieval candidates by walking the ranked
relation list, **skipping** hits whose ``pair_id`` equals the query
``pair_id``, then taking up to ``--max-relations`` remaining relations and
aggregating / deduplicating evidences until ``--max-evidences`` (default 200).

This is intentionally *not* "delete self-pair evidences from an already
truncated top-200": the relation budget is refilled before evidence truncation
so the candidate pool size stays comparable.

Labels on the rebuilt pool are taken from the gold-positive union used in
``eval_03_end_to_end_stage1_candidate_recall.py`` (step7 + step8
``label=True``), excluding originally-True (same ``retrieved_pair_id`` as the
query). Any evidence not in that set is labeled False.

Heavy candidates / meta → ``--cand-dir``
  ``data/pipeline_output/rerank/revision/end2end/rer_qwen_exclude_self/``

Tables / gold → ``--analysis-dir``
  ``data/analysis/03_end_to_end_exclude_self/``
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

from pipeline.retrieval.step_5_indirect_candidates import (  # noqa: E402
    DEFAULT_PAIR_DATA_ROOT,
    DEFAULT_RETRIEVED_FILENAME,
    REPO_ROOT,
    build_output_item,
    extract_evidences_from_pair,
    group_selected_queries_by_journal,
    load_jsonl,
    load_retrieval_map_for_journal,
    normalize_link,
)

EvidenceKey = Tuple[str, str, str]

DEFAULT_SELECTED = (
    _REPO
    / "data/pipeline_output/retrieval/step4_selected_query/revision/selected_test_queries.jsonl"
)
DEFAULT_STEP7 = (
    _REPO / "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
)
DEFAULT_STEP8 = (
    _REPO / "data/pipeline_output/retrieval/step8_retrieval_baseline/final/test_top200.jsonl"
)
DEFAULT_CAND = (
    _REPO
    / "data/pipeline_output/rerank/revision/end2end/rer_qwen_exclude_self"
)
DEFAULT_ANALYSIS = _REPO / "data/analysis/03_end_to_end_exclude_self"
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


def load_gold_union(paths: Sequence[Path]) -> Dict[str, Set[EvidenceKey]]:
    gold: Dict[str, Set[EvidenceKey]] = defaultdict(set)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Gold file not found: {path}")
        for row in iter_jsonl(path):
            qid = row.get("pair_id") or ""
            for ev in row.get("evidences") or []:
                if ev.get("label") is not True:
                    continue
                key = evidence_key(ev)
                if key is not None:
                    gold[qid].add(key)
    return gold


def split_orig_vs_rest(
    gold: Dict[str, Set[EvidenceKey]],
) -> Tuple[Dict[str, Set[EvidenceKey]], Dict[str, Set[EvidenceKey]], int, int]:
    """Originally-True = retrieved_pair_id == query pair_id (Relation-linked)."""
    orig: Dict[str, Set[EvidenceKey]] = defaultdict(set)
    rest: Dict[str, Set[EvidenceKey]] = defaultdict(set)
    n_orig = n_rest = 0
    for qid, keys in gold.items():
        for key in keys:
            if key[0] == qid:
                orig[qid].add(key)
                n_orig += 1
            else:
                rest[qid].add(key)
                n_rest += 1
    return orig, rest, n_orig, n_rest


def fill_evidences_exclude_self(
    query: dict,
    retrieved_item: dict,
    *,
    max_relations: int,
    max_evidences: int,
    repo_root: str,
    positive_keys: Set[EvidenceKey],
) -> Tuple[List[dict], dict]:
    query_pair_id = query["pair_id"]
    all_evidences: List[dict] = []
    seen: Set[EvidenceKey] = set()
    evidence_id = 0
    n_skipped_self = 0
    n_relations_kept = 0
    n_raw_before_dedup = 0

    for hit in retrieved_item.get("top_k_results") or []:
        hit_pair_id = hit["pair_id"]
        if hit_pair_id == query_pair_id:
            n_skipped_self += 1
            continue
        if n_relations_kept >= max_relations:
            break

        hit_link = normalize_link(hit["link"])
        hit_aspect_idx = hit["aspect_idx"]
        hit_source_path = hit["source_path"]
        hit_rank = hit["rank"]
        hit_score = hit["score"]

        evs = extract_evidences_from_pair(
            source_path=hit_source_path,
            link=hit_link,
            aspect_idx=hit_aspect_idx,
            repo_root=repo_root,
        )
        n_relations_kept += 1
        added_from_rel = 0

        for ev in evs:
            n_raw_before_dedup += 1
            item = dict(ev)
            item["evidence_id"] = evidence_id
            item["retrieved_rank"] = hit_rank
            item["retrieved_score"] = hit_score
            item["retrieved_pair_id"] = hit_pair_id
            item["retrieved_doi"] = hit.get("doi")
            item["retrieved_link"] = hit_link
            item["retrieved_aspect_idx"] = hit_aspect_idx
            item["retrieved_source_path"] = hit_source_path

            key = evidence_key(item)
            if key is None or key in seen:
                continue
            seen.add(key)
            item["label"] = key in positive_keys
            all_evidences.append(item)
            evidence_id += 1
            added_from_rel += 1
            if len(all_evidences) >= max_evidences:
                break

        if added_from_rel == 0:
            # Empty relation still consumed a slot (matches "take N qualifying
            # relations" by pair_id identity, not by non-empty evidence).
            pass

        if len(all_evidences) >= max_evidences:
            break

    stats = {
        "n_skipped_self_relations": n_skipped_self,
        "n_relations_kept": n_relations_kept,
        "n_evidences": len(all_evidences),
        "n_raw_before_dedup": n_raw_before_dedup,
        "n_labeled_true": sum(1 for e in all_evidences if e.get("label") is True),
    }
    return all_evidences, stats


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


def pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{100.0 * x:.2f}"


def write_recall_tables(out_dir: Path, runs: List[dict], ks: Sequence[int]) -> None:
    fields = [
        "name",
        "path",
        "n_queries_with_gold",
        "n_positive",
        *[f"recall_macro@{k}" for k in ks],
        *[f"recall_micro@{k}" for k in ks],
        *[f"n_hit@{k}" for k in ks],
    ]
    with (out_dir / "stage1_recall.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in runs:
            w.writerow({k: row.get(k) for k in fields})

    md = [
        "# Stage-1 recall — RER exclude self-pair",
        "",
        "- **Row 1** (`RER_Qwen_exclude_self`): skip same `pair_id`; "
        "**gold excludes** originally-True.",
        "- **Row 2** (`RER_Qwen_original_top200`): original top200; "
        "**gold = full** DER∪RER 34,257 (same as `03_end_to_end_stage1_recall`).",
        "",
        "| Run | Gold | n_pos | "
        + " | ".join(f"R@{k}" for k in ks)
        + " |",
        "|---|---|---:|"
        + "|".join(["---:" for _ in ks])
        + "|",
    ]
    for row in runs:
        md.append(
            "| {} | {} | {} | {} |".format(
                row["name"],
                row.get("gold", ""),
                row["n_positive"],
                " | ".join(pct(row[f"recall_macro@{k}"]) for k in ks),
            )
        )
    md.append("")
    (out_dir / "stage1_recall.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selected", default=str(DEFAULT_SELECTED))
    p.add_argument("--step7", default=str(DEFAULT_STEP7))
    p.add_argument("--step8", default=str(DEFAULT_STEP8))
    p.add_argument(
        "--baseline-rer",
        default=str(DEFAULT_STEP7),
        help="Original RER top200 for side-by-side recall on the same gold",
    )
    p.add_argument("--pair-data-root", default=DEFAULT_PAIR_DATA_ROOT)
    p.add_argument("--retrieved-filename", default=DEFAULT_RETRIEVED_FILENAME)
    p.add_argument("--repo-root", default=REPO_ROOT)
    p.add_argument("--max-relations", type=int, default=100)
    p.add_argument("--max-evidences", type=int, default=200)
    p.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    p.add_argument(
        "--cand-dir",
        default=str(DEFAULT_CAND),
        help="Heavy candidate jsonl + meta (pipeline_output)",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Alias for --cand-dir (compat)",
    )
    p.add_argument(
        "--analysis-dir",
        default=str(DEFAULT_ANALYSIS),
        help="Gold + stage1 recall tables (data/analysis)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cand_dir = Path(args.out_dir or args.cand_dir)
    analysis_dir = Path(args.analysis_dir)
    cand_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    out_dir = cand_dir  # candidate / meta writers below

    selected_queries = load_jsonl(args.selected)
    grouped = group_selected_queries_by_journal(selected_queries)
    print(f"selected_queries = {len(selected_queries)} | journals = {len(grouped)}")

    gold_paths = [Path(args.step7), Path(args.step8)]
    gold_all = load_gold_union(gold_paths)
    gold_orig, gold_rest, n_orig, n_rest = split_orig_vs_rest(gold_all)
    gold_summary = {
        "definition": (
            "Union of label=True from step7+step8; control gold excludes "
            "originally-True evidences where retrieved_pair_id == query pair_id. "
            "Identity: (retrieved_pair_id, type, whitespace-normalized "
            "statement|original_context)."
        ),
        "files": [str(p) for p in gold_paths],
        "n_queries": len(gold_all),
        "n_positive_all": n_orig + n_rest,
        "n_positive_originally_true": n_orig,
        "n_positive_exclude_self": n_rest,
        "n_queries_with_exclude_self_gold": sum(1 for v in gold_rest.values() if v),
    }
    (analysis_dir / "gold_exclude_self_summary.json").write_text(
        json.dumps(gold_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"gold all={n_orig + n_rest} | originally_true={n_orig} | "
        f"exclude_self_gold={n_rest}"
    )

    # Phase 1: load retrieval maps
    print("\n=== Loading retrieval maps ===")
    journal_retrieval = {}
    name_width = max((len(j) for j in grouped), default=10)
    for journal, queries in grouped.items():
        target_pair_ids = [x["pair_id"] for x in queries]
        retrieval_map, status = load_retrieval_map_for_journal(
            journal,
            target_pair_ids,
            args.pair_data_root,
            args.retrieved_filename,
        )
        journal_retrieval[journal] = retrieval_map
        print(f"  {journal:<{name_width}}  {status}", flush=True)

    # Phase 2: rebuild pools
    print("\n=== Building exclude-self RER top200 ===")
    out_jsonl = out_dir / "rer_qwen_exclude_self_top200.jsonl"
    ranked: Dict[str, List[Optional[EvidenceKey]]] = {}
    per_query_stats = []
    missing_retrieval = 0
    short_pool = 0

    with out_jsonl.open("w", encoding="utf-8") as fout:
        processed = 0
        for journal, queries in grouped.items():
            retrieval_map = journal_retrieval[journal]
            for query in queries:
                qid = query["pair_id"]
                retrieved_item = retrieval_map.get(qid)
                pos_keys = gold_rest.get(qid, set())

                if retrieved_item is None:
                    missing_retrieval += 1
                    evidences, stats = [], {
                        "n_skipped_self_relations": 0,
                        "n_relations_kept": 0,
                        "n_evidences": 0,
                        "n_raw_before_dedup": 0,
                        "n_labeled_true": 0,
                    }
                else:
                    evidences, stats = fill_evidences_exclude_self(
                        query,
                        retrieved_item,
                        max_relations=args.max_relations,
                        max_evidences=args.max_evidences,
                        repo_root=args.repo_root,
                        positive_keys=pos_keys,
                    )

                if stats["n_evidences"] < args.max_evidences:
                    short_pool += 1

                output_item = build_output_item(query, evidences)
                fout.write(json.dumps(output_item, ensure_ascii=False) + "\n")
                ranked[qid] = [evidence_key(ev) for ev in evidences]
                per_query_stats.append({"pair_id": qid, "journal": journal, **stats})

                processed += 1
                if processed % 100 == 0:
                    print(
                        f"processed {processed}/{len(selected_queries)} | "
                        f"missing_retrieval={missing_retrieval} | "
                        f"short_pool={short_pool}",
                        flush=True,
                    )
            del journal_retrieval[journal]

    meta = {
        "selected": args.selected,
        "retrieved_filename": args.retrieved_filename,
        "max_relations": args.max_relations,
        "max_evidences": args.max_evidences,
        "rule": (
            "Iterate retrieved relations in rank order; skip hit.pair_id == "
            "query.pair_id; keep up to max_relations remaining relations; "
            "aggregate evidences with dedup by "
            "(retrieved_pair_id, type, norm text); truncate to max_evidences. "
            "label=True iff evidence key is in gold excluding originally-True."
        ),
        "n_queries": len(selected_queries),
        "missing_retrieval": missing_retrieval,
        "n_short_pool": short_pool,
        "mean_evidences": (
            sum(s["n_evidences"] for s in per_query_stats) / len(per_query_stats)
            if per_query_stats
            else 0.0
        ),
        "mean_relations_kept": (
            sum(s["n_relations_kept"] for s in per_query_stats) / len(per_query_stats)
            if per_query_stats
            else 0.0
        ),
        "mean_skipped_self_relations": (
            sum(s["n_skipped_self_relations"] for s in per_query_stats)
            / len(per_query_stats)
            if per_query_stats
            else 0.0
        ),
        "output": str(out_jsonl),
        "gold": gold_summary,
    }
    (out_dir / "rer_qwen_exclude_self_top200_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "rer_qwen_exclude_self_top200_per_query.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in per_query_stats),
        encoding="utf-8",
    )
    print(f"\nWrote {out_jsonl}")
    print(
        f"missing_retrieval={missing_retrieval} short_pool={short_pool} "
        f"mean_ev={meta['mean_evidences']:.2f} "
        f"mean_rels={meta['mean_relations_kept']:.2f}"
    )

    # Phase 3: asymmetric gold
    #   row1 exclude-self pool  -> gold WITHOUT originally-True
    #   row2 original top200    -> full DER∪RER gold (03 stage1 recall, 34257)
    print("\n=== Stage-1 recall ===")
    runs = []
    control_block = recall_against_gold(ranked, gold_rest, args.ks)
    runs.append(
        {
            "name": "RER_Qwen_exclude_self",
            "path": str(out_jsonl),
            "gold": "exclude_originally_true_same_pair_id",
            **control_block,
        }
    )
    print(
        f"[control / exclude-self gold] positives={control_block['n_positive']} "
        + " ".join(
            f"R@{k}={pct(control_block[f'recall_macro@{k}'])}" for k in args.ks
        )
    )

    baseline_path = Path(args.baseline_rer)
    baseline_ranked: Dict[str, List[Optional[EvidenceKey]]] = {}
    if baseline_path.is_file():
        for row in iter_jsonl(baseline_path):
            baseline_ranked[row.get("pair_id") or ""] = [
                evidence_key(ev) for ev in (row.get("evidences") or [])
            ]
        base_block = recall_against_gold(baseline_ranked, gold_all, args.ks)
        runs.append(
            {
                "name": "RER_Qwen_original_top200",
                "path": str(baseline_path),
                "gold": "full_DER_union_RER_34257",
                **base_block,
            }
        )
        print(
            f"[baseline / full gold] positives={base_block['n_positive']} "
            + " ".join(
                f"R@{k}={pct(base_block[f'recall_macro@{k}'])}" for k in args.ks
            )
        )

    write_recall_tables(analysis_dir, runs, args.ks)
    gold_summary_out = {
        "row1_RER_Qwen_exclude_self": {
            "definition": (
                "Full DER∪RER positives minus originally-True "
                "(retrieved_pair_id == query pair_id)"
            ),
            "n_positive": n_rest,
            "n_positive_removed_originally_true": n_orig,
            "n_queries_with_gold": control_block["n_queries_with_gold"],
        },
        "row2_RER_Qwen_original_top200": {
            "definition": (
                "Same as 03_end_to_end_stage1_recall: DER∪RER label=True union"
            ),
            "n_positive": n_orig + n_rest,
            "n_queries_with_gold": len(gold_all),
            "files": [str(p) for p in gold_paths],
        },
    }
    (analysis_dir / "gold_summary.json").write_text(
        json.dumps(gold_summary_out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    payload = {
        "gold": gold_summary_out,
        "ks": list(args.ks),
        "runs": {r["name"]: r for r in runs},
        "rebuild_meta": meta,
    }
    (analysis_dir / "stage1_recall.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote recall tables under {analysis_dir}")
    print(f"Wrote candidates under {cand_dir}")


if __name__ == "__main__":
    main()
