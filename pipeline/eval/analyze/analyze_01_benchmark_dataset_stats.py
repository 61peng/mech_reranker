#!/usr/bin/env python3
"""
Dataset statistics for reviewer response (test split).

Reports:
  - evidence length (Qwen3-Reranker-8B tokenizer token counts)
  - #evidence items per causal relation (query)
  - PSPP link distribution
  - journal distribution
  - material subdomain distribution (doi -> category.json)

Example:
  python -u pipeline/eval/analyze/analyze_01_benchmark_dataset_stats.py \\
    --input data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl \\
    --test-category-json data/pipeline_output/retrieval/revision/categories/test_category.json \\
    --output-dir data/analysis/01_benchmark_dataset_stats/test_step7
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


TARGET_TYPES = [
    "Composite Material",
    "Polymer",
    "Nanomaterial",
    "Coatings and Thin Films",
    "Ceramic",
    "Metals and Alloys",
    "Biomaterial",
]


def percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def summarize_numeric(values: List[int | float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0}
    s = sorted(float(x) for x in values)
    return {
        "n": len(s),
        "min": s[0],
        "max": s[-1],
        "mean": sum(s) / len(s),
        "p25": percentile(s, 25),
        "p50": percentile(s, 50),
        "p75": percentile(s, 75),
        "p90": percentile(s, 90),
        "p95": percentile(s, 95),
        "p99": percentile(s, 99),
    }


def label_bin(lo: int, hi: Optional[int]) -> str:
    if hi is None:
        return f"[{lo}, +inf)"
    return f"[{lo}, {hi})"


def histogram(values: Iterable[int], bins: List[Tuple[int, Optional[int]]]) -> Dict[str, int]:
    counts = {label_bin(lo, hi): 0 for lo, hi in bins}
    for v in values:
        for lo, hi in bins:
            if v >= lo and (hi is None or v < hi):
                counts[label_bin(lo, hi)] += 1
                break
    return counts


def doi_variants(doi: str) -> List[str]:
    """Return lookup keys: original, bare (strip 10.xxxx_), and prefixed guesses unused here."""
    d = (doi or "").strip()
    if not d:
        return []
    keys = [d]
    if d.startswith("10.") and "_" in d:
        bare = d.split("_", 1)[1]
        if bare and bare not in keys:
            keys.append(bare)
    return keys


def _index_doi_types(
    doi_to_types: Dict[str, List[str]], doi: str, types: List[str]
) -> None:
    clean = [str(t) for t in types if t]
    if not clean:
        return
    raw = str(doi).strip()
    for key in doi_variants(raw):
        if key and key not in doi_to_types:
            doi_to_types[key] = clean
    if raw and not raw.startswith("10.") and raw not in doi_to_types:
        doi_to_types[raw] = clean


def load_test_category_json(path: Path) -> Dict[str, List[str]]:
    """
    Load get_category.py output (test_category.json).

    Prefers doi_to_categories (covers all unique test DOIs). Also indexes
    pair_id_to_categories by doi when present.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    doi_to_types: Dict[str, List[str]] = {}
    doi_map = data.get("doi_to_categories") or {}
    for doi, types in doi_map.items():
        if isinstance(types, list):
            _index_doi_types(doi_to_types, doi, types)

    # Optional: fill from pair results if a doi was missing
    for pair_id, types in (data.get("pair_id_to_categories") or {}).items():
        if not isinstance(types, list) or not types:
            continue
        doi = str(pair_id).split("__", 1)[0]
        _index_doi_types(doi_to_types, doi, types)

    meta = data.get("meta") or {}
    print(
        f"Loaded test_category.json: {path} | "
        f"doi_to_categories={len(doi_map)} | indexed_keys={len(doi_to_types)} | "
        f"meta_pairs={meta.get('num_causal_pairs')} unique_dois={meta.get('num_unique_dois')}"
    )
    return doi_to_types


def load_doi_to_types(category_root: Path) -> Dict[str, List[str]]:
    """
    Fallback: load all journal category.json: doi -> material types.

    Index both the raw key and its bare/prefixed variant so test dois with
    publisher prefix still match category entries that lack the prefix (and vice versa).
    """
    doi_to_types: Dict[str, List[str]] = {}
    n_files = 0

    for path in sorted(category_root.glob("*/processed_data/category.json")):
        n_files += 1
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            continue
        if "type_to_pair_ids" in data and len(data) <= 3:
            continue
        for doi, types in data.items():
            if not isinstance(types, list):
                continue
            _index_doi_types(doi_to_types, str(doi), types)

    print(
        f"Loaded category.json from {n_files} journals; "
        f"{len(doi_to_types)} doi keys (with variants)"
    )
    return doi_to_types


def lookup_types(doi: str, doi_to_types: Dict[str, List[str]]) -> Optional[List[str]]:
    for key in doi_variants(doi):
        hit = doi_to_types.get(key)
        if hit:
            return hit
    return None


def evidence_text(ev: dict) -> str:
    """Primary uses statement; secondary often stores text in original_context."""
    for key in ("statement", "original_context"):
        val = ev.get(key)
        if isinstance(val, str) and val.strip():
            return val
        if val is not None and not isinstance(val, str):
            s = str(val).strip()
            if s:
                return s
    return ""


def counter_to_sorted_dict(c: Counter, total: Optional[int] = None) -> Dict[str, Any]:
    total = total if total is not None else sum(c.values())
    rows = []
    for k, v in c.most_common():
        rows.append(
            {
                "name": k,
                "count": int(v),
                "ratio": (float(v) / total) if total else 0.0,
            }
        )
    return {"total": total, "items": rows}


def main():
    parser = argparse.ArgumentParser(description="Stats for revision test.jsonl")
    parser.add_argument(
        "--input",
        type=str,
        default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl",
    )
    parser.add_argument(
        "--test-category-json",
        type=str,
        default="data/pipeline_output/retrieval/revision/categories/test_category.json",
        help="get_category.py output with doi_to_categories (preferred).",
    )
    parser.add_argument(
        "--category-root",
        type=str,
        default="data/matmech/mechanism_data",
        help="Fallback root containing <journal>/processed_data/category.json",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="model/base_model/Qwen3-Reranker-8B",
        help="HF tokenizer path for evidence length",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/analysis/01_benchmark_dataset_stats/test_step7",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Tokenizer batch size for evidence statements",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap for debugging",
    )
    parser.add_argument(
        "--top-evidences",
        type=int,
        default=200,
        help="Only count the first N evidence items per query (test eval uses top200).",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cat_src = None
    if args.test_category_json and Path(args.test_category_json).is_file():
        doi_to_types = load_test_category_json(Path(args.test_category_json))
        cat_src = args.test_category_json
    else:
        print(
            f"[WARN] test_category_json not found: {args.test_category_json}; "
            f"falling back to {args.category_root}",
            flush=True,
        )
        doi_to_types = load_doi_to_types(Path(args.category_root))
        cat_src = args.category_root

    print(f"Loading tokenizer: {args.tokenizer}", flush=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    link_counter: Counter = Counter()
    journal_counter: Counter = Counter()
    type_counter_multi: Counter = Counter()
    type_counter_primary: Counter = Counter()
    unknown_doi = 0

    n_evidences_per_query: List[int] = []
    n_pos_per_query: List[int] = []
    n_neg_per_query: List[int] = []
    evidence_token_lens: List[int] = []
    evidence_char_lens: List[int] = []

    stmt_batch: List[str] = []
    n_queries = 0
    n_evidences_total = 0

    def flush_batch():
        nonlocal stmt_batch
        if not stmt_batch:
            return
        enc = tokenizer(
            stmt_batch,
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )
        for ids in enc["input_ids"]:
            evidence_token_lens.append(len(ids))
        stmt_batch = []

    print(f"Scanning {args.input} ...", flush=True)
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if args.max_rows is not None and n_queries >= args.max_rows:
                break
            row = json.loads(line)
            n_queries += 1

            link = row.get("link") or "UNKNOWN"
            journal = row.get("journal") or "UNKNOWN"
            link_counter[link] += 1
            journal_counter[journal] += 1

            doi = str(row.get("doi") or "")
            types = lookup_types(doi, doi_to_types)
            if types:
                for t in types:
                    type_counter_multi[t] += 1
                type_counter_primary[types[0]] += 1
            else:
                unknown_doi += 1
                type_counter_multi["UNKNOWN"] += 1
                type_counter_primary["UNKNOWN"] += 1

            evidences = row.get("evidences") or []
            if args.top_evidences is not None:
                evidences = evidences[: max(0, int(args.top_evidences))]

            n_ev = len(evidences)
            n_evidences_per_query.append(n_ev)
            n_pos = sum(
                1 for e in evidences if e.get("label") in (True, 1, "1", "true", "True")
            )
            n_neg = n_ev - n_pos
            n_pos_per_query.append(n_pos)
            n_neg_per_query.append(n_neg)
            n_evidences_total += n_ev

            for e in evidences:
                stmt = evidence_text(e)
                evidence_char_lens.append(len(stmt))
                stmt_batch.append(stmt)
                if len(stmt_batch) >= args.batch_size:
                    flush_batch()

            if n_queries % 200 == 0:
                print(
                    f"  processed {n_queries} queries, {n_evidences_total} evidences...",
                    flush=True,
                )

    flush_batch()

    length_bins = [
        (0, 32),
        (32, 64),
        (64, 128),
        (128, 256),
        (256, 512),
        (512, 1024),
        (1024, None),
    ]
    ev_count_bins = [
        (0, 50),
        (50, 100),
        (100, 150),
        (150, 200),
        (200, 250),
        (250, 300),
        (300, 301),
        (301, None),
    ]

    target_multi = {t: int(type_counter_multi.get(t, 0)) for t in TARGET_TYPES}
    other_multi = {
        k: int(v)
        for k, v in type_counter_multi.items()
        if k not in TARGET_TYPES and k != "UNKNOWN"
    }

    summary = {
        "meta": {
            "input": args.input,
            "category_source": cat_src,
            "category_root_fallback": args.category_root,
            "tokenizer": args.tokenizer,
            "top_evidences": args.top_evidences,
            "evidence_text_fields": ["statement", "original_context"],
            "doi_match": "test_category doi_to_categories; exact + strip 10.xxxx_ prefix",
            "n_queries": n_queries,
            "n_evidences": n_evidences_total,
            "n_queries_doi_without_category": unknown_doi,
        },
        "evidence_length_tokens": {
            "summary": summarize_numeric(evidence_token_lens),
            "histogram": histogram(evidence_token_lens, length_bins),
        },
        "evidence_length_chars": {
            "summary": summarize_numeric(evidence_char_lens),
            "histogram": histogram(evidence_char_lens, length_bins),
        },
        "evidences_per_relation": {
            "all": {
                "summary": summarize_numeric(n_evidences_per_query),
                "histogram": histogram(n_evidences_per_query, ev_count_bins),
                "value_counts_top": [
                    {"n_evidences": int(k), "n_queries": int(v)}
                    for k, v in Counter(n_evidences_per_query).most_common(20)
                ],
            },
            "positives": {"summary": summarize_numeric(n_pos_per_query)},
            "negatives": {"summary": summarize_numeric(n_neg_per_query)},
        },
        "pspp_link_distribution": counter_to_sorted_dict(link_counter, n_queries),
        "journal_distribution": counter_to_sorted_dict(journal_counter, n_queries),
        "material_subdomain_distribution": {
            "note": (
                "Multi-label: a query is counted once for each material type of its doi. "
                "Primary: only the first type listed in category.json. "
                "UNKNOWN: doi not found after prefix/bare normalization."
            ),
            "multi_label": counter_to_sorted_dict(type_counter_multi),
            "primary": counter_to_sorted_dict(type_counter_primary, n_queries),
            "target_types_multi_label_counts": target_multi,
            "other_types_multi_label_counts": other_multi,
            "unknown_queries": unknown_doi,
        },
    }

    out_json = out_dir / "summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    md_lines = []
    md_lines.append("# Test set dataset statistics\n")
    md_lines.append(f"- Input: `{args.input}`")
    md_lines.append(f"- Queries: **{n_queries}**")
    md_lines.append(f"- Evidence items (top-{args.top_evidences}): **{n_evidences_total}**")
    md_lines.append(f"- Tokenizer: `{args.tokenizer}`")
    md_lines.append(f"- Category source: `{cat_src}`")
    md_lines.append("- Evidence text fields: `statement` / `original_context`")
    md_lines.append("- DOI match: `doi_to_categories` + strip `10.xxxx_` prefix\n")

    def add_summary_table(title: str, s: Dict[str, Any]):
        md_lines.append(f"## {title}\n")
        if s.get("n", 0) == 0:
            md_lines.append("_(empty)_\n")
            return
        md_lines.append("| metric | value |")
        md_lines.append("| --- | ---: |")
        for k in ["n", "min", "p25", "p50", "p75", "p90", "p95", "p99", "max", "mean"]:
            v = s[k]
            md_lines.append(
                f"| {k} | {v:.2f} |" if isinstance(v, float) else f"| {k} | {v} |"
            )
        md_lines.append("")

    add_summary_table("Evidence length (tokens)", summary["evidence_length_tokens"]["summary"])
    md_lines.append("Histogram (tokens):\n")
    md_lines.append("| bin | count |")
    md_lines.append("| --- | ---: |")
    for k, v in summary["evidence_length_tokens"]["histogram"].items():
        md_lines.append(f"| {k} | {v} |")
    md_lines.append("")

    add_summary_table(
        "Evidence items per causal relation",
        summary["evidences_per_relation"]["all"]["summary"],
    )
    add_summary_table(
        "Positive evidence items per relation",
        summary["evidences_per_relation"]["positives"]["summary"],
    )

    def add_dist(title: str, block: Dict[str, Any]):
        md_lines.append(f"## {title}\n")
        md_lines.append(f"Total counted: {block['total']}\n")
        md_lines.append("| name | count | ratio |")
        md_lines.append("| --- | ---: | ---: |")
        for row in block["items"]:
            md_lines.append(
                f"| {row['name']} | {row['count']} | {row['ratio']*100:.2f}% |"
            )
        md_lines.append("")

    add_dist("PSPP link distribution", summary["pspp_link_distribution"])
    add_dist("Journal distribution", summary["journal_distribution"])
    add_dist(
        "Material subdomain (multi-label)",
        summary["material_subdomain_distribution"]["multi_label"],
    )
    add_dist(
        "Material subdomain (primary type)",
        summary["material_subdomain_distribution"]["primary"],
    )
    md_lines.append(
        f"Queries with DOI missing from category.json: "
        f"**{unknown_doi}** / {n_queries}\n"
    )

    out_md = out_dir / "summary.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    def write_tsv(path: Path, rows: List[Dict[str, Any]], cols: List[str]):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\t".join(cols) + "\n")
            for r in rows:
                f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")

    write_tsv(
        out_dir / "pspp_link.tsv",
        summary["pspp_link_distribution"]["items"],
        ["name", "count", "ratio"],
    )
    write_tsv(
        out_dir / "journal.tsv",
        summary["journal_distribution"]["items"],
        ["name", "count", "ratio"],
    )
    write_tsv(
        out_dir / "material_subdomain_multi.tsv",
        summary["material_subdomain_distribution"]["multi_label"]["items"],
        ["name", "count", "ratio"],
    )
    write_tsv(
        out_dir / "evidence_length_token_hist.tsv",
        [
            {"bin": k, "count": v}
            for k, v in summary["evidence_length_tokens"]["histogram"].items()
        ],
        ["bin", "count"],
    )

    print("=" * 60, flush=True)
    print(
        f"queries={n_queries} evidences={n_evidences_total} unknown_doi={unknown_doi}",
        flush=True,
    )
    tok_s = summary["evidence_length_tokens"]["summary"]
    print(
        f"token len: mean={tok_s.get('mean'):.1f} p50={tok_s.get('p50'):.1f} "
        f"p95={tok_s.get('p95'):.1f} min={tok_s.get('min')}",
        flush=True,
    )
    ev_s = summary["evidences_per_relation"]["all"]["summary"]
    print(
        f"ev/query: mean={ev_s.get('mean'):.1f} p50={ev_s.get('p50'):.1f}",
        flush=True,
    )
    print(f"Wrote:\n  {out_json}\n  {out_md}\n  {out_dir}/*.tsv", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
