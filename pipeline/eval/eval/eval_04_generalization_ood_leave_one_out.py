#!/usr/bin/env python3
"""
OOD generalization eval: in-domain vs out-of-domain metrics on the test set.

For each leave-one-out setting, held-out (OOD) queries are those matching the
excluded journal / material type / years; the rest are in-domain (ID).

Test metadata sources:
  - journal: selected_test_queries.jsonl
  - material types: data/pipeline_output/retrieval/revision/categories/test_category.json
  - year: data/matmech.db papers.year

Example:
  python -u pipeline/eval/eval/eval_04_generalization_ood_leave_one_out.py \\
    --pred-dir data/pipeline_output/rerank/revision/ood \\
    --model-tag 0.6B
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]

ALIAS_TO_CANONICAL = {
    "Metals and Alloys": "Metals and Alloys",
    "Metal and Alloys": "Metals and Alloys",
    "Metal and Alloy": "Metals and Alloys",
    "Metal Alloy": "Metals and Alloys",
}

SPLIT_DEFS = {
    "excl_journal_Acta_Materialia": {
        "axis": "journal",
        "heldout_label": "Acta_Materialia",
    },
    "excl_journal_Nano_Letters": {
        "axis": "journal",
        "heldout_label": "Nano_Letters",
    },
    "excl_journal_Advanced_Energy_Materials": {
        "axis": "journal",
        "heldout_label": "Advanced_Energy_Materials",
    },
    "excl_material_Nanomaterial": {
        "axis": "material",
        "heldout_label": "Nanomaterial",
    },
    "excl_material_Coatings_and_Thin_Films": {
        "axis": "material",
        "heldout_label": "Coatings and Thin Films",
    },
    "excl_year_2024_2025": {
        "axis": "temporal",
        "heldout_label": "2024+2025",
    },
}

PRINT_METRICS = [
    "nDCG@10",
    "nDCG@20",
    "MRR",
    "MAP",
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
    "R-Precision",
]


def doi_variants(doi: str) -> List[str]:
    variants = [
        doi,
        doi.replace("/", "_"),
        doi.replace("/", "_").replace(".", "_"),
    ]
    if doi.startswith("10.") and "_" in doi:
        bare = doi.split("_", 1)[1]
        variants.extend([bare, bare.replace(".", "_")])
    if "/" in doi:
        bare = doi.split("/", 1)[1]
        variants.extend([bare, bare.replace(".", "_"), bare.replace("/", "_")])
    return list(dict.fromkeys(variants))


def canonicalize_types(types: Sequence[str]) -> List[str]:
    out: List[str] = []
    for t in types or []:
        t = (t or "").strip()
        if not t:
            continue
        c = ALIAS_TO_CANONICAL.get(t, t)
        if c not in out:
            out.append(c)
    return out


def load_year_index(db_path: Path) -> Dict[str, int]:
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("SELECT doi, year FROM papers WHERE year IS NOT NULL")
    index: Dict[str, int] = {}
    for doi, year in cur:
        for key in doi_variants(doi):
            index.setdefault(key, int(year))
    conn.close()
    return index


def build_test_meta(
    test_selected: Path,
    test_category: Path,
    db_path: Path,
) -> List[Dict[str, Any]]:
    cat = json.load(open(test_category, encoding="utf-8"))
    pair_cats = cat.get("pair_id_to_categories") or {}
    doi_cats = cat.get("doi_to_categories") or {}
    # also index doi variants
    doi_cat_index: Dict[str, List[str]] = {}
    for doi, types in doi_cats.items():
        for key in doi_variants(str(doi)):
            doi_cat_index.setdefault(key, canonicalize_types(types))

    year_index = load_year_index(db_path)
    rows: List[Dict[str, Any]] = []
    with open(test_selected, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj["pair_id"]
            doi = obj.get("doi") or ""
            journal = obj.get("journal") or ""
            cats = canonicalize_types(pair_cats.get(pid) or [])
            if not cats:
                for key in doi_variants(doi):
                    if key in doi_cat_index:
                        cats = doi_cat_index[key]
                        break
            year = None
            for key in doi_variants(doi):
                if key in year_index:
                    year = year_index[key]
                    break
            rows.append(
                {
                    "pair_id": pid,
                    "doi": doi,
                    "journal": journal,
                    "link": obj.get("link"),
                    "year": year,
                    "material_types": cats,
                }
            )
    return rows


def is_ood(meta: Dict[str, Any], split: str) -> bool:
    cfg = SPLIT_DEFS[split]
    axis = cfg["axis"]
    label = cfg["heldout_label"]
    if axis == "journal":
        return meta.get("journal") == label
    if axis == "material":
        return label in (meta.get("material_types") or [])
    if axis == "temporal":
        return meta.get("year") in (2024, 2025)
    raise ValueError(split)


def score_of(res: Dict[str, Any]) -> float:
    for key in ("final_score", "score_re", "score_lora", "score", "yes_prob"):
        if key in res and res[key] is not None:
            return float(res[key])
    return 0.0


def label_of(res: Dict[str, Any]) -> int:
    lab = res.get("label")
    if isinstance(lab, bool):
        return int(lab)
    if lab in (0, 1):
        return int(lab)
    return 1 if str(lab).lower() in {"true", "1", "yes"} else 0


def metrics_for_labels(labels: Sequence[int]) -> Optional[Dict[str, float]]:
    total_true = sum(labels)
    if total_true == 0:
        return None
    out: Dict[str, float] = {}
    for k in (1, 5, 10, 20, 100):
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
    for k_ndcg in (10, 20):
        top_k = labels[:k_ndcg]
        dcg = sum(1.0 / math.log2(i + 2) for i, lab in enumerate(top_k) if lab == 1)
        ideal = sorted(labels, reverse=True)[:k_ndcg]
        idcg = sum(1.0 / math.log2(i + 2) for i, lab in enumerate(ideal) if lab == 1)
        out[f"nDCG@{k_ndcg}"] = (dcg / idcg) if idcg > 0 else 0.0
    return out


def average_metrics(per_query: Sequence[Dict[str, float]]) -> Tuple[Dict[str, float], int]:
    n = len(per_query)
    if n == 0:
        return {}, 0
    sums: Dict[str, float] = defaultdict(float)
    for m in per_query:
        for k, v in m.items():
            sums[k] += float(v)
    return {k: v / n for k, v in sums.items()}, n


def evaluate_pred(
    pred_path: Path,
    meta_by_pid: Dict[str, Dict[str, Any]],
    split: str,
) -> Dict[str, Any]:
    by_domain: Dict[str, List[Dict[str, float]]] = {
        "in_domain": [],
        "out_of_domain": [],
        "all": [],
    }
    n_missing_meta = 0
    n_skip_no_pos = 0

    with open(pred_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj["pair_id"]
            meta = meta_by_pid.get(pid)
            if meta is None:
                n_missing_meta += 1
                continue
            results = list(obj.get("results") or [])
            results.sort(key=score_of, reverse=True)
            labels = [label_of(r) for r in results]
            m = metrics_for_labels(labels)
            if m is None:
                n_skip_no_pos += 1
                continue
            domain = "out_of_domain" if is_ood(meta, split) else "in_domain"
            by_domain[domain].append(m)
            by_domain["all"].append(m)

    out_domains = {}
    for domain, items in by_domain.items():
        avg, n = average_metrics(items)
        out_domains[domain] = {"n": n, "metrics": avg}

    return {
        "pred": str(pred_path),
        "split": split,
        "heldout_label": SPLIT_DEFS[split]["heldout_label"],
        "axis": SPLIT_DEFS[split]["axis"],
        "n_missing_meta": n_missing_meta,
        "n_skip_no_pos": n_skip_no_pos,
        "domains": out_domains,
    }


def resolve_pred(
    pred_dir: Path,
    model_tag: str,
    stage: str,
    split: str,
) -> Path:
    """Pick the highest-step pred file for this model/stage/split.

    Stage1 uses epoch-3 (largest step among listwise_lora_excl_*).
    Stage2 uses hardneg_samelink (usually a single epoch).
    """
    if stage == "stage1":
        pattern = f"test_Qwen3-Reranker-{model_tag}_listwise_lora_{split}_*.jsonl"
    elif stage == "stage2":
        pattern = (
            f"test_Qwen3-Reranker-{model_tag}_listwise_lora_hardneg_samelink_"
            f"{split}_*.jsonl"
        )
    else:
        raise ValueError(stage)

    cands = list(pred_dir.glob(pattern))
    if not cands:
        raise FileNotFoundError(f"No preds matching {pred_dir / pattern}")

    def step_of(path: Path) -> int:
        # ..._<step>.jsonl
        stem = path.stem
        return int(stem.rsplit("_", 1)[-1])

    return max(cands, key=step_of)


def pct(x: float) -> str:
    return f"{100.0 * x:.2f}"


def write_outputs(results: List[Dict[str, Any]], out_dir: Path, model_tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_tag": model_tag,
        "n_runs": len(results),
        "runs": results,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # flat CSV
    with open(out_dir / "id_ood_metrics.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "stage",
            "split",
            "axis",
            "heldout_label",
            "domain",
            "n",
            "pred",
        ] + PRINT_METRICS
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for run in results:
            for domain in ("in_domain", "out_of_domain", "all"):
                block = run["domains"][domain]
                row = {
                    "stage": run["stage"],
                    "split": run["split"],
                    "axis": run["axis"],
                    "heldout_label": run["heldout_label"],
                    "domain": domain,
                    "n": block["n"],
                    "pred": run["pred"],
                }
                for m in PRINT_METRICS:
                    row[m] = block["metrics"].get(m)
                w.writerow(row)

    # markdown
    lines: List[str] = []
    lines.append(f"# OOD Generalization Eval ({model_tag})\n")
    lines.append(
        "ID = queries **not** matching the held-out journal/material/year; "
        "OOD = held-out queries. Stage1 uses epoch-3 checkpoints.\n"
    )
    key_metrics = ["nDCG@10", "nDCG@20", "MRR", "MAP", "Hit@10", "Recall@20"]

    for stage in ("stage1", "stage2"):
        stage_runs = [r for r in results if r["stage"] == stage]
        if not stage_runs:
            continue
        lines.append(f"## {stage}\n")
        lines.append(
            "| Split | Domain | N | "
            + " | ".join(key_metrics)
            + " |"
        )
        lines.append("|---|---|---:|" + "|".join(["---:" ] * len(key_metrics)) + "|")
        for run in stage_runs:
            for domain, label in (
                ("in_domain", "ID"),
                ("out_of_domain", "OOD"),
                ("all", "All"),
            ):
                block = run["domains"][domain]
                cells = [pct(block["metrics"][m]) if m in block["metrics"] else "-" for m in key_metrics]
                split_cell = run["split"] if domain == "in_domain" else ""
                lines.append(
                    f"| {split_cell} | {label} | {block['n']} | "
                    + " | ".join(cells)
                    + " |"
                )
        lines.append("")

    # compact delta table
    lines.append("## ID vs OOD (nDCG@20)\n")
    lines.append("| Stage | Split | ID n | ID | OOD n | OOD | Δ (ID−OOD) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for run in results:
        idb = run["domains"]["in_domain"]
        oodb = run["domains"]["out_of_domain"]
        id_v = idb["metrics"].get("nDCG@20")
        ood_v = oodb["metrics"].get("nDCG@20")
        delta = (id_v - ood_v) if id_v is not None and ood_v is not None else None
        lines.append(
            f"| {run['stage']} | `{run['split']}` | {idb['n']} | "
            f"{pct(id_v) if id_v is not None else '-'} | {oodb['n']} | "
            f"{pct(ood_v) if ood_v is not None else '-'} | "
            f"{pct(delta) if delta is not None else '-'} |"
        )
    lines.append("")

    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=REPO_ROOT / "data/pipeline_output/rerank/revision/ood",
    )
    parser.add_argument("--model-tag", type=str, default="0.6B")
    parser.add_argument(
        "--test-selected",
        type=Path,
        default=REPO_ROOT
        / "data/pipeline_output/retrieval/step4_selected_query/revision/selected_test_queries.jsonl",
    )
    parser.add_argument(
        "--test-category",
        type=Path,
        default=REPO_ROOT
        / "data/pipeline_output/retrieval/revision/categories/test_category.json",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=REPO_ROOT / "data/matmech.db",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: data/analysis/04_generalization_ood_leave_one_out/eval_{model}",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="stage1,stage2",
        help="Comma-separated: stage1,stage2",
    )
    args = parser.parse_args()
    out_dir = args.output_dir or (
        REPO_ROOT
        / "data/analysis/04_generalization_ood_leave_one_out"
        / f"eval_{args.model_tag}"
    )

    print("Building test metadata...")
    test_meta_rows = build_test_meta(args.test_selected, args.test_category, args.db_path)
    meta_by_pid = {r["pair_id"]: r for r in test_meta_rows}
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "test_query_meta.jsonl"
    with open(meta_path, "w", encoding="utf-8") as f:
        for r in test_meta_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_year = sum(1 for r in test_meta_rows if r["year"] is not None)
    n_mat = sum(1 for r in test_meta_rows if r["material_types"])
    print(
        f"test meta: n={len(test_meta_rows)} journal={sum(1 for r in test_meta_rows if r['journal'])} "
        f"year={n_year} material={n_mat} -> {meta_path}"
    )

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    results: List[Dict[str, Any]] = []
    for stage in stages:
        for split in SPLIT_DEFS:
            pred = resolve_pred(args.pred_dir, args.model_tag, stage, split)
            print(f"Eval {stage} {split}: {pred.name}")
            run = evaluate_pred(pred, meta_by_pid, split)
            run["stage"] = stage
            run["model_tag"] = args.model_tag
            results.append(run)
            for domain in ("in_domain", "out_of_domain", "all"):
                block = run["domains"][domain]
                nd = block["metrics"].get("nDCG@20")
                print(
                    f"  {domain}: n={block['n']} nDCG@20="
                    f"{pct(nd) if nd is not None else 'NA'}"
                )

    write_outputs(results, out_dir, args.model_tag)
    print(f"\nWrote {out_dir / 'summary.md'}")
    print(f"Wrote {out_dir / 'summary.json'}")
    print(f"Wrote {out_dir / 'id_ood_metrics.csv'}")


if __name__ == "__main__":
    main()
