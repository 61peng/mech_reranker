"""Shared rerank metrics, bootstrap, and CSV helpers.

Used by ``pipeline/eval/eval_rerank.py``, ``eval_rerank_bootstrap.py``, and
``pipeline/eval/eval/eval_02_reranking_same_pspp.py``. Ranking is stable: higher score first,
equal scores keep the original candidate order.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

K_LIST = [1, 5, 10, 20, 100]
METRIC_ORDER = [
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
BOOTSTRAP_STAT_KEYS = ("point", "boot_mean", "boot_std", "ci95_low", "ci95_high")
RUN_TYPES = ("baseline", "ours", "ablation")


def metrics_for_labels(labels: Sequence[int]):
    """Per-query metrics. Returns None when the query has no relevant evidence."""
    total_true = sum(labels)
    if total_true == 0:
        return None

    query_metrics = {}
    for k in K_LIST:
        top_k_labels = labels[:k]
        true_in_top_k = sum(top_k_labels)
        query_metrics[f"P@{k}"] = true_in_top_k / k
        query_metrics[f"Recall@{k}"] = true_in_top_k / total_true
        query_metrics[f"Hit@{k}"] = 1.0 if true_in_top_k > 0 else 0.0

    try:
        first_true_rank = list(labels).index(1) + 1
        query_metrics["MRR"] = 1.0 / first_true_rank
    except ValueError:
        query_metrics["MRR"] = 0.0

    avg_precision = 0.0
    true_hits = 0
    for i, label in enumerate(labels):
        if label == 1:
            true_hits += 1
            avg_precision += true_hits / (i + 1)
    query_metrics["MAP"] = avg_precision / total_true
    query_metrics["R-Precision"] = sum(labels[:total_true]) / total_true

    for k_ndcg in [10, 20]:
        top_k_ndcg = labels[:k_ndcg]
        dcg = 0.0
        for i, label in enumerate(top_k_ndcg):
            if label == 1:
                dcg += 1.0 / math.log2(i + 2)
        idcg = 0.0
        for i, label in enumerate(sorted(labels, reverse=True)[:k_ndcg]):
            if label == 1:
                idcg += 1.0 / math.log2(i + 2)
        query_metrics[f"nDCG@{k_ndcg}"] = (dcg / idcg) if idcg > 0 else 0.0
    return query_metrics


def score_of(item: dict, score_key: str = "") -> float:
    keys = [score_key] if score_key else []
    keys += ["final_score", "score_lora", "score", "score_re"]
    seen = set()
    for key in keys:
        if not key or key in seen:
            continue
        seen.add(key)
        if key in item and item[key] is not None:
            return float(item[key])
    raise KeyError(f"result has none of {list(seen)}")


def ranked_labels(results: Sequence[dict], score_key: str = "") -> List[int]:
    """Stable ranking by score; ties keep the original result order."""
    scored = [(score_of(item, score_key=score_key), index, item) for index, item in enumerate(results)]
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [1 if item.get("label") else 0 for _, _, item in scored]


def labels_for_record(data: dict, score_key: str = "") -> List[int]:
    return ranked_labels(data.get("results") or [], score_key=score_key)


def iter_query_metrics(jsonl_file_path: str, score_key: str = ""):
    with open(jsonl_file_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            query_metrics = metrics_for_labels(labels_for_record(json.loads(line), score_key=score_key))
            if query_metrics is not None:
                yield query_metrics


def calculate_metrics(jsonl_file_path: str, score_key: str = ""):
    metrics_sum = defaultdict(float)
    query_count = 0
    for query_metrics in iter_query_metrics(jsonl_file_path, score_key=score_key):
        query_count += 1
        for key, value in query_metrics.items():
            metrics_sum[key] += value
    if query_count == 0:
        return {}, 0
    return {key: value / query_count for key, value in metrics_sum.items()}, query_count


def metric_matrix_from_rows(rows: Iterable[Dict[str, float]]) -> np.ndarray:
    matrix = [[row[name] for name in METRIC_ORDER] for row in rows]
    if not matrix:
        raise ValueError("no queries with a relevant evidence")
    return np.asarray(matrix, dtype=np.float64)


def load_metric_matrix(jsonl_path: str, score_key: str = "") -> np.ndarray:
    return metric_matrix_from_rows(iter_query_metrics(jsonl_path, score_key=score_key))


def bootstrap_samples(matrix: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    n_queries = matrix.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_queries, size=(n_boot, n_queries))
    return matrix[indices].mean(axis=1)


def summarize_bootstrap(matrix: np.ndarray, samples: np.ndarray) -> Dict[str, Dict[str, float]]:
    point = matrix.mean(axis=0)
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    summary = {}
    for i, name in enumerate(METRIC_ORDER):
        summary[name] = {
            "point": float(point[i]),
            "boot_mean": float(samples[:, i].mean()),
            "boot_std": float(samples[:, i].std(ddof=1)),
            "ci95_low": float(low[i]),
            "ci95_high": float(high[i]),
        }
    return summary


def bootstrap_metric_summary(matrix: np.ndarray, n_boot: int = 1000, seed: int = 0):
    samples = bootstrap_samples(matrix, n_boot, seed)
    return summarize_bootstrap(matrix, samples), samples


def paired_bootstrap_delta(
    base_matrix: np.ndarray,
    new_matrix: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[Dict[str, Dict[str, float]], np.ndarray]:
    """Paired percentile bootstrap CI for new - base (same query indices).

    Each replicate resamples queries with replacement once and applies the
    same index draw to both matrices, then takes the mean difference.
    """
    if base_matrix.shape != new_matrix.shape:
        raise ValueError(
            f"paired matrices must match: base {base_matrix.shape} vs new {new_matrix.shape}"
        )
    n_queries = base_matrix.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_queries, size=(n_boot, n_queries))
    delta_samples = new_matrix[indices].mean(axis=1) - base_matrix[indices].mean(axis=1)
    point = new_matrix.mean(axis=0) - base_matrix.mean(axis=0)
    low, high = np.percentile(delta_samples, [2.5, 97.5], axis=0)
    summary = {}
    for i, name in enumerate(METRIC_ORDER):
        ci_low = float(low[i])
        ci_high = float(high[i])
        summary[name] = {
            "point": float(point[i]),
            "boot_mean": float(delta_samples[:, i].mean()),
            "boot_std": float(delta_samples[:, i].std(ddof=1)),
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        }
    return summary, delta_samples


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}"


def format_pct_delta(value: float) -> str:
    return f"{value * 100:+.2f}"


def print_point_results(results: Dict[str, float], count: int):
    print(f"Evaluation complete. Evaluated {count} queries.\n")
    print("=" * 40)
    print(f"{'Metric':<15} | {'Score':<10}")
    print("=" * 40)
    for name in METRIC_ORDER:
        if name in results:
            print(f"{name:<15} | {results[name] * 100:.2f}")
    print("=" * 40)


def print_bootstrap_summary(path: str, n_queries: int, n_boot: int, summary: Dict[str, Dict[str, float]]):
    print(f"\n{path}")
    print(f"queries={n_queries}  bootstrap={n_boot}  interval=percentile 2.5/97.5")
    print(f"{'Metric':<15} | {'Point':>8} | {'95% CI':>19}")
    print("-" * 50)
    for name in METRIC_ORDER:
        row = summary[name]
        ci = f"[{format_pct(row['ci95_low'])}, {format_pct(row['ci95_high'])}]"
        print(f"{name:<15} | {format_pct(row['point']):>8} | {ci:>19}")


def parse_run_identity(jsonl_path: str):
    """Return dataset, type, model from a prediction path (legacy auto parse)."""
    parts = jsonl_path.replace("\\", "/").split("/")
    name = os.path.basename(jsonl_path)
    if name.startswith("test_"):
        name = name[len("test_") :]
    if name.endswith(".jsonl"):
        name = name[: -len(".jsonl")]
    dataset = "easy" if "easy" in parts or name.startswith("easy_") else "hard"
    if dataset == "easy" and name.startswith("easy_"):
        name = name[len("easy_") :]
        run_type = "baseline"
    elif dataset == "easy":
        run_type = "baseline"
    else:
        parent = os.path.basename(os.path.dirname(jsonl_path))
        run_type = "baseline" if parent == "baseline" else "ours"
    return dataset, run_type, name


def default_model_name(jsonl_path: str) -> str:
    return parse_run_identity(jsonl_path)[2]


def point_csv_fields() -> List[str]:
    return ["dataset", "type", "model", "n_queries", *METRIC_ORDER, "jsonl_path"]


def bootstrap_csv_fields(extra: Optional[Sequence[str]] = None) -> List[str]:
    fields = ["dataset", "type", "model", "n_queries", "n_boot", "seed"]
    if extra:
        fields.extend(extra)
    for name in METRIC_ORDER:
        for stat in BOOTSTRAP_STAT_KEYS:
            fields.append(f"{name}_{stat}")
    fields.append("jsonl_path")
    return fields


def point_result_row(jsonl_path: str, results: Dict[str, float], count: int,
                     dataset: str = "", run_type: str = "", model: str = ""):
    if not dataset or not run_type or not model:
        auto_dataset, auto_type, auto_model = parse_run_identity(jsonl_path)
        dataset = dataset or auto_dataset
        run_type = run_type or auto_type
        model = model or auto_model
    row = {
        "dataset": dataset,
        "type": run_type,
        "model": model,
        "n_queries": str(count),
        "jsonl_path": jsonl_path,
    }
    for name in METRIC_ORDER:
        if name in results:
            row[name] = format_pct(results[name])
    return row


def bootstrap_result_row(
    jsonl_path: str,
    summary: Dict[str, Dict[str, float]],
    n_queries: int,
    n_boot: int,
    seed: int,
    *,
    dataset: str,
    run_type: str,
    model: str,
    extra: Optional[Dict[str, Any]] = None,
):
    row = {
        "dataset": dataset,
        "type": run_type,
        "model": model,
        "n_queries": str(n_queries),
        "n_boot": str(n_boot),
        "seed": str(seed),
        "jsonl_path": jsonl_path,
    }
    if extra:
        for key, value in extra.items():
            row[key] = "" if value is None else str(value)
    for name in METRIC_ORDER:
        stats = summary[name]
        for stat in BOOTSTRAP_STAT_KEYS:
            row[f"{name}_{stat}"] = format_pct(stats[stat])
    return row


def normalize_stored_row(old: dict, auto_parse: bool = True):
    row = dict(old)
    path = old.get("jsonl_path") or ""
    if auto_parse and path:
        dataset, run_type, model = parse_run_identity(path)
        row.setdefault("dataset", dataset)
        # Do not overwrite an explicit type/model already stored.
        row.setdefault("type", run_type)
        row.setdefault("model", model)
    else:
        row.setdefault("dataset", "hard")
    return row


def row_sort_key(item: dict):
    dataset_rank = 0 if item.get("dataset") == "hard" else 1
    type_order = {"baseline": 0, "ours": 1, "ablation": 2}
    type_rank = type_order.get(item.get("type"), 9)
    return (dataset_rank, type_rank, item.get("pool", ""), item.get("model", "").lower())


def upsert_result(csv_path: str, row: dict, fields: Sequence[str], key_fields: Sequence[str],
                  auto_parse: bool = True):
    """Append a row. Replace when all key_fields match."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    kept = []
    replaced = False
    if os.path.isfile(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for old in reader:
                old = normalize_stored_row(old, auto_parse=auto_parse)
                if not replaced and all(old.get(key) == row.get(key) for key in key_fields):
                    kept.append(row)
                    replaced = True
                    continue
                kept.append(old)
    if not replaced:
        kept.append(row)
    kept.sort(key=row_sort_key)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    return replaced


def save_bootstrap_artifacts(output_dir: str, stem: str, payload: dict, samples: np.ndarray):
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, f"{stem}_bootstrap.json")
    samples_path = os.path.join(output_dir, f"{stem}_bootstrap_samples.npz")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    np.savez_compressed(samples_path, metric_names=np.array(METRIC_ORDER), samples=samples)
    return summary_path, samples_path
