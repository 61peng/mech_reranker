#!/usr/bin/env python3
"""Per-subfield (material-type) ranking metrics on Mech-Ranker preds.

Writes: data/analysis/04_generalization_subfield_performance/subfield_performance.json

Run:
  python -u pipeline/eval/eval/eval_04_generalization_subfield_performance.py
"""

import json
import math
import argparse
from pathlib import Path
from collections import defaultdict


TARGET_TYPES = [
    "Composite Material",
    "Polymer",
    "Nanomaterial",
    "Coatings and Thin Films",
    "Ceramic",
    "Metals and Alloys",
    "Biomaterial",
]

PRINT_ORDER = [
    'R-Precision', 'nDCG@20'
]

def load_type_to_pair_ids(category_json_path):
    with open(category_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if "type_to_pair_ids" not in data:
        raise KeyError(f"'type_to_pair_ids' not found in {category_json_path}")

    type_to_pair_ids = data["type_to_pair_ids"]
    return {k: set(v) for k, v in type_to_pair_ids.items()}

def sort_results(results):
    return sorted(
        results,
        key=lambda x: x.get('final_score', x.get('score_lora', x.get('score', 0.0))),
        reverse=True
    )

def calculate_single_query_metrics(labels, k_list=(1, 5, 10, 20, 100)):
    total_true = sum(labels)
    if total_true == 0:
        return None

    query_metrics = {}

    for k in k_list:
        top_k_labels = labels[:k]
        true_in_top_k = sum(top_k_labels)
        query_metrics[f'P@{k}'] = true_in_top_k / k
        query_metrics[f'Recall@{k}'] = true_in_top_k / total_true
        query_metrics[f'Hit@{k}'] = 1.0 if true_in_top_k > 0 else 0.0

    try:
        first_true_rank = labels.index(1) + 1
        query_metrics['MRR'] = 1.0 / first_true_rank
    except ValueError:
        query_metrics['MRR'] = 0.0

    avg_precision = 0.0
    true_hits = 0
    for i, label in enumerate(labels):
        if label == 1:
            true_hits += 1
            avg_precision += true_hits / (i + 1)
    query_metrics['MAP'] = avg_precision / total_true

    top_r_labels = labels[:total_true]
    query_metrics['R-Precision'] = sum(top_r_labels) / total_true

    k_ndcg = 20
    top_k_ndcg = labels[:k_ndcg]

    dcg = 0.0
    for i, label in enumerate(top_k_ndcg):
        if label == 1:
            dcg += 1.0 / math.log2(i + 2)

    idcg = 0.0
    ideal_labels = sorted(labels, reverse=True)[:k_ndcg]
    for i, label in enumerate(ideal_labels):
        if label == 1:
            idcg += 1.0 / math.log2(i + 2)

    query_metrics['nDCG@20'] = (dcg / idcg) if idcg > 0 else 0.0

    return query_metrics

def calculate_metrics_for_pair_ids(jsonl_file_path, target_pair_ids):
    metrics_sum = defaultdict(float)
    query_count = 0
    evaluated_pair_ids = set()

    with open(jsonl_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue

            data = json.loads(line)
            pair_id = data.get("pair_id")

            if pair_id not in target_pair_ids:
                continue

            results = sort_results(data['results'])
            labels = [1 if res['label'] else 0 for res in results]

            query_metrics = calculate_single_query_metrics(labels)
            if query_metrics is None:
                continue

            query_count += 1
            evaluated_pair_ids.add(pair_id)

            for k, v in query_metrics.items():
                metrics_sum[k] += v

    final_metrics = {}
    if query_count > 0:
        final_metrics = {k: v / query_count for k, v in metrics_sum.items()}

    return final_metrics, query_count, evaluated_pair_ids


def main():
    parser = argparse.ArgumentParser(description="Evaluate causal retrieval metrics by material type")
    parser.add_argument(
        "--category_json",
        type=str,
        default="data/pipeline_output/retrieval/revision/categories/test_category.json",
        help="Path to JSON file containing type_to_pair_ids"
    )
    # Change 1: support multiple model names
    parser.add_argument(
        "--models",
        nargs="+",
        default=["0.6B", "4B", "8B"],
        help="List of model names"
    )
    # Change 2: support multiple retrieval result files
    parser.add_argument(
        "--retrieval_jsonls",
        nargs="+",
        default=[
            "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_lora_hardneg_samelink_250.jsonl",
            "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-4B_listwise_lora_hardneg_samelink_224.jsonl",
            "data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-8B_listwise_lora_hardneg_samelink_224.jsonl",
        ],
        help="Corresponding retrieval-result JSONL file paths"
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="data/analysis/04_generalization_subfield_performance/subfield_performance.json",
        help="Output JSON path"
    )
    args = parser.parse_args()

    assert len(args.models) == len(args.retrieval_jsonls), "Number of model names must match number of files!"

    type_to_pair_ids = load_type_to_pair_ids(args.category_json)

    output = {
        "meta": {
            "category_json": args.category_json,
            "models": args.models,
            "retrieval_jsonls": args.retrieval_jsonls,
            "target_types": TARGET_TYPES
        },
        "results": {}  # structure: {"0.6B": {"Polymer": {...}}, "4B": {...}}
    }

    # Change 3: evaluate across multiple model files
    for model_name, jsonl_file in zip(args.models, args.retrieval_jsonls):
        print("\n" + "=" * 80)
        print(f"Evaluating Model [{model_name}] -> {jsonl_file}")
        print("=" * 80)
        
        output["results"][model_name] = {}

        for material_type in TARGET_TYPES:
            pair_ids = type_to_pair_ids.get(material_type, set())

            metrics, count, evaluated_pair_ids = calculate_metrics_for_pair_ids(
                jsonl_file,
                pair_ids
            )

            output["results"][model_name][material_type] = {
                "num_pair_ids_in_type_to_pair_ids": len(pair_ids),
                "num_evaluated_queries": count,
                "missing_pair_ids_in_retrieval_file": sorted(list(pair_ids - evaluated_pair_ids)),
                "metrics": metrics
            }

            print(f"\n[{material_type}]")
            print(f"pair_ids in category file : {len(pair_ids)}")
            print(f"evaluated queries         : {count}")
            print("-" * 50)

            if count == 0:
                print("No matched queries found in retrieval file.")
                continue

            for metric_name in PRINT_ORDER:
                if metric_name in metrics:
                    print(f"{metric_name:<15} | {metrics[metric_name] * 100:.2f}")

    # Save the final JSON with metrics for all models
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print(f"Saved aggregated results to: {output_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()