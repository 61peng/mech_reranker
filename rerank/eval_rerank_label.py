import json
import math
from typing import List, Dict


def compute_metrics(sorted_labels: List[bool], num_relevant: int, k: int = 20) -> Dict[str, float]:
    """计算单个 Query 的各种检索指标"""
    if num_relevant == 0:
        return {"recall@20": 0.0, "map": 0.0, "r_precision": 0.0, "ndcg@20": 0.0}

    # Recall@20
    hits_at_k = sum(sorted_labels[:k])
    recall_at_k = hits_at_k / num_relevant

    # MAP
    hits = 0
    sum_precs = 0.0
    for i, is_rel in enumerate(sorted_labels):
        if is_rel:
            hits += 1
            sum_precs += hits / (i + 1)
    ap = sum_precs / num_relevant

    # R-Precision
    r = num_relevant
    hits_at_r = sum(sorted_labels[:r])
    r_precision = hits_at_r / r if r > 0 else 0.0

    # NDCG@20
    dcg = sum((1.0 if is_rel else 0.0) / math.log2(i + 2) for i, is_rel in enumerate(sorted_labels[:k]))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(num_relevant, k)))
    ndcg_at_k = dcg / idcg if idcg > 0 else 0.0

    return {
        "recall@20": recall_at_k,
        "map": ap,
        "r_precision": r_precision,
        "ndcg@20": ndcg_at_k
    }


def evaluate_link_match_bonus(file_path: str, bonus_values: List[float], use_logit: bool = False):
    """
    验证：如果已知目标 query 的真实 link 类型，
    给 retrieved_link == target_link 的证据一个 bonus，是否能提升排序性能。

    final_score = score_lora + bonus * I[retrieved_link == target_link]

    如果 use_logit=True，则使用 yes/no margin 作为基础分数：
    base_score = log(yes_prob) - log(no_prob)
    否则使用 score_lora
    """
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    print(f"Loaded {len(data)} queries for evaluation.\n")
    base_name = "log(yes)-log(no)" if use_logit else "score_lora"
    print(f"Base score = {base_name}")
    print(f"{'Bonus':<8} | {'Recall@20':<10} | {'MAP':<10} | {'R-Precision':<12} | {'NDCG@20':<10}")
    print("-" * 64)

    for bonus in bonus_values:
        total_metrics = {"recall@20": 0.0, "map": 0.0, "r_precision": 0.0, "ndcg@20": 0.0}
        valid_queries = 0

        for query_data in data:
            results = query_data.get("results", [])
            num_relevant = sum(1 for r in results if r.get("label") is True)
            if num_relevant == 0:
                continue

            valid_queries += 1

            target_link = query_data.get("target_link", None)

            rescored = []
            for res in results:
                if use_logit:
                    yes_prob = max(float(res.get("yes_prob", 0.0)), 1e-8)
                    no_prob = max(float(res.get("no_prob", 0.0)), 1e-8)
                    base_score = math.log(yes_prob) - math.log(no_prob)
                else:
                    base_score = float(res.get("yes_prob", 0.0))

                retrieved_link = res.get("retrieved_link", None)
                link_match = 1.0 if (target_link is not None and retrieved_link == target_link) else 0.0

                res_new = dict(res)
                res_new["recomputed_score"] = base_score + bonus * link_match
                rescored.append(res_new)

            sorted_results = sorted(rescored, key=lambda x: x["recomputed_score"], reverse=True)
            sorted_labels = [r.get("label") is True for r in sorted_results]

            metrics = compute_metrics(sorted_labels, num_relevant, k=20)
            for k, v in metrics.items():
                total_metrics[k] += v

        if valid_queries > 0:
            avg_metrics = {k: v / valid_queries for k, v in total_metrics.items()}
            print(
                f"{bonus:<8.2f} | "
                f"{avg_metrics['recall@20']:<10.4f} | "
                f"{avg_metrics['map']:<10.4f} | "
                f"{avg_metrics['r_precision']:<12.4f} | "
                f"{avg_metrics['ndcg@20']:<10.4f}"
            )


if __name__ == "__main__":
    input_file = "output/test_qwen3_reranker_4b_link_classifier_checkpoint-4500.jsonl"

    # 可以先粗扫
    bonus_values = [round(i * 0.1, 1) for i in range(21)]  # 0.0 ~ 2.0

    print("=== Using score_lora as base ===")
    evaluate_link_match_bonus(input_file, bonus_values, use_logit=False)

    print("\n=== Using log(yes_prob)-log(no_prob) as base ===")
    evaluate_link_match_bonus(input_file, bonus_values, use_logit=True)