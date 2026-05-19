import json
import math
from typing import List, Dict

def compute_metrics(sorted_labels: List[bool], num_relevant: int, k: int = 20) -> Dict[str, float]:
    """计算单个 Query 的各种检索指标"""
    if num_relevant == 0:
        return {"recall@20": 0.0, "map": 0.0, "r_precision": 0.0, "ndcg@20": 0.0}

    # 1. Recall@20
    hits_at_k = sum(sorted_labels[:k])
    recall_at_k = hits_at_k / num_relevant

    # 2. MAP (Mean Average Precision)
    hits = 0
    sum_precs = 0.0
    for i, is_rel in enumerate(sorted_labels):
        if is_rel:
            hits += 1
            sum_precs += hits / (i + 1)
    ap = sum_precs / num_relevant

    # 3. R-Precision (Top-R 准确率，R 为该 query 的总相关文档数)
    r = num_relevant
    hits_at_r = sum(sorted_labels[:r])
    r_precision = hits_at_r / r if r > 0 else 0.0

    # 4. NDCG@20
    dcg = sum(is_rel / math.log2(i + 2) for i, is_rel in enumerate(sorted_labels[:k]))
    # Ideal DCG: 把所有相关文档排在最前面时的 DCG
    idcg = sum(1 / math.log2(i + 2) for i in range(min(num_relevant, k)))
    ndcg_at_k = dcg / idcg if idcg > 0 else 0.0

    return {
        "recall@20": recall_at_k,
        "map": ap,
        "r_precision": r_precision,
        "ndcg@20": ndcg_at_k
    }

def evaluate_lambda_sweep(file_path: str, lambda_values: List[float]):
    # 加载测试结果数据
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
                
    print(f"Loaded {len(data)} queries for evaluation.\n")
    print(f"{'Lambda':<8} | {'Recall@20':<10} | {'MAP':<10} | {'R-Precision':<12} | {'NDCG@20':<10}")
    print("-" * 60)

    # 遍历所有 lambda 设定值
    for lam in lambda_values:
        total_metrics = {"recall@20": 0.0, "map": 0.0, "r_precision": 0.0, "ndcg@20": 0.0}
        valid_queries = 0

        for query_data in data:
            results = query_data.get("results", [])
            
            # 计算该 query 下真实相关的文档总数
            num_relevant = sum(1 for res in results if res.get("label") is True)
            
            # 如果没有相关文档，跳过该 query (避免除以 0)
            if num_relevant == 0:
                continue
                
            valid_queries += 1

            # 重新计算得分： final_score = score_lora + lambda * ln(target_link_prob)
            for res in results:
                prob = max(res.get("target_link_prob", 0.0), 1e-8) # 避免 log(0)
                res["recomputed_score"] = res["score_lora"] + lam * math.log(prob)

            # 根据新得分重新降序排序
            sorted_results = sorted(results, key=lambda x: x["recomputed_score"], reverse=True)
            
            # 提取排序后的布尔标签列表
            sorted_labels = [res.get("label") is True for res in sorted_results]

            # 计算该 query 的指标并累加
            metrics = compute_metrics(sorted_labels, num_relevant, k=20)
            for k, v in metrics.items():
                total_metrics[k] += v

        # 计算所有 query 的平均值
        if valid_queries > 0:
            avg_metrics = {k: v / valid_queries for k, v in total_metrics.items()}
            print(f"{lam:<8.2f} | {avg_metrics['recall@20']:<10.4f} | {avg_metrics['map']:<10.4f} | {avg_metrics['r_precision']:<12.4f} | {avg_metrics['ndcg@20']:<10.4f}")

if __name__ == "__main__":
    # 替换为你的 JSONL 文件路径
    input_file = "output/test_qwen3_reranker_4b_link_classifier_checkpoint-4500.jsonl" 
    
    # 定义你要搜索的 lambda 列表 (例如从 0.0 到 1.0，步长 0.1)
    lambdas_to_test = [round(i * 0.1, 1) for i in range(21)] 
    
    evaluate_lambda_sweep(input_file, lambdas_to_test)