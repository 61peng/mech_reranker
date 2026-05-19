import json
import math
from collections import defaultdict

def calculate_metrics(jsonl_file_path):
    # 要计算的 K 值列表
    k_list = [1, 5, 10, 20, 100]
    
    # 存储所有 query 的指标
    metrics_sum = defaultdict(float)
    query_count = 0

    with open(jsonl_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            
            data = json.loads(line)
            # 确保结果是按照模型预测的 rank 或 score 降序排列的
            results = sorted(
                data['results'],
                key=lambda x: x.get('final_score', x.get('score_lora', x.get('score', 0.0))),
                # key=lambda x: x.get('score_lora', x.get('score', 0.0)),
                reverse=True
            )
            
            # 提取二元标签：1 代表真实证据，0 代表虚假证据
            labels = [1 if res['label'] else 0 for res in results]
            
            # 当前论述的真实证据总数 (N)
            total_true = sum(labels)
            
            # 如果某条数据没有真实证据（虽然你的场景说明了在3-20之间，但最好做个防跌落机制）
            if total_true == 0:
                continue
            
            query_count += 1
            query_metrics = {}

            # ---------------- 计算 P@k, Recall@k, Hit@k ----------------
            for k in k_list:
                # 截断前 k 个结果（如果候选不足 k 个，Python 切片会自动处理）
                top_k_labels = labels[:k]
                true_in_top_k = sum(top_k_labels)
                
                # Precision @ K: 前 k 个结果中，正确证据的比例
                query_metrics[f'P@{k}'] = true_in_top_k / k
                
                # Recall @ K: 找出的正确证据，占该论述所有正确证据的比例
                query_metrics[f'Recall@{k}'] = true_in_top_k / total_true
                
                # Hit @ K: 前 k 个结果中，是否至少包含 1 个正确证据 (1.0 or 0.0)
                query_metrics[f'Hit@{k}'] = 1.0 if true_in_top_k > 0 else 0.0

            # ---------------- 计算 MRR (Mean Reciprocal Rank) ----------------
            # 找到第一个正确证据的位置 (1-based index)
            try:
                first_true_rank = labels.index(1) + 1
                query_metrics['MRR'] = 1.0 / first_true_rank
            except ValueError:
                query_metrics['MRR'] = 0.0  # 全是假证据时为 0

            # ---------------- 计算 MAP (Mean Average Precision) ----------------
            # 把每个正确证据所在的排名位置算一个 Precision，然后求平均
            avg_precision = 0.0
            true_hits = 0
            for i, label in enumerate(labels):
                if label == 1:
                    true_hits += 1
                    avg_precision += true_hits / (i + 1)
            query_metrics['MAP'] = avg_precision / total_true

            # ---------------- 计算 R-Precision ----------------
            # R 就是真实证据的总数 total_true。看看前 R 个里面找对了多少个。
            top_r_labels = labels[:total_true]
            query_metrics['R-Precision'] = sum(top_r_labels) / total_true

            # ---------------- 计算 nDCG@10和nDCG@20 ----------------
            # 由于是二元相关性(0或1)，计算相对简化
            for k_ndcg in [10, 20]:
                top_k_ndcg = labels[:k_ndcg]
                
                # 计算 DCG (Discounted Cumulative Gain)
                dcg = 0.0
                for i, label in enumerate(top_k_ndcg):
                    if label == 1:
                        dcg += 1.0 / math.log2(i + 2) # i从0开始，所以位置是 i+1。公式分母是 log2(rank + 1)，即 log2(i + 2)
                
                # 计算 IDCG (Ideal DCG) - 最理想的情况是所有 1 都在最前面
                idcg = 0.0
                ideal_labels = sorted(labels, reverse=True)[:k_ndcg]
                for i, label in enumerate(ideal_labels):
                    if label == 1:
                        idcg += 1.0 / math.log2(i + 2)
                        
                query_metrics[f'nDCG@{k_ndcg}'] = (dcg / idcg) if idcg > 0 else 0.0

            # 将当前 query 的指标累加到全局
            for k, v in query_metrics.items():
                metrics_sum[k] += v

    # 计算全部 Query 的平均值
    final_metrics = {k: v / query_count for k, v in metrics_sum.items()}
    return final_metrics, query_count

if __name__ == '__main__':
    # 替换为你实际的 jsonl 文件路径
    jsonl_path = 'output/baseline_v2/test_gpt-5-nano-2025-08-07_llm.jsonl'
    
    try:
        results, count = calculate_metrics(jsonl_path)
        print(f"评测完成，共评估了 {count} 条查询 (Pairs)。\n")
        print("="*40)
        print(f"{'Metric':<15} | {'Score':<10}")
        print("="*40)
        
        # 定义输出顺序
        print_order = [
            'Hit@1', 'Hit@5', 'Hit@10', 'Hit@20', 
            'P@1', 'P@5', 'P@10', 'P@20',
            'Recall@5', 'Recall@10', 'Recall@20', 'Recall@100',
            'MRR', 'MAP', 'R-Precision', 'nDCG@10', 'nDCG@20'
        ]
        
        for metric_name in print_order:
            if metric_name in results:
                # 格式化为百分比，保留两位小数（或根据需要改写）
                print(f"{metric_name:<15} | {results[metric_name]*100:.2f}")
        print("="*40)
        
    except FileNotFoundError:
        print(f"错误: 找不到文件 {jsonl_path}，请修改路径后重试。")