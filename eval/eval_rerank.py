import json
import math
from collections import defaultdict

def calculate_metrics(jsonl_file_path):
    # K values to evaluate
    k_list = [1, 5, 10, 20, 100]
    
    # Accumulate metrics across all queries
    metrics_sum = defaultdict(float)
    query_count = 0

    with open(jsonl_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            
            data = json.loads(line)
            # Sort results by model rank/score in descending order
            results = sorted(
                data['results'],
                key=lambda x: x.get('final_score', x.get('score_lora', x.get('score', 0.0))),
                # key=lambda x: x.get('score_lora', x.get('score', 0.0)),
                reverse=True
            )
            
            # Binary labels: 1 = relevant evidence, 0 = non-relevant
            labels = [1 if res['label'] else 0 for res in results]
            
            # Total number of relevant items for this query (N)
            total_true = sum(labels)
            
            # Skip queries with no relevant evidence
            if total_true == 0:
                continue
            
            query_count += 1
            query_metrics = {}

            # ---------------- P@k, Recall@k, Hit@k ----------------
            for k in k_list:
                # Top-k slice (if fewer than k candidates, Python slicing handles it)
                top_k_labels = labels[:k]
                true_in_top_k = sum(top_k_labels)
                
                # Precision@K: fraction of relevant items in the top k
                query_metrics[f'P@{k}'] = true_in_top_k / k
                
                # Recall@K: fraction of all relevant items found in the top k
                query_metrics[f'Recall@{k}'] = true_in_top_k / total_true
                
                # Hit@K: whether at least one relevant item appears in the top k (1.0 or 0.0)
                query_metrics[f'Hit@{k}'] = 1.0 if true_in_top_k > 0 else 0.0

            # ---------------- MRR (Mean Reciprocal Rank) ----------------
            # Rank (1-based) of the first relevant item
            try:
                first_true_rank = labels.index(1) + 1
                query_metrics['MRR'] = 1.0 / first_true_rank
            except ValueError:
                query_metrics['MRR'] = 0.0  # No relevant items

            # ---------------- MAP (Mean Average Precision) ----------------
            # Average precision at each relevant rank, then mean over all relevant items
            avg_precision = 0.0
            true_hits = 0
            for i, label in enumerate(labels):
                if label == 1:
                    true_hits += 1
                    avg_precision += true_hits / (i + 1)
            query_metrics['MAP'] = avg_precision / total_true

            # ---------------- R-Precision ----------------
            # R = total_true; precision among the top R retrieved items
            top_r_labels = labels[:total_true]
            query_metrics['R-Precision'] = sum(top_r_labels) / total_true

            # ---------------- nDCG@10 and nDCG@20 ----------------
            # Binary relevance (0 or 1) simplifies the computation
            for k_ndcg in [10, 20]:
                top_k_ndcg = labels[:k_ndcg]
                
                # DCG (Discounted Cumulative Gain)
                dcg = 0.0
                for i, label in enumerate(top_k_ndcg):
                    if label == 1:
                        # i is 0-based, so rank is i+1; denominator is log2(rank + 1) = log2(i + 2)
                        dcg += 1.0 / math.log2(i + 2)
                
                # IDCG (Ideal DCG): all relevant items ranked first
                idcg = 0.0
                ideal_labels = sorted(labels, reverse=True)[:k_ndcg]
                for i, label in enumerate(ideal_labels):
                    if label == 1:
                        idcg += 1.0 / math.log2(i + 2)
                        
                query_metrics[f'nDCG@{k_ndcg}'] = (dcg / idcg) if idcg > 0 else 0.0

            # Accumulate per-query metrics into global sums
            for k, v in query_metrics.items():
                metrics_sum[k] += v

    # Average over all queries
    final_metrics = {k: v / query_count for k, v in metrics_sum.items()}
    return final_metrics, query_count

if __name__ == '__main__':
    # Replace with your actual jsonl file path
    jsonl_path = 'output/baseline_v2/test_gpt-5-nano-2025-08-07_llm.jsonl'
    
    try:
        results, count = calculate_metrics(jsonl_path)
        print(f"Evaluation complete. Evaluated {count} queries.\n")
        print("="*40)
        print(f"{'Metric':<15} | {'Score':<10}")
        print("="*40)
        
        # Output order
        print_order = [
            'Hit@1', 'Hit@5', 'Hit@10', 'Hit@20', 
            'P@1', 'P@5', 'P@10', 'P@20',
            'Recall@5', 'Recall@10', 'Recall@20', 'Recall@100',
            'MRR', 'MAP', 'R-Precision', 'nDCG@10', 'nDCG@20'
        ]
        
        for metric_name in print_order:
            if metric_name in results:
                # Format as percentage with two decimal places
                print(f"{metric_name:<15} | {results[metric_name]*100:.2f}")
        print("="*40)
        
    except FileNotFoundError:
        print(f"Error: file not found: {jsonl_path}. Update the path and try again.")
