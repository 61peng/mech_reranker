import json
import math
import argparse
from collections import defaultdict


def get_evidence_text(ev):
    text = ev.get("statement", None)
    if text is None or not str(text).strip():
        text = ev.get("original_context", "")
    return str(text).strip()


def normalize_label(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return bool(x)
    if isinstance(x, str):
        return x.lower() in {"true", "1", "yes", "positive"}
    return bool(x)


def make_text_key(text):
    return " ".join(str(text).strip().split())


def build_label_index(label_jsonl_path):
    """
    从 dataset/test_099.jsonl 读取最新 label。

    返回两个索引：
    1. label_by_pair_and_key:
       pair_id -> key -> label
       key 包括 evidence_id / retrieved_pair_id / retrieved_link / text 等

    2. label_by_pair_and_order:
       pair_id -> [label_0, label_1, ...]
       如果预测结果和 test_jsonl 内 evidences 顺序一致，可以作为 fallback。
    """
    label_by_pair_and_key = defaultdict(dict)
    label_by_pair_and_order = {}

    with open(label_jsonl_path, "r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip():
                continue

            data = json.loads(line)
            pair_id = data.get("pair_id", f"row_{row_idx}")
            evidences = data.get("evidences", [])

            order_labels = []

            for ev_idx, ev in enumerate(evidences):
                label = normalize_label(ev.get("label", False))
                order_labels.append(label)

                keys = []

                # 常见稳定 ID
                for field in [
                    "evidence_id",
                    "retrieved_pair_id",
                    "retrieved_link",
                    "retrieved_doi",
                ]:
                    value = ev.get(field, None)
                    if value is not None and str(value).strip():
                        keys.append((field, str(value).strip()))

                # ev_idx 作为同 query 内的 fallback
                keys.append(("ev_idx", str(ev_idx)))

                # 文本作为兜底匹配
                ev_text = make_text_key(get_evidence_text(ev))
                if ev_text:
                    keys.append(("text", ev_text))

                for key in keys:
                    label_by_pair_and_key[pair_id][key] = label

            label_by_pair_and_order[pair_id] = order_labels

    return label_by_pair_and_key, label_by_pair_and_order


def get_latest_label_for_result(
    res,
    pair_id,
    rank_idx,
    label_by_pair_and_key,
    label_by_pair_and_order,
):
    """
    尝试从 test_099.jsonl 中找到该 result 对应的新 label。
    匹配优先级：
    evidence_id > retrieved_pair_id > retrieved_link > retrieved_doi > ev_idx > text > order fallback
    """

    pair_label_index = label_by_pair_and_key.get(pair_id, {})

    candidate_keys = []

    for field in [
        "evidence_id",
        "retrieved_pair_id",
        "retrieved_link",
        "retrieved_doi",
    ]:
        value = res.get(field, None)
        if value is not None and str(value).strip():
            candidate_keys.append((field, str(value).strip()))

    # 如果预测结果里有 ev_idx，也可以直接匹配
    if res.get("ev_idx", None) is not None:
        candidate_keys.append(("ev_idx", str(res.get("ev_idx"))))

    # 文本 fallback
    res_text = make_text_key(get_evidence_text(res))
    if res_text:
        candidate_keys.append(("text", res_text))

    for key in candidate_keys:
        if key in pair_label_index:
            return pair_label_index[key], "matched_by_" + key[0]

    # 最后 fallback：如果预测文件里的 results 顺序和 test_jsonl 的 evidences 顺序完全一致
    order_labels = label_by_pair_and_order.get(pair_id, None)
    if order_labels is not None and rank_idx < len(order_labels):
        return order_labels[rank_idx], "matched_by_order"

    # 如果完全找不到，就保留预测文件原 label
    return normalize_label(res.get("label", False)), "fallback_old_label"


def compute_fusion_bonus(res, query_data, fusion_mode, lam):
    score_lora = float(res.get("score_lora", res.get("score", 0.0)))
    matched_prob = res.get("matched_link_prob")
    pred_query_link_id = query_data.get("pred_query_link_id")

    bonus = 0.0
    eps = 1e-8

    if fusion_mode == "none":
        bonus = 0.0

    elif fusion_mode in ["log_prob", "raw_prob", "logit"]:
        if matched_prob is not None:
            prob = max(float(matched_prob), eps)

            if fusion_mode == "log_prob":
                bonus = lam * math.log(prob)

            elif fusion_mode == "raw_prob":
                bonus = lam * prob

            elif fusion_mode == "logit":
                prob_clip = min(max(prob, eps), 1.0 - eps)
                bonus = lam * math.log(prob_clip / (1.0 - prob_clip))

    elif fusion_mode == "hard_match_bonus":
        retrieved_id = res.get("retrieved_link_id")
        bonus = lam if retrieved_id == pred_query_link_id else 0.0

    else:
        raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

    return score_lora + bonus


def calculate_metrics(
    jsonl_file_path,
    fusion_mode="none",
    lam=0.0,
    label_jsonl_path=None,
):
    k_list = [1, 5, 10, 20, 100]
    metrics_sum = defaultdict(float)
    query_count = 0

    # 读取最新 label
    label_by_pair_and_key = None
    label_by_pair_and_order = None

    if label_jsonl_path is not None:
        label_by_pair_and_key, label_by_pair_and_order = build_label_index(label_jsonl_path)

    label_match_counter = defaultdict(int)

    with open(jsonl_file_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue

            data = json.loads(line)
            results = data.get("results", [])

            if not results:
                continue

            pair_id = data.get("pair_id", f"row_{line_idx}")

            # 重新计算融合分数，并用最新 label 覆盖旧 label
            rescored_results = []
            for rank_idx, res in enumerate(results):
                final_score = compute_fusion_bonus(
                    res=res,
                    query_data=data,
                    fusion_mode=fusion_mode,
                    lam=lam,
                )

                new_res = dict(res)
                new_res["recomputed_score"] = final_score

                if label_jsonl_path is not None:
                    latest_label, match_type = get_latest_label_for_result(
                        res=res,
                        pair_id=pair_id,
                        rank_idx=rank_idx,
                        label_by_pair_and_key=label_by_pair_and_key,
                        label_by_pair_and_order=label_by_pair_and_order,
                    )
                    new_res["label"] = latest_label
                    label_match_counter[match_type] += 1
                else:
                    new_res["label"] = normalize_label(new_res.get("label", False))
                    label_match_counter["use_original_label"] += 1

                rescored_results.append(new_res)

            # 按融合后的分数排序
            rescored_results = sorted(
                rescored_results,
                key=lambda x: x["recomputed_score"],
                reverse=True,
            )

            labels = [1 if res.get("label") else 0 for res in rescored_results]
            total_true = sum(labels)

            if total_true == 0:
                continue

            query_count += 1
            query_metrics = {}

            # ---------------- P@k / Recall@k / Hit@k ----------------
            for k in k_list:
                top_k_labels = labels[:k]
                true_in_top_k = sum(top_k_labels)

                query_metrics[f"P@{k}"] = true_in_top_k / k
                query_metrics[f"Recall@{k}"] = true_in_top_k / total_true
                query_metrics[f"Hit@{k}"] = 1.0 if true_in_top_k > 0 else 0.0

            # ---------------- MRR ----------------
            try:
                first_true_rank = labels.index(1) + 1
                query_metrics["MRR"] = 1.0 / first_true_rank
            except ValueError:
                query_metrics["MRR"] = 0.0

            # ---------------- MAP ----------------
            avg_precision = 0.0
            true_hits = 0
            for i, label in enumerate(labels):
                if label == 1:
                    true_hits += 1
                    avg_precision += true_hits / (i + 1)
            query_metrics["MAP"] = avg_precision / total_true

            # ---------------- R-Precision ----------------
            top_r_labels = labels[:total_true]
            query_metrics["R-Precision"] = sum(top_r_labels) / total_true

            # ---------------- nDCG@10 / nDCG@20 ----------------
            for k_ndcg in [10, 20]:
                top_k_ndcg = labels[:k_ndcg]

                dcg = 0.0
                for i, label in enumerate(top_k_ndcg):
                    if label == 1:
                        dcg += 1.0 / math.log2(i + 2)

                ideal_labels = sorted(labels, reverse=True)[:k_ndcg]
                idcg = 0.0
                for i, label in enumerate(ideal_labels):
                    if label == 1:
                        idcg += 1.0 / math.log2(i + 2)

                query_metrics[f"nDCG@{k_ndcg}"] = (dcg / idcg) if idcg > 0 else 0.0

            for k, v in query_metrics.items():
                metrics_sum[k] += v

    if query_count == 0:
        raise ValueError("没有可评估的 query，query_count == 0。")

    final_metrics = {k: v / query_count for k, v in metrics_sum.items()}
    return final_metrics, query_count, dict(label_match_counter)


def print_metrics(results, count, jsonl_path, fusion_mode, lam, label_jsonl_path, label_match_counter):
    print(f"\n评测完成，共评估了 {count} 条查询。")
    print(f"Input file      : {jsonl_path}")
    print(f"Label file      : {label_jsonl_path if label_jsonl_path is not None else 'Use labels in input file'}")
    print(f"Fusion strategy : {fusion_mode}")
    print(f"Lambda          : {lam}")

    print("\nLabel matching summary:")
    for k, v in sorted(label_match_counter.items(), key=lambda x: x[0]):
        print(f"  {k:<25}: {v}")

    print("=" * 45)
    print(f"{'Metric':<15} | {'Score':<10}")
    print("=" * 45)

    print_order = [
        "Hit@1", "Hit@5", "Hit@10", "Hit@20",
        "P@1", "P@5", "P@10", "P@20",
        "Recall@5", "Recall@10", "Recall@20", "Recall@100",
        "MRR", "MAP", "R-Precision", "nDCG@10", "nDCG@20"
    ]

    for metric_name in print_order:
        if metric_name in results:
            print(f"{metric_name:<15} | {results[metric_name] * 100:.2f}")

    print("=" * 45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="output/report_v4/test_Qwen3-Reranker-8B_pointwise_full.jsonl",
        help="输入的预测结果 jsonl 文件路径"
    )
    parser.add_argument(
        "--label_jsonl",
        type=str,
        default=None,
        help="读取最新 label 的测试集文件，例如 dataset/test_099.jsonl。若不设置，则使用 input_jsonl 内部 label。"
    )
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="log_prob",
        choices=["none", "log_prob", "raw_prob", "logit", "hard_match_bonus"],
        help="融合策略"
    )
    parser.add_argument(
        "--lambda_value",
        type=float,
        default=0.6,
        help="融合系数 lambda"
    )
    args = parser.parse_args()

    try:
        results, count, label_match_counter = calculate_metrics(
            jsonl_file_path=args.input_jsonl,
            fusion_mode=args.fusion_mode,
            lam=args.lambda_value,
            label_jsonl_path=args.label_jsonl,
        )
        print_metrics(
            results=results,
            count=count,
            jsonl_path=args.input_jsonl,
            fusion_mode=args.fusion_mode,
            lam=args.lambda_value,
            label_jsonl_path=args.label_jsonl,
            label_match_counter=label_match_counter,
        )
    except FileNotFoundError as e:
        print(f"错误: 找不到文件 {e.filename}")
    except Exception as e:
        print(f"运行出错: {e}")