#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import math
import argparse
from collections import defaultdict
from typing import Any, Dict, List, Tuple, Optional


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    if path is None:
        return
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_get(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def ensure_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x.strip()
    return str(x).strip()


def normalize_label(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        return x.strip().lower() in {"1", "true", "yes", "y", "positive", "pos"}
    return False


def get_query_text(sample: Dict[str, Any]) -> str:
    return ensure_text(safe_get(sample, ["pair_text", "query"], ""))


def get_pair_id(sample: Dict[str, Any]) -> str:
    pid = safe_get(sample, ["pair_id", "uid", "id"], None)
    if pid is not None and str(pid).strip():
        return str(pid)
    query = get_query_text(sample)
    return query[:80] if query else "unknown_pair"


def get_evidence_list(sample: Dict[str, Any]) -> List[Any]:
    evidences = sample.get("evidences", [])
    if evidences is None:
        return []
    if isinstance(evidences, list):
        return evidences
    return []


def get_evidence_id(ev: Any, idx: int) -> str:
    if isinstance(ev, dict):
        eid = safe_get(ev, ["evidence_id", "uid", "id"], None)
        if eid is not None and str(eid).strip():
            return str(eid)
    return f"evidence_{idx}"


def get_evidence_text(ev: Any) -> str:
    if isinstance(ev, str):
        return ensure_text(ev)
    if not isinstance(ev, dict):
        return ensure_text(ev)

    for key in ["statement", "doc", "text", "original_context", "content", "sentence"]:
        if key in ev and ev[key]:
            return ensure_text(ev[key])
    return ""


def build_gold_from_raw(raw_jsonl: str) -> Dict[str, Dict[str, Any]]:
    raw_samples = read_jsonl(raw_jsonl)
    gold_map = {}

    for sample in raw_samples:
        pair_id = get_pair_id(sample)
        query = get_query_text(sample)
        evidences = get_evidence_list(sample)

        evidence_map = {}
        evidence_order = []

        for idx, ev in enumerate(evidences):
            eid = get_evidence_id(ev, idx)
            label = False
            if isinstance(ev, dict):
                label = normalize_label(ev.get("label", False))
            text = get_evidence_text(ev)

            evidence_map[eid] = {
                "evidence_id": eid,
                "label": label,
                "text": text,
                "raw": ev,
                "orig_index": idx,
            }
            evidence_order.append(eid)

        gold_map[pair_id] = {
            "pair_id": pair_id,
            "query": query,
            "evidence_map": evidence_map,
            "evidence_order": evidence_order,
        }

    return gold_map


def build_cluster_score_map(pred_item: Dict[str, Any]) -> Dict[int, float]:
    score_map = {}
    for c in pred_item.get("all_cluster_assignments", []):
        cid = c.get("cluster_id", None)
        score = c.get("cluster_score", None)
        if cid is None or score is None:
            continue
        try:
            score_map[int(cid)] = float(score)
        except Exception:
            continue
    return score_map


def build_evidence_debug_map(pred_item: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    debug_map = {}
    for row in pred_item.get("evidence_debug", []):
        eid = row.get("evidence_id", None)
        if eid is None:
            continue
        debug_map[str(eid)] = row
    return debug_map


def reconstruct_ranked_results(
    pred_item: Dict[str, Any],
    gold_item: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    依据当前 cluster 输出重建一个全量排序列表。
    排序规则：
      1) 预测正簇优先
      2) cluster_score 降序
      3) query_similarity 降序
      4) 原始顺序升序
    """
    pred_cluster_id = pred_item.get("pred_cluster_id", None)
    selected_evidence_ids = set(map(str, pred_item.get("selected_evidence_ids", [])))

    cluster_score_map = build_cluster_score_map(pred_item)
    debug_map = build_evidence_debug_map(pred_item)

    evidence_order = gold_item["evidence_order"]
    evidence_map = gold_item["evidence_map"]

    ranked = []

    for eid in evidence_order:
        gold_ev = evidence_map[eid]
        dbg = debug_map.get(eid, {})

        cluster_id = dbg.get("cluster_id", None)
        try:
            cluster_id = int(cluster_id) if cluster_id is not None else None
        except Exception:
            cluster_id = None

        query_similarity = dbg.get("query_similarity", None)
        try:
            query_similarity = float(query_similarity) if query_similarity is not None else -1e9
        except Exception:
            query_similarity = -1e9

        cluster_score = cluster_score_map.get(cluster_id, -1e9)

        is_pred_cluster = False
        if pred_cluster_id is not None and cluster_id is not None:
            is_pred_cluster = (int(cluster_id) == int(pred_cluster_id))
        elif eid in selected_evidence_ids:
            is_pred_cluster = True

        ranked.append({
            "evidence_id": eid,
            "label": bool(gold_ev["label"]),
            "text": gold_ev["text"],
            "orig_index": int(gold_ev["orig_index"]),
            "cluster_id": cluster_id,
            "cluster_score": float(cluster_score),
            "query_similarity": float(query_similarity),
            "is_pred_cluster": bool(is_pred_cluster),
        })

    ranked.sort(
        key=lambda x: (
            1 if x["is_pred_cluster"] else 0,
            x["cluster_score"],
            x["query_similarity"],
            -x["orig_index"],   # reverse=True 下，想让 orig_index 小的更靠前
        ),
        reverse=True,
    )

    # 赋一个单调递减 score，方便兼容老格式 results 排序
    total = len(ranked)
    for i, item in enumerate(ranked):
        item["rank"] = i + 1
        item["score"] = float(total - i)

    # 预测簇层面的指标
    selected = [x for x in ranked if x["is_pred_cluster"]]
    total_true = sum(1 for x in ranked if x["label"])
    selected_true = sum(1 for x in selected if x["label"])
    selected_size = len(selected)

    cluster_precision = selected_true / selected_size if selected_size > 0 else 0.0
    cluster_recall = selected_true / total_true if total_true > 0 else 0.0
    cluster_f1 = (
        2 * cluster_precision * cluster_recall / (cluster_precision + cluster_recall)
        if (cluster_precision + cluster_recall) > 0 else 0.0
    )
    cluster_hit = 1.0 if selected_true > 0 else 0.0

    cluster_metrics = {
        "ClusterPrecision": cluster_precision,
        "ClusterRecall": cluster_recall,
        "ClusterF1": cluster_f1,
        "ClusterHit": cluster_hit,
        "SelectedClusterSize": float(selected_size),
        "SelectedClusterTrueCount": float(selected_true),
    }

    return ranked, cluster_metrics


def calc_metrics_from_ranked_results(
    ranked_results: List[Dict[str, Any]],
    k_list: List[int],
) -> Dict[str, float]:
    labels = [1 if x["label"] else 0 for x in ranked_results]
    total_true = sum(labels)

    if total_true == 0:
        return {}

    metrics = {}

    # P@k / Recall@k / Hit@k
    for k in k_list:
        top_k = labels[:k]
        true_in_top_k = sum(top_k)

        metrics[f"P@{k}"] = true_in_top_k / k
        metrics[f"Recall@{k}"] = true_in_top_k / total_true
        metrics[f"Hit@{k}"] = 1.0 if true_in_top_k > 0 else 0.0

    # MRR
    try:
        first_true_rank = labels.index(1) + 1
        metrics["MRR"] = 1.0 / first_true_rank
    except ValueError:
        metrics["MRR"] = 0.0

    # MAP
    avg_precision = 0.0
    true_hits = 0
    for i, label in enumerate(labels):
        if label == 1:
            true_hits += 1
            avg_precision += true_hits / (i + 1)
    metrics["MAP"] = avg_precision / total_true

    # R-Precision
    top_r = labels[:total_true]
    metrics["R-Precision"] = sum(top_r) / total_true

    # nDCG@20
    k_ndcg = 20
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

    metrics["nDCG@20"] = (dcg / idcg) if idcg > 0 else 0.0

    return metrics


def evaluate(
    pred_jsonl: str,
    raw_jsonl: str,
    save_converted_jsonl: Optional[str] = None,
    save_per_query_jsonl: Optional[str] = None,
) -> Tuple[Dict[str, float], int, int]:
    k_list = [1, 5, 10, 20, 100]

    gold_map = build_gold_from_raw(raw_jsonl)
    pred_items = read_jsonl(pred_jsonl)

    metrics_sum = defaultdict(float)
    query_count = 0
    missing_gold = 0

    converted_rows = []
    per_query_rows = []

    for pred_item in pred_items:
        pair_id = get_pair_id(pred_item)

        if pair_id not in gold_map:
            missing_gold += 1
            continue

        gold_item = gold_map[pair_id]
        ranked_results, cluster_metrics = reconstruct_ranked_results(pred_item, gold_item)

        query_metrics = calc_metrics_from_ranked_results(ranked_results, k_list)
        if not query_metrics:
            continue

        query_metrics.update(cluster_metrics)

        query_count += 1
        for k, v in query_metrics.items():
            metrics_sum[k] += v

        converted_rows.append({
            "pair_id": pair_id,
            "query": gold_item["query"],
            "results": [
                {
                    "evidence_id": x["evidence_id"],
                    "label": x["label"],
                    "score": x["score"],
                    "rank": x["rank"],
                    "cluster_id": x["cluster_id"],
                    "cluster_score": x["cluster_score"],
                    "query_similarity": x["query_similarity"],
                    "is_pred_cluster": x["is_pred_cluster"],
                    "text": x["text"],
                }
                for x in ranked_results
            ]
        })

        per_query_rows.append({
            "pair_id": pair_id,
            "query": gold_item["query"],
            "metrics": query_metrics,
            "pred_cluster_id": pred_item.get("pred_cluster_id", None),
            "selected_evidence_ids": pred_item.get("selected_evidence_ids", []),
        })

    final_metrics = {k: v / query_count for k, v in metrics_sum.items()} if query_count > 0 else {}

    if save_converted_jsonl:
        write_jsonl(save_converted_jsonl, converted_rows)

    if save_per_query_jsonl:
        write_jsonl(save_per_query_jsonl, per_query_rows)

    return final_metrics, query_count, missing_gold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_jsonl", type=str, default="output/test_specter2_contrastive_v1.jsonl")
    parser.add_argument("--raw_jsonl", type=str, default="dataset/test.jsonl")
    parser.add_argument("--save_converted_jsonl", type=str, default=None,
                        help="导出重建后的 results 格式 jsonl，便于兼容旧脚本")
    parser.add_argument("--save_per_query_jsonl", type=str, default=None,
                        help="导出每条 query 的详细指标")
    args = parser.parse_args()

    try:
        results, count, missing_gold = evaluate(
            pred_jsonl=args.pred_jsonl,
            raw_jsonl=args.raw_jsonl,
            save_converted_jsonl=args.save_converted_jsonl,
            save_per_query_jsonl=args.save_per_query_jsonl,
        )

        print(f"评测完成，共评估了 {count} 条查询。")
        print(f"未在 raw_jsonl 中找到对应 gold 的预测条数: {missing_gold}\n")

        print("=" * 50)
        print(f"{'Metric':<22} | {'Score':<10}")
        print("=" * 50)

        print_order = [
            "Hit@1", "Hit@5", "Hit@10", "Hit@20",
            "P@1", "P@5", "P@10", "P@20",
            "Recall@5", "Recall@10", "Recall@20", "Recall@100",
            "MRR", "MAP", "R-Precision", "nDCG@20",
            "ClusterHit", "ClusterPrecision", "ClusterRecall", "ClusterF1",
            "SelectedClusterSize", "SelectedClusterTrueCount",
        ]

        for metric_name in print_order:
            if metric_name in results:
                if metric_name in {"SelectedClusterSize", "SelectedClusterTrueCount"}:
                    print(f"{metric_name:<22} | {results[metric_name]:.4f}")
                else:
                    print(f"{metric_name:<22} | {results[metric_name] * 100:.2f}")

        print("=" * 50)

    except FileNotFoundError as e:
        print(f"错误: 文件不存在 - {e}")
    except Exception as e:
        print(f"错误: 评测失败 - {repr(e)}")


if __name__ == "__main__":
    main()