import json
import math
import copy
from typing import List, Dict, Any, Tuple


def compute_metrics(sorted_labels: List[bool], num_relevant: int, k: int = 20) -> Dict[str, float]:
    """计算单个 Query 的检索指标"""
    if num_relevant == 0:
        return {"recall@20": 0.0, "map": 0.0, "r_precision": 0.0, "ndcg@20": 0.0}

    # Recall@20
    hits_at_k = sum(sorted_labels[:k])
    recall_at_k = hits_at_k / num_relevant

    # AP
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


def safe_log(x: float, eps: float = 1e-8) -> float:
    return math.log(max(x, eps))


def safe_logit(x: float, eps: float = 1e-8) -> float:
    x = min(max(x, eps), 1.0 - eps)
    return math.log(x / (1.0 - x))


def zscore(values: List[float]) -> List[float]:
    if not values:
        return values
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(var)
    if std < 1e-12:
        return [0.0 for _ in values]
    return [(v - mean) / std for v in values]


def minmax_norm(values: List[float]) -> List[float]:
    if not values:
        return values
    vmin, vmax = min(values), max(values)
    if abs(vmax - vmin) < 1e-12:
        return [0.0 for _ in values]
    return [(v - vmin) / (vmax - vmin) for v in values]


def get_target_prob(res: Dict[str, Any]) -> float:
    return float(res.get("target_link_prob", 0.0))


def get_lora_score(res: Dict[str, Any]) -> float:
    return float(res.get("score_lora", 0.0))


def get_yes_prob(res: Dict[str, Any]) -> float:
    return float(res.get("yes_prob", 0.0))


def get_no_prob(res: Dict[str, Any]) -> float:
    return float(res.get("no_prob", 0.0))


def get_link_margin(res: Dict[str, Any]) -> float:
    """
    margin = p(target_link) - max(other link probs)
    """
    probs = res.get("link_probs", None)
    target_id = res.get("target_link_id", None)
    if probs is None or target_id is None or not (0 <= target_id < len(probs)):
        return 0.0
    target_p = float(probs[target_id])
    other_max = max(float(p) for i, p in enumerate(probs) if i != target_id)
    return target_p - other_max


def get_entropy(res: Dict[str, Any], eps: float = 1e-12) -> float:
    probs = res.get("link_probs", None)
    if not probs:
        return 0.0
    ent = 0.0
    for p in probs:
        p = max(float(p), eps)
        ent -= p * math.log(p)
    return ent


def compute_rank_map(sorted_items: List[Dict[str, Any]]) -> Dict[int, int]:
    """
    返回对象 id -> rank(从1开始)
    """
    rank_map = {}
    for i, item in enumerate(sorted_items, start=1):
        rank_map[id(item)] = i
    return rank_map


def score_results(results: List[Dict[str, Any]], method: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    根据 method 和 params 计算每个结果的 fused_score，并返回排序后的新列表
    """
    results = copy.deepcopy(results)

    # 预先提取 query 内统计量（用于标准化类方法）
    lora_scores = [get_lora_score(r) for r in results]
    target_probs = [get_target_prob(r) for r in results]
    link_margins = [get_link_margin(r) for r in results]
    yes_no_margins = [get_yes_prob(r) - get_no_prob(r) for r in results]

    lora_z = zscore(lora_scores)
    prob_z = zscore(target_probs)
    margin_z = zscore(link_margins)
    yesno_z = zscore(yes_no_margins)

    lora_mm = minmax_norm(lora_scores)
    prob_mm = minmax_norm(target_probs)
    margin_mm = minmax_norm(link_margins)

    # 为 RRF 准备 rank
    sorted_by_lora = sorted(results, key=lambda x: get_lora_score(x), reverse=True)
    sorted_by_prob = sorted(results, key=lambda x: get_target_prob(x), reverse=True)
    sorted_by_margin = sorted(results, key=lambda x: get_link_margin(x), reverse=True)

    rank_lora = compute_rank_map(sorted_by_lora)
    rank_prob = compute_rank_map(sorted_by_prob)
    rank_margin = compute_rank_map(sorted_by_margin)

    lam = float(params.get("lam", 0.0))
    tau = float(params.get("tau", 0.0))
    k_rrf = int(params.get("k_rrf", 60))
    alpha = float(params.get("alpha", 1.0))

    for idx, res in enumerate(results):
        s_lora = get_lora_score(res)
        p = get_target_prob(res)
        logp = safe_log(p)
        logitp = safe_logit(p)
        m = get_link_margin(res)
        ym = get_yes_prob(res) - get_no_prob(res)
        ent = get_entropy(res)

        fused = s_lora

        if method == "lora_only":
            fused = s_lora

        elif method == "raw_prob":
            fused = s_lora + lam * p

        elif method == "log_prob":
            fused = s_lora + lam * logp

        elif method == "logit_prob":
            fused = s_lora + lam * logitp

        elif method == "margin":
            fused = s_lora + lam * m

        elif method == "yesno_margin":
            # yes/no 也可能反映“这个证据是否有用”
            fused = s_lora + lam * ym

        elif method == "threshold_bonus":
            fused = s_lora + (lam if p >= tau else 0.0)

        elif method == "threshold_margin_bonus":
            fused = s_lora + (lam if m >= tau else 0.0)

        elif method == "gated_prob":
            fused = s_lora + (lam * p if m >= tau else 0.0)

        elif method == "gated_logit":
            fused = s_lora + (lam * logitp if m >= tau else 0.0)

        elif method == "zscore_sum":
            fused = lora_z[idx] + lam * prob_z[idx]

        elif method == "zscore_margin":
            fused = lora_z[idx] + lam * margin_z[idx]

        elif method == "minmax_sum":
            fused = lora_mm[idx] + lam * prob_mm[idx]

        elif method == "minmax_margin":
            fused = lora_mm[idx] + lam * margin_mm[idx]

        elif method == "confidence_penalty_entropy":
            # 置信度越高，熵越低。这里奖励低熵目标类型分布
            fused = s_lora + lam * (p - tau * ent)

        elif method == "rrf_prob":
            r1 = rank_lora[id(res)]
            r2 = rank_prob[id(res)]
            fused = 1.0 / (k_rrf + r1) + alpha / (k_rrf + r2)

        elif method == "rrf_margin":
            r1 = rank_lora[id(res)]
            r2 = rank_margin[id(res)]
            fused = 1.0 / (k_rrf + r1) + alpha / (k_rrf + r2)

        else:
            raise ValueError(f"Unknown method: {method}")

        res["fused_score"] = fused

    return sorted(results, key=lambda x: x["fused_score"], reverse=True)


def evaluate_method(data: List[Dict[str, Any]], method: str, params: Dict[str, Any], topk: int = 20) -> Tuple[int, Dict[str, float]]:
    total_metrics = {"recall@20": 0.0, "map": 0.0, "r_precision": 0.0, "ndcg@20": 0.0}
    valid_queries = 0

    for query_data in data:
        results = query_data.get("results", [])
        num_relevant = sum(1 for r in results if r.get("label") is True)

        if num_relevant == 0 or not results:
            continue

        valid_queries += 1
        sorted_results = score_results(results, method, params)
        sorted_labels = [r.get("label") is True for r in sorted_results]
        metrics = compute_metrics(sorted_labels, num_relevant, k=topk)

        for k, v in metrics.items():
            total_metrics[k] += v

    if valid_queries == 0:
        return 0, {k: 0.0 for k in total_metrics}

    avg_metrics = {k: v / valid_queries for k, v in total_metrics.items()}
    return valid_queries, avg_metrics


def pretty_print_result(name: str, params: Dict[str, Any], metrics: Dict[str, float]):
    param_str = ", ".join(f"{k}={v}" for k, v in params.items())
    print(
        f"{name:<24} | {param_str:<28} | "
        f"R@20={metrics['recall@20']:.4f} | "
        f"MAP={metrics['map']:.4f} | "
        f"R-Prec={metrics['r_precision']:.4f} | "
        f"NDCG@20={metrics['ndcg@20']:.4f}"
    )


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def main():
    input_file = "output/test_qwen3_reranker_4b_link_classifier_checkpoint-4500.jsonl"
    data = load_jsonl(input_file)
    print(f"Loaded {len(data)} queries for evaluation.\n")

    # baseline
    valid_queries, metrics = evaluate_method(data, "lora_only", {}, topk=20)
    print("=== Baseline ===")
    pretty_print_result("lora_only", {}, metrics)
    print()

    # 1) score-level fusion
    print("=== Score-level fusion ===")
    for lam in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
        _, metrics = evaluate_method(data, "raw_prob", {"lam": lam}, topk=20)
        pretty_print_result("raw_prob", {"lam": lam}, metrics)

    print()
    for lam in [0.05, 0.1, 0.2, 0.5, 1.0]:
        _, metrics = evaluate_method(data, "log_prob", {"lam": lam}, topk=20)
        pretty_print_result("log_prob", {"lam": lam}, metrics)

    print()
    for lam in [0.05, 0.1, 0.2, 0.5, 1.0]:
        _, metrics = evaluate_method(data, "logit_prob", {"lam": lam}, topk=20)
        pretty_print_result("logit_prob", {"lam": lam}, metrics)

    print()
    for lam in [0.1, 0.2, 0.5, 1.0, 2.0]:
        _, metrics = evaluate_method(data, "margin", {"lam": lam}, topk=20)
        pretty_print_result("margin", {"lam": lam}, metrics)

    print()
    for lam in [0.1, 0.2, 0.5, 1.0]:
        _, metrics = evaluate_method(data, "yesno_margin", {"lam": lam}, topk=20)
        pretty_print_result("yesno_margin", {"lam": lam}, metrics)

    # 2) threshold / gated
    print("\n=== Threshold / gated fusion ===")
    for tau in [0.5, 0.6, 0.7, 0.8, 0.9]:
        for lam in [0.1, 0.2, 0.5, 1.0]:
            _, metrics = evaluate_method(data, "threshold_bonus", {"lam": lam, "tau": tau}, topk=20)
            pretty_print_result("threshold_bonus", {"lam": lam, "tau": tau}, metrics)

    print()
    for tau in [0.0, 0.1, 0.2, 0.3]:
        for lam in [0.1, 0.2, 0.5, 1.0]:
            _, metrics = evaluate_method(data, "threshold_margin_bonus", {"lam": lam, "tau": tau}, topk=20)
            pretty_print_result("th_margin_bonus", {"lam": lam, "tau": tau}, metrics)

    print()
    for tau in [0.0, 0.05, 0.1, 0.2]:
        for lam in [0.1, 0.2, 0.5, 1.0]:
            _, metrics = evaluate_method(data, "gated_prob", {"lam": lam, "tau": tau}, topk=20)
            pretty_print_result("gated_prob", {"lam": lam, "tau": tau}, metrics)

    print()
    for tau in [0.0, 0.05, 0.1, 0.2]:
        for lam in [0.1, 0.2, 0.5, 1.0]:
            _, metrics = evaluate_method(data, "gated_logit", {"lam": lam, "tau": tau}, topk=20)
            pretty_print_result("gated_logit", {"lam": lam, "tau": tau}, metrics)

    # 3) normalized fusion
    print("\n=== Query-wise normalized fusion ===")
    for lam in [0.25, 0.5, 1.0, 2.0]:
        _, metrics = evaluate_method(data, "zscore_sum", {"lam": lam}, topk=20)
        pretty_print_result("zscore_sum", {"lam": lam}, metrics)

    print()
    for lam in [0.25, 0.5, 1.0, 2.0]:
        _, metrics = evaluate_method(data, "zscore_margin", {"lam": lam}, topk=20)
        pretty_print_result("zscore_margin", {"lam": lam}, metrics)

    print()
    for lam in [0.25, 0.5, 1.0, 2.0]:
        _, metrics = evaluate_method(data, "minmax_sum", {"lam": lam}, topk=20)
        pretty_print_result("minmax_sum", {"lam": lam}, metrics)

    print()
    for lam in [0.25, 0.5, 1.0, 2.0]:
        _, metrics = evaluate_method(data, "minmax_margin", {"lam": lam}, topk=20)
        pretty_print_result("minmax_margin", {"lam": lam}, metrics)

    # 4) RRF
    print("\n=== Rank fusion (RRF) ===")
    for alpha in [0.25, 0.5, 1.0, 2.0]:
        _, metrics = evaluate_method(data, "rrf_prob", {"alpha": alpha, "k_rrf": 60}, topk=20)
        pretty_print_result("rrf_prob", {"alpha": alpha, "k_rrf": 60}, metrics)

    print()
    for alpha in [0.25, 0.5, 1.0, 2.0]:
        _, metrics = evaluate_method(data, "rrf_margin", {"alpha": alpha, "k_rrf": 60}, topk=20)
        pretty_print_result("rrf_margin", {"alpha": alpha, "k_rrf": 60}, metrics)


if __name__ == "__main__":
    main()