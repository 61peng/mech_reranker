#!/usr/bin/env python3
"""PSPP-shortcut controls from a saved gate-model run.

Reads a saved gate-model jsonl and does not rerun the model.
Queries may have different candidate counts.

Ranking and uncertainty match ``pipeline/eval/eval/eval_02_reranking_same_pspp.py`` /
``pipeline/eval/eval_rerank_bootstrap.py``: stable score ties, then
query-level bootstrap via ``utils.rerank_metrics``. Same-PSPP pools are
not evaluated here (use ``eval_02_reranking_same_pspp.py``).

Controls
  no_fusion       score_lora, fusion off (or ``--listwise-pred`` if set)
  full            saved final_score (adapted reranker + PSPP fusion)
  text_only       first-stage retrieved_score
  pspp_only       rank by p_q(c_e); stable ties
  shuffled        one seeded permute of evidence types per query, then fuse
  random          one seeded redraw from the test-pool type marginal, then fuse
  oracle_smooth   gold-type distribution, p(gold)=0.9, remainder uniform
  oracle_floor    gold-type distribution with the inference floor 1e-8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.rerank_metrics import (  # noqa: E402
    METRIC_ORDER,
    bootstrap_metric_summary,
    format_pct,
    load_metric_matrix,
    metric_matrix_from_rows,
    metrics_for_labels,
    print_bootstrap_summary,
    save_bootstrap_artifacts,
)

EPS = 1e-8
SEED = 0
N_BOOT = 1000
ORACLE_GOLD_MASS = 0.9
SHOW = ["Hit@1", "MRR", "MAP", "R-Precision", "nDCG@10", "nDCG@20"]
DEFAULT_LABEL2ID = {
    "Structure → Property": 0,
    "Processing → Structure": 1,
    "Property → Performance": 2,
    "Processing → Property": 3,
    "Structure → Structure": 4,
    "Processing → Performance": 5,
    "Structure → Performance": 6,
}
CONDITION_LABELS = {
    "full": "Full fusion",
    "no_fusion": "No fusion",
    "text_only": "Retrieval score only",
    "pspp_only": "PSPP only",
    "shuffled": "Shuffled PSPP",
    "random": "Random PSPP",
    "oracle_smooth": "Oracle (gold type 0.9)",
    "oracle_floor": "Oracle (floor 1e-8)",
}


def _consistent(values, name):
    if not values:
        raise ValueError(f"{name} is missing from both the meta file and the jsonl")
    first = values[0]
    if any(value != first for value in values):
        raise ValueError(f"{name} is not the same on every query")
    return first


def load_records(path, meta_path):
    if meta_path and os.path.isfile(meta_path):
        meta = json.load(open(meta_path, encoding="utf-8"))
    else:
        meta = {}
    label2id = meta.get("label2id") or dict(DEFAULT_LABEL2ID)
    n_class = len(label2id)
    labels, score_lora, retrieved, final, bonus, link_id = [], [], [], [], [], []
    evidence_ids = []
    gold_id = []
    probs = []
    pred_match = 0
    lambdas = []
    modes = []
    max_gap = 0.0
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            evs = rec["results"]
            if not evs:
                raise ValueError(f"query {rec.get('pair_id')} has no candidates")
            n += 1
            pred_match += int(rec.get("pred_query_link") == rec.get("query_link"))
            gold_id.append(label2id.get(rec["query_link"], -1))
            row_probs = rec["query_link_probs"]
            if len(row_probs) != n_class:
                raise ValueError("query_link_probs length does not match the label map")
            probs.append(row_probs)
            if "lambda_fusion" in rec:
                lambdas.append(float(rec["lambda_fusion"]))
            if "fusion_mode" in rec:
                modes.append(rec["fusion_mode"])
            m = len(evs)
            lab = np.zeros(m, dtype=np.int8)
            lora = np.zeros(m, dtype=np.float64)
            ret = np.zeros(m, dtype=np.float64)
            fin = np.zeros(m, dtype=np.float64)
            bon = np.zeros(m, dtype=np.float64)
            lids = np.full(m, -1, dtype=np.int16)
            eids = []
            for j, ev in enumerate(evs):
                lab[j] = 1 if ev["label"] else 0
                lora[j] = ev["score_lora"]
                ret[j] = ev["retrieved_score"]
                fin[j] = ev["final_score"]
                bon[j] = ev["link_bonus"]
                lids[j] = label2id.get(ev["retrieved_link"], -1)
                eids.append(ev.get("evidence_id", j))
                max_gap = max(max_gap, abs(ev["final_score"] - (ev["score_lora"] + ev["link_bonus"])))
            labels.append(lab)
            score_lora.append(lora)
            retrieved.append(ret)
            final.append(fin)
            bonus.append(bon)
            link_id.append(lids)
            evidence_ids.append(eids)

    if n == 0:
        raise ValueError(f"no queries in {path}")
    if max_gap > 1e-6:
        raise ValueError(f"final_score does not match score_lora + link_bonus (gap {max_gap})")
    gold_id = np.asarray(gold_id, dtype=np.int16)
    if np.any(gold_id < 0):
        raise ValueError("a query type is outside the 7-way label map")

    meta = dict(meta)
    if "lambda_fusion" not in meta:
        meta["lambda_fusion"] = _consistent(lambdas, "lambda_fusion")
    if "fusion_mode" not in meta:
        meta["fusion_mode"] = _consistent(modes, "fusion_mode")

    return {
        "meta": meta,
        "label2id": label2id,
        "labels": labels,
        "score_lora": score_lora,
        "retrieved": retrieved,
        "final": final,
        "bonus": bonus,
        "link_id": link_id,
        "evidence_ids": evidence_ids,
        "gold_id": gold_id,
        "probs": np.asarray(probs, dtype=np.float64),
        "pred_match": pred_match,
    }


def fuse(score_lora, link_id, prob_row, lambda_):
    """Same rule as run_mech_ranker.fuse_score: unknown types get bonus 0."""
    out = score_lora.copy()
    known = link_id >= 0
    if not np.any(known):
        return out
    p = np.maximum(prob_row[link_id[known]], EPS)
    out[known] = score_lora[known] + lambda_ * np.log(p)
    return out


def stable_order_labels(scores, labels, evidence_ids):
    """Rank by score; ties break by evidence_id (not retrieval / file order)."""
    # None sorts last; otherwise lexicographic / numeric via string key.
    tie = np.array(
        [(eid is None, "" if eid is None else str(eid)) for eid in evidence_ids],
        dtype=[("missing", "bool"), ("key", "U128")],
    )
    order = np.lexsort((tie["key"], tie["missing"], -np.asarray(scores, dtype=np.float64)))
    return labels[order].tolist()


def query_metric_rows(labels, scores, evidence_ids):
    rows = []
    for y, s, eids in zip(labels, scores, evidence_ids):
        metrics = metrics_for_labels(stable_order_labels(s, y, eids))
        if metrics is not None:
            rows.append(metrics)
    return rows


def bootstrap_condition(labels, scores, evidence_ids, n_boot, seed):
    matrix = metric_matrix_from_rows(query_metric_rows(labels, scores, evidence_ids))
    summary, samples = bootstrap_metric_summary(matrix, n_boot=n_boot, seed=seed)
    return {
        "n_queries": int(matrix.shape[0]),
        "metrics": summary,
        "samples": samples,
    }


def type_marginal(link_id):
    flat = np.concatenate(link_id)
    n = flat.shape[0]
    counts = {}
    for value in range(-1, int(flat.max()) + 1):
        c = int(np.sum(flat == value))
        if c:
            counts[value] = c
    ids = np.array(sorted(counts), dtype=np.int16)
    p = np.array([counts[int(i)] / n for i in ids], dtype=np.float64)
    return ids, p, counts, n


def oracle_probs(gold_id, n_class, kind):
    probs = np.full(n_class, EPS if kind == "floor" else (1.0 - ORACLE_GOLD_MASS) / (n_class - 1))
    if kind == "floor":
        probs[gold_id] = 1.0 - (n_class - 1) * EPS
    else:
        probs[gold_id] = ORACLE_GOLD_MASS
    return probs


def fmt_cell(block, name):
    stats = block["metrics"][name]
    return f"{format_pct(stats['point'])} ± {format_pct(stats['boot_std'])}"


def write_summary_md(path, result, order, show):
    n = result["n_queries"]
    lengths = result["candidate_lengths"]
    length_note = (
        f"Every query has {lengths[0]} candidates."
        if lengths[0] == lengths[1]
        else f"Queries have {lengths[0]}–{lengths[1]} candidates; equal length is not required."
    )
    listwise_note = ""
    if result.get("listwise_pred"):
        listwise_note = (
            f"The \"No fusion\" row comes from a dedicated listwise prediction `{result['listwise_pred']}`"
            f" (score_key=`{result['listwise_score_key']}`)."
            " \"Full fusion\" ranks by final_score from the gate file;"
            " Shuffled / Random / Oracle recompute fusion scores on score_lora before ranking."
        )
    lines = [
        "# PSPP shortcut controls",
        "",
        f"{n} queries, {result['n_candidates']} candidates, {result['n_positives']} positives. "
        f"{length_note} "
        f"Predicted query type matches gold for {result['pred_match']}/{n} queries. "
        f"Fusion is score_lora + {result['lambda_fusion']} * log(p), probability floor {EPS:g}.",
        "",
        f"Ranking is by descending score, ties broken by evidence_id (avoids retrieval order in the gate file). "
        f"Uncertainty is boot_std / 95% CI from {result['n_boot']} query bootstraps (seed={result['seed']}). "
        "Shuffled PSPP and random PSPP each use one fixed random assignment (same seed), then query bootstrap. "
        f"{listwise_note}",
        "",
        "Shuffled PSPP permutes existing Links within each query, preserving per-type counts. "
        "Random PSPP redraws each candidate from the test-pool type marginal and does not keep the query's original type counts.",
        "",
    ]
    if "text_only" in order:
        lines += [
            "Retrieval-score-only Hit@1 and MRR stay at 100 because the highest first-stage score in each query is shared only by positives. "
            "R-Precision and nDCG still see ranking after that tie.",
            "",
        ]
    lines += [
        "| Condition | " + " | ".join(show) + " | n |",
        "| --- | " + " | ".join(["---"] * len(show)) + " | --- |",
    ]
    for name in order:
        block = result["rows"][name]
        cells = " | ".join(fmt_cell(block, metric) for metric in show)
        lines.append(f"| {CONDITION_LABELS[name]} | {cells} | {block['n_queries']} |")

    bonus = result["observed_link_bonus"]
    oracle = result["oracle"]
    lines += [
        "",
        f"Oracle (gold type 0.9) places mass {ORACLE_GOLD_MASS} on the true type, "
        f"and {oracle['smooth_other_mass']:.4f} on each other type "
        f"(wrong-type bonus {oracle['smooth_wrong_type_bonus']:.2f}). "
        f"Oracle (floor {EPS:g}) uses that floor for other types "
        f"(wrong-type bonus {oracle['floor_wrong_type_bonus']:.2f}). "
        f"Observed Link bonus 5/50/95 percentiles are "
        f"{bonus['p05']:.2f} / {bonus['p50']:.2f} / {bonus['p95']:.2f}. "
        "The floor oracle's penalty exceeds the observed bonus range, so it ranks mainly by type match. "
        "Neither oracle is an upper bound: cross-type evidence can still be relevant.",
        "",
        f"PSPP-only averages {result['pspp_only_ties']['mean_unique_scores_per_query']:.1f} distinct scores per query; "
        f"{result['pspp_only_ties']['queries_with_tied_top_score']}/{n} queries have a tied top score.",
        "",
        "A drop under shuffled or random assignment shows that real type metadata is informative. "
        "That alone does not show that the model uses mechanism content.",
        "",
        "For Same-PSPP pools, evaluate separately with ``pipeline/eval/eval/eval_02_reranking_same_pspp.py``.",
        "",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/analysis/02_reranking_pspp_shortcut/test_Qwen3-Reranker-0.6B_query_link_gate_2300.jsonl",
    )
    parser.add_argument("--meta", default="")
    parser.add_argument(
        "--listwise-pred",
        default="",
        help="Optional dedicated listwise jsonl for the no_fusion / Listwise row "
        "(e.g. test_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl).",
    )
    parser.add_argument(
        "--listwise-score-key",
        default="",
        help="Score field for --listwise-pred. Empty uses the usual auto preference.",
    )
    parser.add_argument("--output-dir", default="data/analysis/02_reranking_pspp_shortcut")
    parser.add_argument("--tag", default="", help="Suffix for the written summary, e.g. old_labels")
    parser.add_argument("--skip-text", action="store_true")
    parser.add_argument("--n_boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    meta_path = args.meta or args.input.replace(".jsonl", "_meta.json")
    data = load_records(args.input, meta_path)
    labels = data["labels"]
    link_id = data["link_id"]
    evidence_ids = data["evidence_ids"]
    gold_id = data["gold_id"]
    probs = data["probs"]
    lambda_ = float(data["meta"]["lambda_fusion"])
    n_class = len(data["label2id"])
    n = len(labels)
    lengths = [len(row) for row in labels]
    n_candidates = int(sum(lengths))
    n_positives = int(sum(int(row.sum()) for row in labels))
    rebuild_gap = 0.0
    for i in range(n):
        rebuilt = fuse(data["score_lora"][i], link_id[i], probs[i], lambda_)
        rebuild_gap = max(rebuild_gap, float(np.max(np.abs(rebuilt - data["final"][i]))))
    if rebuild_gap > 1e-5:
        raise ValueError(f"recomputed fusion disagrees with saved final_score by {rebuild_gap}")

    ids, marginal, counts, n_items = type_marginal(link_id)
    id_to_name = {v: k for k, v in data["label2id"].items()}
    marginal_named = []
    for value, p in zip(ids.tolist(), marginal.tolist()):
        name = "out_of_vocab" if value < 0 else id_to_name[value]
        marginal_named.append({"type": name, "count": counts[value], "prob": p})

    rows = {}
    samples = {}

    if args.listwise_pred:
        matrix = load_metric_matrix(args.listwise_pred, score_key=args.listwise_score_key)
        summary, samp = bootstrap_metric_summary(matrix, n_boot=args.n_boot, seed=args.seed)
        rows["no_fusion"] = {"n_queries": int(matrix.shape[0]), "metrics": summary}
        samples["no_fusion"] = samp
    else:
        # Same path as eval_rerank / eval_rerank_bootstrap on score_lora.
        matrix = load_metric_matrix(args.input, score_key="score_lora")
        summary, samp = bootstrap_metric_summary(matrix, n_boot=args.n_boot, seed=args.seed)
        rows["no_fusion"] = {"n_queries": int(matrix.shape[0]), "metrics": summary}
        samples["no_fusion"] = samp

    # Fused prediction must rank by saved final_score (not score_lora).
    matrix = load_metric_matrix(args.input, score_key="final_score")
    summary, samp = bootstrap_metric_summary(matrix, n_boot=args.n_boot, seed=args.seed)
    rows["full"] = {"n_queries": int(matrix.shape[0]), "metrics": summary}
    samples["full"] = samp

    if not args.skip_text:
        matrix = load_metric_matrix(args.input, score_key="retrieved_score")
        summary, samp = bootstrap_metric_summary(matrix, n_boot=args.n_boot, seed=args.seed)
        rows["text_only"] = {"n_queries": int(matrix.shape[0]), "metrics": summary}
        samples["text_only"] = samp

    pspp_scores = []
    for i in range(n):
        p = np.zeros(lengths[i], dtype=np.float64)
        known = link_id[i] >= 0
        p[known] = probs[i, link_id[i][known]]
        pspp_scores.append(p)
    block = bootstrap_condition(labels, pspp_scores, evidence_ids, args.n_boot, args.seed)
    samples["pspp_only"] = block.pop("samples")
    rows["pspp_only"] = block

    rng_shuf = np.random.default_rng(args.seed + 1000)
    shuffled_scores = []
    for i in range(n):
        shuffled = link_id[i][rng_shuf.permutation(lengths[i])]
        shuffled_scores.append(fuse(data["score_lora"][i], shuffled, probs[i], lambda_))
    block = bootstrap_condition(labels, shuffled_scores, evidence_ids, args.n_boot, args.seed)
    samples["shuffled"] = block.pop("samples")
    rows["shuffled"] = block

    rng_rand = np.random.default_rng(args.seed + 2000)
    random_scores = []
    for i in range(n):
        drawn = rng_rand.choice(ids, size=lengths[i], p=marginal)
        random_scores.append(fuse(data["score_lora"][i], drawn, probs[i], lambda_))
    block = bootstrap_condition(labels, random_scores, evidence_ids, args.n_boot, args.seed)
    samples["random"] = block.pop("samples")
    rows["random"] = block

    oracle_floor_scores = []
    oracle_smooth_scores = []
    for i in range(n):
        oracle_floor_scores.append(
            fuse(data["score_lora"][i], link_id[i], oracle_probs(gold_id[i], n_class, "floor"), lambda_)
        )
        oracle_smooth_scores.append(
            fuse(data["score_lora"][i], link_id[i], oracle_probs(gold_id[i], n_class, "smooth"), lambda_)
        )
    for key, scores in (("oracle_floor", oracle_floor_scores), ("oracle_smooth", oracle_smooth_scores)):
        block = bootstrap_condition(labels, scores, evidence_ids, args.n_boot, args.seed)
        samples[key] = block.pop("samples")
        rows[key] = block

    unique_pspp = []
    top_tied = 0
    for i in range(n):
        known = link_id[i] >= 0
        p = np.zeros(lengths[i], dtype=np.float64)
        p[known] = probs[i, link_id[i][known]]
        unique_pspp.append(len(np.unique(np.round(p, 8))))
        top = p.max()
        if int(np.sum(np.abs(p - top) < 1e-12)) > 1:
            top_tied += 1

    wrong_bonus = lambda_ * math.log(EPS)
    smooth_other = (1.0 - ORACLE_GOLD_MASS) / (n_class - 1)
    bonus_all = np.concatenate(data["bonus"])
    order = [
        "full",
        "no_fusion",
        *(["text_only"] if not args.skip_text else []),
        "pspp_only",
        "shuffled",
        "random",
        "oracle_smooth",
        "oracle_floor",
    ]
    result = {
        "input": args.input,
        "listwise_pred": args.listwise_pred or None,
        "listwise_score_key": (args.listwise_score_key or "auto") if args.listwise_pred else None,
        "n_queries": n,
        "n_candidates": n_candidates,
        "candidate_lengths": [int(min(lengths)), int(max(lengths))],
        "candidate_length_min": int(min(lengths)),
        "candidate_length_max": int(max(lengths)),
        "n_positives": n_positives,
        "pred_match": data["pred_match"],
        "query_type_accuracy": data["pred_match"] / n,
        "lambda_fusion": lambda_,
        "fusion_mode": data["meta"]["fusion_mode"],
        "tie_break": "score desc, then evidence_id",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "ci": "percentile 2.5/97.5",
        "random_type_distribution": marginal_named,
        "pspp_only_ties": {
            "mean_unique_scores_per_query": float(np.mean(unique_pspp)),
            "queries_with_tied_top_score": top_tied,
        },
        "oracle": {
            "floor_eps": EPS,
            "floor_wrong_type_bonus": wrong_bonus,
            "smooth_gold_mass": ORACLE_GOLD_MASS,
            "smooth_other_mass": smooth_other,
            "smooth_wrong_type_bonus": lambda_ * math.log(smooth_other),
            "note": (
                "Neither oracle is an upper bound. Cross-type evidence can still be relevant. "
                "The floor oracle applies a penalty larger than the observed fusion bonuses."
            ),
        },
        "observed_link_bonus": {
            "p05": float(np.quantile(bonus_all, 0.05)),
            "p50": float(np.quantile(bonus_all, 0.50)),
            "p95": float(np.quantile(bonus_all, 0.95)),
        },
        "rows": {
            name: {
                "n_queries": rows[name]["n_queries"],
                "metrics": rows[name]["metrics"],
            }
            for name in order
        },
        "caveat": (
            "A drop under shuffled or random types shows that the real type metadata is informative. "
            "It does not by itself show that the model uses mechanism content."
        ),
    }

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)
    stem = f"pspp_shortcut_{args.tag}" if args.tag else "pspp_shortcut"
    json_path = os.path.join(out_dir, f"{stem}_metrics.json")
    md_path = os.path.join(out_dir, f"{stem}_summary.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    write_summary_md(md_path, result, order, SHOW)
    for name in order:
        save_bootstrap_artifacts(
            out_dir,
            f"{stem}_{name}",
            {
                "input_path": args.listwise_pred if name == "no_fusion" and args.listwise_pred else args.input,
                "condition": name,
                "n_queries": rows[name]["n_queries"],
                "n_boot": args.n_boot,
                "seed": args.seed,
                "ci": "percentile 2.5/97.5",
                "metrics": rows[name]["metrics"],
            },
            samples[name],
        )
        print_bootstrap_summary(f"{args.input} [{name}]", rows[name]["n_queries"], args.n_boot, rows[name]["metrics"])

    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
