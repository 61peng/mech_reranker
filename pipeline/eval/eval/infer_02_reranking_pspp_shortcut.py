#!/usr/bin/env python3
"""Save the scores needed for the PSPP-shortcut controls.

One forward pass of the paper-level gate model on the step7 test set.
Later scripts rebuild every control from this file; they do not rerun the model.

Saved per query:
  query_link            gold PSPP type of the query (oracle / same-PSPP)
  query_link_probs      predicted p_q over the 7 link types, label2id order
  results[].score_lora  adapted reranker, fusion off
  results[].retrieved_score / retrieved_rank
                        first-stage text score and its original order
  results[].retrieved_link
                        evidence PSPP type c_e
  results[].matched_link_prob / link_bonus / final_score
                        full model under the saved lambda and fusion_mode
  results[].label, evidence_id

Run from the repo root:
  .venv/bin/python -u pipeline/eval/eval/infer_02_reranking_pspp_shortcut.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.build_prompt import (  # noqa: E402
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_MAX_LENGTH,
    INSTRUCTION,
    build_doc_text,
    build_query_text,
    format_instruction,
)


def _load_mech_ranker():
    path = os.path.join(PROJECT_ROOT, "pipeline", "rerank", "run_mech_ranker.py")
    spec = importlib.util.spec_from_file_location("run_mech_ranker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MECH = _load_mech_ranker()

DEFAULT_MODEL = "model/base_model/Qwen3-Reranker-0.6B"
DEFAULT_ADAPTER = (
    "model/trained_model/revision/"
    "Qwen3-Reranker-0.6B_listwise_lora/v0-20261018-121127/checkpoint-735"
)
DEFAULT_CLASSIFIER_DIR = (
    "model/trained_model/draft/"
    "Qwen3-Reranker-0.6B_paper_level_query_link_classifier_gate"
)
DEFAULT_INPUT = (
    "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
)
DEFAULT_OUTPUT = (
    "data/analysis/02_reranking_pspp_shortcut/"
    "test_Qwen3-Reranker-0.6B_query_link_gate_2300.jsonl"
)


def score_query(sample, reranker, lambda_, fusion_mode, batch_size):
    query_text = build_query_text(sample)
    query_link_out = reranker.predict_one_query_link(query_text)
    query_link_probs = query_link_out["query_link_probs"]

    valid = []
    n_skipped_empty = 0
    for ev in sample.get("evidences", []):
        doc_text = build_doc_text(ev)
        if not doc_text:
            n_skipped_empty += 1
            continue
        valid.append((ev, doc_text))

    results = []
    for chunk in MECH.batched(valid, batch_size):
        pairs = [
            format_instruction(INSTRUCTION, query_text, doc_text)
            for _, doc_text in chunk
        ]
        rerank_scores = reranker.compute_reranker_scores(pairs)
        for (ev, _), score in zip(chunk, rerank_scores):
            retrieved_link = ev.get("retrieved_link", "")
            fused = reranker.fuse_score(
                score_lora=score["score_lora"],
                retrieved_link=retrieved_link,
                query_link_probs=query_link_probs,
                mode=fusion_mode,
                lambda_=lambda_,
            )
            results.append({
                "evidence_id": ev["evidence_id"],
                "label": bool(ev.get("label", False)),
                "retrieved_link": retrieved_link,
                "retrieved_score": ev.get("retrieved_score"),
                "retrieved_rank": ev.get("retrieved_rank"),
                "score_lora": score["score_lora"],
                "yes_prob": score["yes_prob"],
                "matched_link_prob": fused["matched_link_prob"],
                "link_bonus": fused["link_bonus"],
                "final_score": fused["final_score"],
            })

    return {
        "pair_id": sample["pair_id"],
        "query_link": sample.get("link"),
        "pred_query_link_id": query_link_out["pred_query_link_id"],
        "pred_query_link": query_link_out["pred_query_link"],
        "query_link_probs": query_link_probs,
        "lambda_fusion": lambda_,
        "fusion_mode": fusion_mode,
        "n_skipped_empty": n_skipped_empty,
        "results": results,
    }


def write_meta(path, args, label2id):
    meta = {
        "input_path": args.input_path,
        "model_name": args.model_name,
        "adapter_path": args.adapter_path,
        "classifier_path": args.classifier_path,
        "label_map_path": args.label_map_path,
        "layer_type": args.layer_type,
        "lambda_fusion": args.lambda_fusion,
        "fusion_mode": args.fusion_mode,
        "label2id": label2id,
        "prob_order": [name for name, _ in sorted(label2id.items(), key=lambda kv: kv[1])],
        "fields": {
            "retrieved_score": "first-stage text score; Text-only ranking",
            "score_lora": "adapted reranker with fusion off",
            "final_score": "score_lora plus the saved PSPP fusion",
            "query_link_probs": "predicted p_q, aligned with prob_order",
            "query_link": "gold query PSPP type, for oracle and same-PSPP",
            "retrieved_link": "evidence PSPP type c_e",
            "matched_link_prob": "p_q(c_e) after the 1e-8 floor",
        },
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", default=DEFAULT_INPUT)
    parser.add_argument("--model_name", default=DEFAULT_MODEL)
    parser.add_argument("--adapter_path", default=DEFAULT_ADAPTER)
    parser.add_argument(
        "--classifier_path",
        default=os.path.join(DEFAULT_CLASSIFIER_DIR, "classifier.pt"),
    )
    parser.add_argument(
        "--label_map_path",
        default=os.path.join(DEFAULT_CLASSIFIER_DIR, "link_cls_meta.json"),
    )
    parser.add_argument("--layer_type", default="gate", choices=["one", "two", "gate"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument("--max_length", type=int, default=DEFAULT_RERANK_MAX_LENGTH)
    parser.add_argument("--cls_max_length", type=int, default=512)
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
    )
    parser.add_argument("--use_flash_attn", action="store_true")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--lambda_fusion", type=float, default=0.7)
    parser.add_argument(
        "--fusion_mode",
        default="log_prob",
        choices=["log_prob", "raw_prob", "logit", "hard_match_bonus"],
    )
    parser.add_argument("--output_path", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    done = MECH.load_done_pair_ids(args.output_path)
    print(f"Output path: {args.output_path}")
    print(f"Already done pair_ids: {len(done)}")

    reranker = MECH.Qwen3RerankerWithQueryLinkFusion(
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        classifier_path=args.classifier_path,
        label_map_path=args.label_map_path,
        max_length=args.max_length,
        cls_max_length=args.cls_max_length,
        dtype=args.dtype,
        use_flash_attn=args.use_flash_attn,
        device_map=args.device_map,
        layer_type=args.layer_type,
    )
    meta_path = os.path.splitext(args.output_path)[0] + "_meta.json"
    write_meta(meta_path, args, reranker.label2id)
    print(f"Meta: {meta_path}")

    total = skipped = written = 0
    total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))
    with open(args.output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(MECH.iter_jsonl(args.input_path), desc="Reranking", total=total_samples):
            total += 1
            if sample["pair_id"] in done:
                skipped += 1
                continue
            record = score_query(
                sample,
                reranker,
                args.lambda_fusion,
                args.fusion_mode,
                args.batch_size,
            )
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written % 20 == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"written={written}, total={total}, skipped={skipped}")

    print(f"Done. total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()
