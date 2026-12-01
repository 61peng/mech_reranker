#!/usr/bin/env python3
"""Score test candidates with the relation-BCE LoRA.

The prompt matches training. The query is the target relation
``[CAUSE] ... [EFFECT] ...``. ``--fields relation_text`` puts the evidence
relation, looked up from step1 by ``retrieved_pair_id``, before the evidence
text. ``--fields text`` uses the evidence text alone. ``--fields text_link``
puts ``[LINK] <retrieved_link>`` before the evidence text. ``score`` is
``log P(yes) - log P(no)``. A candidate that cannot be scored is kept with
score 0. Test DOIs are not filtered.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.training.revision.generate_evidence_relation_cls import (  # noqa: E402
    load_pair_index,
    lookup_relation,
    normalize_link,
    relation_text,
)
from utils.build_prompt import (  # noqa: E402
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_TEST_PATH,
    build_doc_text,
    format_instruction,
)
from utils.relation_bce import INSTRUCTIONS, evidence_document  # noqa: E402


def load_qwen3_reranker():
    path = os.path.join(PROJECT_ROOT, "pipeline", "rerank", "run_qwen3_lora.py")
    spec = importlib.util.spec_from_file_location("run_qwen3_lora", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen3Reranker


class RelationReranker(load_qwen3_reranker()):
    @torch.no_grad()
    def compute_logits(self, pairs: List[str]) -> Tuple[List[float], List[float]]:
        inputs = self.process_inputs(pairs)
        outputs = self.model(**inputs)
        last_logits = outputs.logits[:, -1, :]
        yes = last_logits[:, self.token_true_id]
        no = last_logits[:, self.token_false_id]
        log_probs = torch.nn.functional.log_softmax(torch.stack([no, yes], dim=1), dim=1)
        logits = (log_probs[:, 1] - log_probs[:, 0]).float().tolist()
        yes_prob = log_probs[:, 1].exp().float().tolist()
        return logits, yes_prob


def iter_jsonl(path: str):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_done_pair_ids(path: str) -> Set[str]:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["pair_id"])
            except Exception:
                continue
    return done


def batched(items: List[Any], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def target_relation(sample: Dict[str, Any], by_id) -> str:
    target = relation_text(sample.get("cause_aspect"), sample.get("effect_aspect"))
    if target:
        return target
    relation = by_id.get(sample.get("pair_id"))
    return relation_text(*(relation or ("", "")))


def score_query(
    sample: Dict[str, Any],
    reranker: RelationReranker,
    by_id,
    by_key,
    batch_size: int,
    fields: str,
) -> Tuple[Dict[str, Any], int]:
    target = target_relation(sample, by_id)
    instruction = INSTRUCTIONS[fields]
    pending = []
    results = []
    missing = 0
    for evidence in sample.get("evidences") or []:
        if not isinstance(evidence, dict):
            continue
        text = " ".join(build_doc_text(evidence).split())
        if not text:
            continue
        link = normalize_link(evidence.get("retrieved_link"))
        evidence_relation = ""
        needs_relation = fields == "relation_text"
        if needs_relation:
            relation = lookup_relation(evidence, by_id, by_key)
            evidence_relation = relation_text(*(relation or ("", "")))
        missing_piece = not target or (needs_relation and not evidence_relation) or (fields == "text_link" and not link)
        if missing_piece:
            missing += 1
            results.append({
                "evidence_id": evidence.get("evidence_id"),
                "score": 0.0,
                "score_re": 0.0,
                "yes_prob": None,
                "label": bool(evidence.get("label", False)),
                "missing_relation": True,
            })
            continue
        document = evidence_document(evidence_relation, text, fields, link)
        pending.append((evidence, format_instruction(instruction, target, document)))

    for chunk in batched(pending, batch_size):
        logits, yes_prob = reranker.compute_logits([prompt for _, prompt in chunk])
        for (evidence, _), logit, prob in zip(chunk, logits, yes_prob):
            results.append({
                "evidence_id": evidence.get("evidence_id"),
                "score": float(logit),
                "score_re": float(logit),
                "yes_prob": float(prob),
                "label": bool(evidence.get("label", False)),
                "missing_relation": False,
            })

    return {"pair_id": sample["pair_id"], "results": results}, missing


def output_path_for(adapter_path: str, input_path: str, output_dir: str) -> str:
    adapter_path = adapter_path.rstrip("/")
    ckpt_dir = os.path.basename(adapter_path)
    if ckpt_dir.startswith("checkpoint-"):
        ckpt = ckpt_dir.split("-", 1)[1]
        run_name = os.path.basename(os.path.dirname(os.path.dirname(adapter_path)))
        tag = f"{run_name}_{ckpt}"
    else:
        tag = ckpt_dir
    stem = os.path.basename(input_path).split(".")[0]
    return os.path.join(output_dir, f"{stem}_{tag}.jsonl")


def main():
    parser = argparse.ArgumentParser(description="Infer relation-BCE logits on the test set.")
    parser.add_argument("--input_path", default=DEFAULT_RERANK_TEST_PATH)
    parser.add_argument("--pair_root", default="data/pipeline_output/retrieval/step1_pair_data")
    parser.add_argument("--model_name", default="model/base_model/Qwen3-Reranker-0.6B")
    parser.add_argument(
        "--adapter_path",
        default="model/trained_model/revision/Qwen3-Reranker-0.6B_relation_bce_lora/v0-20261024-230745/checkpoint-47041",
    )
    parser.add_argument("--output_dir", default="data/pipeline_output/rerank/revision/ours")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--use_flash_attn", action="store_true")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--fields",
        default="relation_text",
        choices=sorted(INSTRUCTIONS),
        help="relation_text: evidence relation plus text. text: evidence text only. text_link: link type plus text.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = output_path_for(args.adapter_path, args.input_path, args.output_dir)
    done = load_done_pair_ids(output_path)
    print(f"Output path: {output_path}")
    print(f"Already done pair_ids: {len(done)}")

    if args.fields != "relation_text":
        by_id, by_key = {}, {}
        print(f"Document fields: {args.fields}. Evidence relations are not looked up.")
    else:
        by_id, by_key, n_pairs, n_id_collision = load_pair_index(args.pair_root)
        print(f"Step1 pairs: {n_pairs}, indexed ids: {len(by_id)}, id collisions: {n_id_collision}")

    reranker = RelationReranker(
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        max_length=args.max_length,
        dtype=args.dtype,
        use_flash_attn=args.use_flash_attn,
        device_map=args.device_map,
    )

    total = skipped = written = missing = 0
    n_samples = sum(1 for _ in open(args.input_path, encoding="utf-8"))
    with open(output_path, "a", encoding="utf-8") as handle:
        for sample in tqdm(iter_jsonl(args.input_path), total=n_samples, desc="Relation BCE"):
            total += 1
            if sample["pair_id"] in done:
                skipped += 1
                continue
            record, n_missing = score_query(sample, reranker, by_id, by_key, args.batch_size, args.fields)
            missing += n_missing
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written % 20 == 0:
                handle.flush()
                os.fsync(handle.fileno())
                print(f"written={written}, total={total}, skipped={skipped}, missing_relation={missing}")

    print(f"Done. total={total}, skipped={skipped}, written={written}, missing_relation={missing}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
