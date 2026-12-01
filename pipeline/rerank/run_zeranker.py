import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
import json
import argparse
from typing import List, Dict, Any, Set

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)

# ZeRank scoring template. The task sentence comes from utils.INSTRUCTION.
# utils.format_instruction() is the Qwen block and does not include this response line.
ZERANK_SUFFIX = (
    "\nIs the document relevant to the query? Answer yes or no.\n"
    "<Response>:"
)


def zerank_prefix(instruction: str, query: str) -> str:
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "


def format_instruction(instruction: str, query: str, doc: str) -> str:
    return f"{zerank_prefix(instruction, query)}{doc}{ZERANK_SUFFIX}"

class ZeRank2Reranker:
    def __init__(
        self,
        model_name: str,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        dtype: str = "bfloat16",
        use_flash_attn: bool = False,
        device_map: str = "auto",
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        torch_dtype = self._parse_dtype(dtype)

        model_kwargs = {
            "torch_dtype": torch_dtype,
            "device_map": device_map,
            "trust_remote_code": True,
        }
        if use_flash_attn:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        ).eval()

        if self.model.config.pad_token_id is None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

        self.max_length = max_length
        self.n_doc_truncated = 0
        self.n_evidences_scored = 0

        yes_ids = self.tokenizer.encode(" yes", add_special_tokens=False)
        no_ids = self.tokenizer.encode(" no", add_special_tokens=False)

        if len(yes_ids) != 1 or len(no_ids) != 1:
            raise ValueError(
                f"' yes' or ' no' is not single-token. yes_ids={yes_ids}, no_ids={no_ids}"
            )

        self.token_true_id = yes_ids[0]
        self.token_false_id = no_ids[0]

        print(f"[Info] yes token id = {self.token_true_id}")
        print(f"[Info] no token id  = {self.token_false_id}")

    @staticmethod
    def _parse_dtype(dtype: str):
        dtype = dtype.lower()
        if dtype in ["float16", "fp16"]:
            return torch.float16
        if dtype in ["bfloat16", "bf16"]:
            return torch.bfloat16
        if dtype in ["float32", "fp32"]:
            return torch.float32
        raise ValueError(f"Unsupported dtype: {dtype}")

    def _encode_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def build_prompt(self, instruction: str, query: str, doc: str) -> str:
        """
        Keep the ZeRank Instruct/Query/Document/Response template.
        Truncate the document only, so the task instruction, query, and the
        trailing yes/no prompt stay inside max_length.
        """
        prefix = zerank_prefix(instruction, query)
        fixed_len = self._encode_len(prefix) + self._encode_len(ZERANK_SUFFIX)
        if fixed_len >= self.max_length:
            raise ValueError(
                f"ZeRank instruction+query+template already uses {fixed_len} tokens; "
                f"max_length={self.max_length} is too small."
            )

        doc_ids = self.tokenizer.encode(doc, add_special_tokens=False)
        doc_budget = self.max_length - fixed_len
        truncated = len(doc_ids) > doc_budget
        if truncated:
            doc_ids = doc_ids[:doc_budget]
            doc = self.tokenizer.decode(doc_ids, skip_special_tokens=True)

        prompt = format_instruction(instruction, query, doc)
        prompt_len = self._encode_len(prompt)
        while prompt_len > self.max_length and doc_ids:
            overflow = prompt_len - self.max_length
            doc_ids = doc_ids[:-overflow]
            doc = self.tokenizer.decode(doc_ids, skip_special_tokens=True)
            prompt = format_instruction(instruction, query, doc)
            prompt_len = self._encode_len(prompt)
            truncated = True
        if prompt_len > self.max_length:
            raise ValueError(
                f"ZeRank prompt has {prompt_len} tokens after document truncation; "
                f"max_length={self.max_length}"
            )
        if truncated:
            self.n_doc_truncated += 1
        return prompt

    def process_inputs(self, prompts: List[str]) -> Dict[str, torch.Tensor]:
        inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=False,
            max_length=self.max_length,
            return_tensors="pt",
        )
        width = inputs["input_ids"].shape[1]
        if width > self.max_length:
            raise ValueError(
                f"Tokenized batch width {width} exceeds max_length={self.max_length}"
            )
        for key in inputs:
            inputs[key] = inputs[key].to(self.model.device)
        return inputs

    @torch.no_grad()
    def compute_scores(self, prompts: List[str]) -> List[float]:
        inputs = self.process_inputs(prompts)
        logits = self.model(**inputs).logits[:, -1, :]  # [B, vocab]

        yes_logits = logits[:, self.token_true_id]
        no_logits = logits[:, self.token_false_id]

        pair_logits = torch.stack([no_logits, yes_logits], dim=1)
        pair_probs = F.softmax(pair_logits, dim=1)
        scores = pair_probs[:, 1].tolist()
        if len(scores) != len(prompts):
            raise ValueError(
                f"Got {len(scores)} scores for {len(prompts)} prompts."
            )
        return [float(x) for x in scores]


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_done_pair_ids(output_path: str) -> Set[str]:
    done = set()
    if not os.path.exists(output_path):
        return done

    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                x = json.loads(line)
                done.add(x["pair_id"])
            except Exception:
                continue
    return done


def batched(lst: List[Any], batch_size: int):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: ZeRank2Reranker,
    instruction: str,
    batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    valid_items = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    scored = []

    for chunk in batched(valid_items, batch_size):
        prompts = [
            reranker.build_prompt(instruction, query_text, doc_text)
            for ev, doc_text in chunk
        ]
        reranker.n_evidences_scored += len(prompts)
        scores = reranker.compute_scores(prompts)
        if len(scores) != len(chunk):
            raise ValueError(
                f"Batch score mismatch: got {len(scores)} scores for {len(chunk)} documents."
            )

        for (ev, _), score in zip(chunk, scores):
            scored.append({
                "evidence_id": ev["evidence_id"],
                "score": float(score),
                "label": bool(ev.get("label", False)),
            })

    scored.sort(key=lambda x: x["score"], reverse=True)
    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank

    return {
        "pair_id": sample["pair_id"],
        "results": scored
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default=DEFAULT_RERANK_TEST_PATH)
    parser.add_argument("--model_name", type=str, default="model/base_model/zerank-2")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument("--max_length", type=int, default=DEFAULT_RERANK_MAX_LENGTH)
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--use_flash_attn", action="store_true")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument(
        "--instruction",
        type=str,
        default=INSTRUCTION,
    )
    parser.add_argument("--output_dir", type=str, default=DEFAULT_RERANK_OUTPUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_name_for_save = args.model_name.rstrip("/").split("/")[-1]
    output_path = os.path.join(args.output_dir, f"{input_file_name}_{model_name_for_save}.jsonl")

    print(f"[Info] input_path = {args.input_path}")
    print(f"[Info] output_path = {output_path}")
    print(f"[Info] max_length = {args.max_length} (document-only truncation; instruction, query, and <Response>: kept)")
    print(f"[Info] batch_size = {args.batch_size}")
    print(f"[Info] dtype = {args.dtype}")
    print(f"[Info] instruction = {args.instruction}")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"[Info] already done pair_ids = {len(done_pair_ids)}")

    reranker = ZeRank2Reranker(
        model_name=args.model_name,
        max_length=args.max_length,
        dtype=args.dtype,
        use_flash_attn=args.use_flash_attn,
        device_map=args.device_map,
    )

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

        for sample in tqdm(iter_jsonl(args.input_path), desc="Reranking", total=total_samples):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            result = rerank_one_sample(
                sample=sample,
                reranker=reranker,
                instruction=args.instruction,
                batch_size=args.batch_size,
            )

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % 20 == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"[Info] written={written}, total={total}, skipped={skipped}")

    print(f"[Done] total={total}, skipped={skipped}, written={written}")
    print(
        f"[Info] documents truncated to fit {args.max_length}: "
        f"{reranker.n_doc_truncated}/{reranker.n_evidences_scored}"
    )


if __name__ == "__main__":
    main()