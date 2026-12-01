import os
import sys

# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

import json
import argparse
from typing import List, Dict, Any, Set, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

from utils.build_prompt import (
    format_instruction,
    build_query_text,
    build_doc_text,
    PREFIX,
    SUFFIX,
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
)


class Qwen3Reranker:
    def __init__(
        self,
        model_name: str,
        adapter_path: Optional[str] = None,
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

        torch_dtype = self._parse_dtype(dtype)

        model_kwargs = {
            "torch_dtype": torch_dtype,
            "device_map": device_map,
            "trust_remote_code": True,
        }

        if use_flash_attn:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        )

        if adapter_path:
            # Load LoRA adapter
            self.model = PeftModel.from_pretrained(
                base_model,
                adapter_path,
                is_trainable=False,
            ).eval()
        else:
            self.model = base_model.eval()

        self.max_length = max_length

        self.prefix_tokens = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(SUFFIX, add_special_tokens=False)

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")

        if self.token_false_id is None or self.token_true_id is None:
            raise ValueError("Could not find yes/no token ids; check the tokenizer.")

    @staticmethod
    def _parse_dtype(dtype: str):
        dtype = dtype.lower()
        if dtype in ("float16", "fp16"):
            return torch.float16
        if dtype in ("bfloat16", "bf16"):
            return torch.bfloat16
        if dtype in ("float32", "fp32"):
            return torch.float32
        raise ValueError(f"Unsupported dtype: {dtype}")

    def process_inputs(self, pairs: List[str]) -> Dict[str, torch.Tensor]:
        inputs = self.tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens),
        )

        for i, ids in enumerate(inputs["input_ids"]):
            inputs["input_ids"][i] = self.prefix_tokens + ids + self.suffix_tokens

        inputs = self.tokenizer.pad(
            inputs,
            padding=True,
            return_tensors="pt",
            max_length=self.max_length,
        )

        for key in inputs:
            inputs[key] = inputs[key].to(self.model.device)

        return inputs

    @torch.no_grad()
    def compute_scores(self, pairs: List[str]) -> List[float]:
        inputs = self.process_inputs(pairs)
        outputs = self.model(**inputs)
        batch_scores = outputs.logits[:, -1, :]
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        scores = batch_scores[:, 1].exp().tolist()
        return scores


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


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
    reranker: Qwen3Reranker,
    batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    # Filter out empty evidence texts to avoid useless inference
    valid_items = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    scored = []

    for chunk in batched(valid_items, batch_size):
        pairs = [
            format_instruction(INSTRUCTION, query_text, doc_text)
            for ev, doc_text in chunk
        ]
        scores = reranker.compute_scores(pairs)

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


def lora_output_tag(adapter_path: str) -> str:
    """Match existing files: test_<run_name>_<ckpt>.jsonl."""
    adapter_path = adapter_path.rstrip("/")
    ckpt_dir = os.path.basename(adapter_path)
    if ckpt_dir.startswith("checkpoint-"):
        ckpt = ckpt_dir.split("-", 1)[1]
        run_name = os.path.basename(os.path.dirname(os.path.dirname(adapter_path)))
        return f"{run_name}_{ckpt}"
    return ckpt_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default=DEFAULT_RERANK_TEST_PATH)
    parser.add_argument("--model_name", type=str, default="model/base_model/Qwen3-Reranker-0.6B")
    parser.add_argument("--adapter_path", type=str, default="model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261018-121127/checkpoint-735")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument("--max_length", type=int, default=DEFAULT_RERANK_MAX_LENGTH)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--use_flash_attn", action="store_true")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_RERANK_OUTPUT_DIR)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    input_file_name = os.path.basename(args.input_path).split(".")[0]
    output_tag = lora_output_tag(args.adapter_path)
    print(f"LoRA adapter name for output: {output_tag}")

    output_path = os.path.join(args.output_dir, f"{input_file_name}_{output_tag}.jsonl")
    print(f"Output path: {output_path}")
    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = Qwen3Reranker(
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        max_length=args.max_length,
        dtype=args.dtype,
        use_flash_attn=args.use_flash_attn,
        device_map=args.device_map,
    )

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        # Total number of lines in the input file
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
                batch_size=args.batch_size,
            )

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % 20 == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"written={written}, total={total}, skipped={skipped}")

    print(f"Done. total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()