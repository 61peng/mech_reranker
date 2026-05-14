import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
import json
import argparse
from typing import List, Dict, Any, Set

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from utils.build_prompt import build_query_text, build_doc_text

# def build_prompt(query: str, doc: str, instruction: str) -> str:
#     return (
#         "You are a relevance reranker.\n"
#         f"Instruction: {instruction}\n"
#         "Given a query and a candidate document, determine whether the document is relevant.\n"
#         "Answer with only one word: yes or no.\n\n"
#         f"Query:\n{query}\n\n"
#         f"Document:\n{doc}\n\n"
#         "Answer:"
#     )

def format_instruction(instruction: str, query: str, doc: str) -> str:
    return (
        f"<Instruct>: {instruction}\n"
        f"<Query>: {query}\n"
        f"<Document>: {doc}\n"
        "Is the document relevant to the query? Answer yes or no.\n"
        "<Response>:"
    )

class ZeRank2Reranker:
    def __init__(
        self,
        model_name: str,
        max_length: int = 4096,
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

    def process_inputs(self, prompts: List[str]) -> Dict[str, torch.Tensor]:
        inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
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
    batch_size: int = 8,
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
            # build_prompt(query_text, doc_text, instruction)
            format_instruction(instruction, query_text, doc_text)
            for ev, doc_text in chunk
        ]
        scores = reranker.compute_scores(prompts)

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
    parser.add_argument("--input_path", type=str, default="dataset/test.jsonl")
    parser.add_argument("--model_name", type=str, default="model/base_model/zerank-2")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--use_flash_attn", action="store_true")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument(
        "--instruction",
        type=str,
        default="Given a causal relationship in materials science, retrieve evidence that best explain the causal mechanisms behind the relationship."
    )
    parser.add_argument("--output_dir", type=str, default="output")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_name_for_save = args.model_name.rstrip("/").split("/")[-1]
    output_path = os.path.join(args.output_dir, f"{input_file_name}_{model_name_for_save}.jsonl")

    print(f"[Info] output_path = {output_path}")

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


if __name__ == "__main__":
    main()