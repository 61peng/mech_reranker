import os
import json
import argparse
from typing import List, Dict, Any, Set, Iterable, Tuple
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys
# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    build_query_text,
    build_doc_text,
    format_ctxl_prompt,
    ctxl_fixed_affixes,
)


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
                obj = json.loads(line)
                done.add(obj["pair_id"])
            except Exception:
                continue
    return done


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_jsonl(path: str) -> int:
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def batched(lst: List[Any], batch_size: int):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


class ContextualAIReranker:
    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        trust_remote_code: bool = True,
    ):
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            use_fast=True,
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        torch_dtype = self._parse_dtype(dtype)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()

        print("=" * 80)
        print(f"backend model class: {self.model.__class__}")
        print(f"tokenizer class: {self.tokenizer.__class__}")
        print(f"padding_side: {self.tokenizer.padding_side}")
        print(f"pad_token_id: {self.tokenizer.pad_token_id}")
        print("=" * 80)

    @staticmethod
    def _parse_dtype(dtype: str):
        dtype = dtype.lower()
        if dtype in ["bfloat16", "bf16"]:
            return torch.bfloat16
        if dtype in ["float16", "fp16"]:
            return torch.float16
        if dtype in ["float32", "fp32"]:
            return torch.float32
        raise ValueError(f"Unsupported dtype: {dtype}")

    def _encode_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def build_prompt_protecting_query(
        self,
        query: str,
        instruction: str,
        doc: str,
    ) -> Tuple[str, bool]:
        """
        Keep CTXL template order (Document before Query), but only truncate
        the document so query + instruction + fixed template are never cut.
        Returns (prompt, doc_was_truncated).
        """
        fixed_prefix, fixed_suffix = ctxl_fixed_affixes(query, instruction)

        fixed_len = self._encode_len(fixed_prefix) + self._encode_len(fixed_suffix)
        if fixed_len >= self.max_length:
            raise ValueError(
                f"Fixed CTXL template+query+instruction already uses {fixed_len} tokens; "
                f"max_length={self.max_length} is too small."
            )

        doc_budget = self.max_length - fixed_len
        doc_ids = self.tokenizer.encode(doc, add_special_tokens=False)
        truncated = False
        if len(doc_ids) > doc_budget:
            doc = self.tokenizer.decode(doc_ids[:doc_budget], skip_special_tokens=True)
            truncated = True

        prompt = format_ctxl_prompt(query=query, instruction=instruction, doc=doc)
        prompt_len = self._encode_len(prompt)
        if prompt_len > self.max_length:
            raise AssertionError(
                f"CTXL prompt has {prompt_len} tokens after doc truncation; "
                f"expected <= {self.max_length}"
            )
        return prompt, truncated

    @torch.no_grad()
    def compute_scores(self, prompts: List[str]) -> List[float]:
        """
        Official scoring: use logits[:, 0] at the last position as the rerank score.
        Prompts are expected to already fit within max_length (doc-only truncation).
        """
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            max_length=self.max_length,
        )

        # Safety: refuse silent truncation if any sequence still exceeds budget.
        if enc["input_ids"].shape[1] > self.max_length:
            raise ValueError(
                f"Tokenized batch width {enc['input_ids'].shape[1]} exceeds "
                f"max_length={self.max_length}"
            )

        model_device = self.model.device
        input_ids = enc["input_ids"].to(model_device)
        attention_mask = enc["attention_mask"].to(model_device)

        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        next_logits = out.logits[:, -1, :]  # [B, vocab]
        scores = next_logits[:, 0].float().tolist()
        return scores


def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: ContextualAIReranker,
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
    n_doc_truncated = 0

    for chunk in batched(valid_items, batch_size):
        prompts = []
        for ev, doc_text in chunk:
            prompt, truncated = reranker.build_prompt_protecting_query(
                query=query_text,
                instruction=instruction,
                doc=doc_text,
            )
            if truncated:
                n_doc_truncated += 1
            prompts.append(prompt)

        scores = reranker.compute_scores(prompts)
        if len(scores) != len(chunk):
            raise ValueError(f"Expected {len(chunk)} scores, got {len(scores)}")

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
        "results": scored,
        "n_doc_truncated": n_doc_truncated,
        "n_evidences_scored": len(scored),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="model/base_model/ctxl-rerank-v2-instruct-multilingual-6b",
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=DEFAULT_RERANK_TEST_PATH,
    )
    parser.add_argument("--output_path", type=str, default=None)

    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument("--max_length", type=int, default=DEFAULT_RERANK_MAX_LENGTH)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"]
    )
    parser.add_argument("--device_map", type=str, default="auto")

    parser.add_argument(
        "--instruction",
        type=str,
        default=INSTRUCTION,
    )
    parser.add_argument("--save_every", type=int, default=20)
    args = parser.parse_args()

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_file_name = args.model_name_or_path.rstrip("/").split("/")[-1]

    if args.output_path is None:
        os.makedirs("data/pipeline_output/rerank", exist_ok=True)
        output_path = f"data/pipeline_output/rerank/{input_file_name}_{model_file_name}.jsonl"
    else:
        output_path = args.output_path
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    print(f"[Info] model_name_or_path = {args.model_name_or_path}")
    print(f"[Info] input_path = {args.input_path}")
    print(f"[Info] output_path = {output_path}")
    print(f"[Info] instruction = {args.instruction}")
    print(f"[Info] max_length = {args.max_length} (doc-only truncation; query/instruction protected)")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"[Info] already done pair_ids = {len(done_pair_ids)}")

    reranker = ContextualAIReranker(
        model_name_or_path=args.model_name_or_path,
        max_length=args.max_length,
        dtype=args.dtype,
        device_map=args.device_map,
    )

    total_samples = count_jsonl(args.input_path)
    total = 0
    skipped = 0
    written = 0
    total_doc_truncated = 0
    total_evidences = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(iter_jsonl(args.input_path), total=total_samples, desc="Reranking"):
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
            total_doc_truncated += int(result.pop("n_doc_truncated", 0))
            total_evidences += int(result.pop("n_evidences_scored", 0))

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % args.save_every == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(
                    f"[Info] written={written}, total={total}, skipped={skipped}, "
                    f"doc_truncated={total_doc_truncated}/{total_evidences}"
                )

        fout.flush()
        os.fsync(fout.fileno())

    print(f"[Done] total={total}, skipped={skipped}, written={written}")
    print(
        f"[Done] evidences scored={total_evidences}, "
        f"docs truncated to protect query/instruction={total_doc_truncated} "
        f"({(total_doc_truncated / total_evidences) if total_evidences else 0:.2%})"
    )


if __name__ == "__main__":
    main()
