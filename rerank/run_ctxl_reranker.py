import os
import json
import argparse
from typing import List, Dict, Any, Set, Iterable

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


def build_query_text(sample: Dict[str, Any]) -> str:
    """
    query 文本构造方式：
    优先使用 pair_text；
    否则回退到结构化拼接。
    """
    pair_text = sample.get("pair_text", None)
    if pair_text is not None and str(pair_text).strip():
        return pair_text.strip()

    link = sample.get("link", "")
    cause = sample.get("cause_aspect", "")
    effect = sample.get("effect_aspect", "")
    return f"[LINK] {link} [CAUSE] {cause} [EFFECT] {effect}".strip()


def build_doc_text(ev: Dict[str, Any]) -> str:
    """
    evidence 文本构造方式：
    优先 statement；
    否则用 original_context；
    最后兜底拼接关键字段。
    """
    if ev.get("statement"):
        return str(ev["statement"]).strip()

    if ev.get("original_context"):
        return str(ev["original_context"]).strip()

    fields = []
    for k in ["statement", "original_context", "type"]:
        if ev.get(k):
            fields.append(f"{k}: {ev[k]}")
    return "\n".join(fields).strip()


def format_prompt(query: str, instruction: str, doc: str) -> str:
    """
    ContextualAI/ctxl-rerank-v2-instruct-multilingual-6b 官方 prompt 模板
    """
    if instruction:
        instruction = f" {instruction}"
    return (
        "Check whether a given document contains information helpful to answer the query.\n"
        f"<Document> {doc}\n"
        f"<Query> {query}{instruction} ??"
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
        max_length: int = 4096,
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

    @torch.no_grad()
    def compute_scores(self, prompts: List[str]) -> List[float]:
        """
        官方方式：
        取最后一个位置的 logits[:, 0] 作为 rerank 分数
        """
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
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

    for chunk in batched(valid_items, batch_size):
        prompts = [
            format_prompt(query=query_text, instruction=instruction, doc=doc_text)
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
    parser.add_argument("--model_name_or_path", type=str, default="model/ctxl-rerank-v2-instruct-multilingual-6b")
    parser.add_argument("--input_path", type=str, default="dataset/test.jsonl")
    parser.add_argument("--output_path", type=str, default=None)

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=4096)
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
        default="Given a causal relationship in materials science, retrieve evidence that best explain the causal mechanisms behind relationship."
    )
    parser.add_argument("--save_every", type=int, default=20)
    args = parser.parse_args()

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_file_name = args.model_name_or_path.rstrip("/").split("/")[-1]

    if args.output_path is None:
        os.makedirs("output", exist_ok=True)
        output_path = f"output/{input_file_name}_{model_file_name}.jsonl"
    else:
        output_path = args.output_path
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    print(f"[Info] model_name_or_path = {args.model_name_or_path}")
    print(f"[Info] input_path = {args.input_path}")
    print(f"[Info] output_path = {output_path}")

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

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % args.save_every == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"[Info] written={written}, total={total}, skipped={skipped}")

        fout.flush()
        os.fsync(fout.fileno())

    print(f"[Done] total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()