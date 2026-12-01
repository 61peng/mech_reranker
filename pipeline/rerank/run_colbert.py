import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, project_root)

import json
import string
import argparse
from typing import List, Dict, Any, Set, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, BertConfig, BertModel

from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)


# ColBERTv2 checkpoint (artifact.metadata). These override the shared 4096 cap:
# queries are exactly 32 tokens with [MASK] augmentation, documents stop at 180.
QUERY_MAXLEN = 32
DOC_MAXLEN = 180
QUERY_MARKER = "[unused0]"
DOC_MARKER = "[unused1]"
DIM = 128


def parse_dtype(dtype: str):
    dtype = dtype.lower()
    if dtype in ("float16", "fp16"):
        return torch.float16
    if dtype in ("bfloat16", "bf16"):
        return torch.bfloat16
    if dtype in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def resolve_device(device_map: str) -> str:
    if device_map == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_map


def insert_prefix_token(tensor: torch.Tensor, prefix_id: int) -> torch.Tensor:
    """Official ColBERT: place the [Q]/[D] marker immediately after [CLS]."""
    prefix = torch.full(
        (tensor.size(0), 1),
        prefix_id,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([tensor[:, :1], prefix, tensor[:, 1:]], dim=1)


def punctuation_skiplist(tokenizer) -> Set[int]:
    skipped = set()
    for symbol in string.punctuation:
        ids = tokenizer.encode(symbol, add_special_tokens=False)
        if ids:
            skipped.add(ids[0])
    return skipped


def query_body(instruction: str, query: str, tokenizer, content_budget: int) -> str:
    """
    Prepend the shared instruction only when it still leaves room for the query.
    ColBERT queries are 32 tokens; the default instruction alone is already ~24.
    """
    query = (query or "").strip()
    instruction = (instruction or "").strip()
    if not instruction:
        return query
    instr_len = len(tokenizer.encode(instruction, add_special_tokens=False))
    if instr_len + 8 > content_budget:
        return query
    return f"{instruction}\n\n{query}".strip()


class ColBERT(nn.Module):
    def __init__(self, model_name: str, torch_dtype: torch.dtype):
        super().__init__()
        config = BertConfig.from_pretrained(model_name)
        self.bert = BertModel(config)
        self.linear = nn.Linear(config.hidden_size, DIM, bias=False)
        self._load_checkpoint(model_name)
        self.to(dtype=torch_dtype)

    def _load_checkpoint(self, model_name: str):
        safetensors_path = os.path.join(model_name, "model.safetensors")
        bin_path = os.path.join(model_name, "pytorch_model.bin")
        if os.path.exists(safetensors_path):
            from safetensors.torch import load_file
            state = load_file(safetensors_path)
        elif os.path.exists(bin_path):
            state = torch.load(bin_path, map_location="cpu")
        else:
            raise FileNotFoundError(f"No ColBERT weights under {model_name}")

        bert_state = {
            key[len("bert."):]: value
            for key, value in state.items()
            if key.startswith("bert.") and not key.endswith("position_ids")
        }
        missing, unexpected = self.bert.load_state_dict(bert_state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"ColBERT BERT load mismatch. missing={missing} unexpected={unexpected}")
        if "linear.weight" not in state:
            raise KeyError("ColBERT checkpoint is missing linear.weight")
        self.linear.weight.data.copy_(state["linear.weight"])

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return F.normalize(self.linear(hidden), p=2, dim=-1)


class ColBERTReranker:
    def __init__(
        self,
        model_name: str,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        instruction: str = INSTRUCTION,
    ):
        self.device = resolve_device(device_map)
        torch_dtype = parse_dtype(dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = ColBERT(model_name, torch_dtype).to(self.device).eval()

        self.query_marker_id = self.tokenizer.convert_tokens_to_ids(QUERY_MARKER)
        self.doc_marker_id = self.tokenizer.convert_tokens_to_ids(DOC_MARKER)
        self.mask_token_id = self.tokenizer.mask_token_id
        self.pad_token_id = self.tokenizer.pad_token_id
        if self.query_marker_id is None or self.doc_marker_id is None:
            raise ValueError("ColBERT tokenizer is missing [unused0] / [unused1] markers.")

        self.query_maxlen = QUERY_MAXLEN
        # Keep the trained document length. A longer cap cannot use BERT positions past 512
        # and would leave the 180-token ColBERTv2 setting.
        self.doc_maxlen = min(DOC_MAXLEN, max_length)
        if self.doc_maxlen < 8:
            raise ValueError(f"doc_maxlen={self.doc_maxlen} is too small.")
        self.skiplist = punctuation_skiplist(self.tokenizer)
        self.content_budget = self.query_maxlen - 3
        self.instruction_used = query_body(instruction, "x", self.tokenizer, self.content_budget) != "x"
        if instruction and not self.instruction_used:
            print(
                f"ColBERT query_maxlen={self.query_maxlen} cannot fit the shared instruction "
                f"({len(self.tokenizer.encode(instruction, add_special_tokens=False))} tokens). "
                "Encoding the query text only."
            )
        print(
            f"ColBERT query_maxlen={self.query_maxlen}, doc_maxlen={self.doc_maxlen}, "
            f"dim={DIM}, markers={[QUERY_MARKER, DOC_MARKER]}"
        )

    def _token_ids(self, texts: List[str], max_length: int, padding: str):
        return self.tokenizer(
            texts,
            padding=padding,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
            return_tensors="pt",
        )

    def encode_queries(self, texts: List[str]) -> torch.Tensor:
        # Official tensorize: tokenize to query_maxlen-1, insert [Q], then turn pads into [MASK].
        # attend_to_mask_tokens is false, so those [MASK] positions stay masked in attention
        # but still contribute their embeddings to MaxSim.
        batch = self._token_ids(texts, self.query_maxlen - 1, padding="max_length")
        input_ids = insert_prefix_token(batch["input_ids"], self.query_marker_id)
        attention_mask = insert_prefix_token(batch["attention_mask"], 1)
        input_ids = input_ids.masked_fill(input_ids == self.pad_token_id, self.mask_token_id)
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        return self.model.encode(input_ids, attention_mask)

    def encode_docs(self, texts: List[str]):
        batch = self._token_ids(texts, self.doc_maxlen - 1, padding="longest")
        input_ids = insert_prefix_token(batch["input_ids"], self.doc_marker_id)
        attention_mask = insert_prefix_token(batch["attention_mask"], 1)
        keep = attention_mask.bool()
        for token_id in self.skiplist:
            keep = keep & (input_ids != token_id)
        embeddings = self.model.encode(input_ids.to(self.device), attention_mask.to(self.device))
        return embeddings, keep.to(self.device)

    @torch.inference_mode()
    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        if not documents:
            return []
        query_emb = self.encode_queries([query])
        doc_emb, doc_keep = self.encode_docs(documents)
        # D @ Q^T -> [batch, doc_len, query_len], then max over document tokens.
        scores = torch.matmul(doc_emb, query_emb.transpose(1, 2))
        scores = scores.masked_fill(~doc_keep.unsqueeze(-1), -9999)
        return scores.max(dim=1).values.sum(dim=-1).float().tolist()


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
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
                done.add(json.loads(line)["pair_id"])
            except Exception:
                continue
    return done


def batched(lst: List[Any], batch_size: int):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: ColBERTReranker,
    instruction: str,
    batch_size: int,
) -> Dict[str, Any]:
    query = query_body(
        instruction,
        build_query_text(sample),
        reranker.tokenizer,
        reranker.content_budget,
    )
    valid_items = []
    for ev in sample.get("evidences", []):
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    if not valid_items:
        return {"pair_id": sample["pair_id"], "results": []}
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    scored = []
    for chunk in batched(valid_items, batch_size):
        documents = [doc_text for _, doc_text in chunk]
        scores = reranker.compute_scores(query, documents)
        if len(scores) != len(chunk):
            raise RuntimeError(
                f"Score count mismatch for pair_id={sample.get('pair_id')}: "
                f"got {len(scores)} scores for {len(chunk)} documents."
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
    return {"pair_id": sample["pair_id"], "results": scored}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default=DEFAULT_RERANK_TEST_PATH)
    parser.add_argument("--model_name", type=str, default="model/base_model/colbertv2.0")
    parser.add_argument("--max_length", type=int, default=DEFAULT_RERANK_MAX_LENGTH)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
    )
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--instruction", type=str, default=INSTRUCTION)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_RERANK_OUTPUT_DIR)
    parser.add_argument("--save_every", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_file_name = args.model_name.rstrip("/").split("/")[-1]
    output_path = os.path.join(args.output_dir, f"{input_file_name}_{model_file_name}.jsonl")

    print(f"Input path: {args.input_path}")
    print(f"Model: {args.model_name}")
    print(f"Model file name for output: {model_file_name}")
    print(f"Max length: {args.max_length}")
    print(f"Batch size: {args.batch_size}")
    print(f"Instruction: {args.instruction}")
    print("Score: ColBERT MaxSim (cosine, dim 128)")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = ColBERTReranker(
        model_name=args.model_name,
        max_length=args.max_length,
        dtype=args.dtype,
        device_map=args.device_map,
        instruction=args.instruction,
    )

    total = 0
    skipped = 0
    written = 0
    with open(args.input_path, "r", encoding="utf-8") as f:
        total_samples = sum(1 for _ in f)

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(iter_jsonl(args.input_path), desc="Reranking", total=total_samples):
            total += 1
            if sample["pair_id"] in done_pair_ids:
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
                print(f"written={written}, total={total}, skipped={skipped}")
        fout.flush()
        os.fsync(fout.fileno())

    print(f"Done. total={total}, skipped={skipped}, written={written}")
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()
