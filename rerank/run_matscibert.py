import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6"
import sys
# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
import json
import argparse
from typing import List, Dict, Any, Set

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
# from utils.build_prompt import build_doc_text

def build_query_text(sample):
    cause = sample.get("cause_aspect", "")
    effect = sample.get("effect_aspect", "")
    return f"In materials science, what evidence explains why {cause} leads to {effect}?"

def build_doc_text(ev: Dict[str, Any]) -> str:
    statement = str(ev.get("statement", "")).strip()
    context = str(ev.get("original_context", "")).strip()

    if statement and context:
        return f"evidence: Statement: {statement} Context: {context}"
    if statement:
        return "evidence: " + statement
    if context:
        return "evidence: " + context
    return ""

class MatsciBERTRetriever:
    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        dtype: str = "float32",
        device: str = "cuda",
        pooling: str = "cls",
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.pooling = pooling
        self.max_length = max_length
        self.torch_dtype = self._parse_dtype(dtype)

        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
        ).to(self.device).eval()

        # BERT models often behave poorly with forced bf16/fp16 on older stacks
        # Cast only on CUDA when the user explicitly requests it
        if self.device.type == "cuda" and self.torch_dtype in [torch.float16, torch.bfloat16]:
            self.model = self.model.to(self.torch_dtype)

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

    def _mean_pooling(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    @torch.no_grad()
    def encode_texts(self, texts: List[str], batch_size: int = 16) -> torch.Tensor:
        all_embs = []

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]

            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            outputs = self.model(**inputs)

            if self.pooling == "cls":
                emb = outputs.last_hidden_state[:, 0, :]
            elif self.pooling == "mean":
                emb = self._mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
            else:
                raise ValueError(f"Unsupported pooling: {self.pooling}")

            emb = F.normalize(emb, p=2, dim=1)
            all_embs.append(emb.cpu())

        return torch.cat(all_embs, dim=0)

    @torch.no_grad()
    def compute_scores(
        self,
        query_text: str,
        doc_texts: List[str],
        doc_batch_size: int = 16,
    ) -> List[float]:
        query_emb = self.encode_texts([query_text], batch_size=1)   # [1, d]
        doc_embs = self.encode_texts(doc_texts, batch_size=doc_batch_size)  # [n, d]

        # Dot product of normalized vectors equals cosine similarity
        scores = torch.matmul(doc_embs, query_emb[0])  # [n]
        return scores.tolist()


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


def rerank_one_sample(
    sample: Dict[str, Any],
    retriever: MatsciBERTRetriever,
    batch_size: int = 16,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    valid_items = []
    doc_texts = []

    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append(ev)
            doc_texts.append(doc_text)

    if len(doc_texts) == 0:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    scores = retriever.compute_scores(
        query_text=query_text,
        doc_texts=doc_texts,
        doc_batch_size=batch_size,
    )

    scored = []
    for ev, score in zip(valid_items, scores):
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
    parser.add_argument("--input_path", type=str, default="dataset/test_easy.jsonl")
    parser.add_argument("--model_name", type=str, default="model/matscibert")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"]
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--pooling", type=str, default="mean", choices=["cls", "mean"])
    args = parser.parse_args()

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_name = args.model_name.split("/")[-1]
    print(f"Model file name for output: {model_name}")

    output_path = f"output/{input_file_name}_{model_name}_{args.pooling}.jsonl"
    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    retriever = MatsciBERTRetriever(
        model_name=args.model_name,
        max_length=args.max_length,
        dtype=args.dtype,
        device=args.device,
        pooling=args.pooling,
    )

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

        for sample in tqdm(iter_jsonl(args.input_path), desc="Retrieving", total=total_samples):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            result = rerank_one_sample(
                sample=sample,
                retriever=retriever,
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