import os
import json
import argparse
from typing import List, Dict, Any, Set, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer
from adapters import AutoAdapterModel


def build_query_text(sample: Dict[str, Any]) -> str:
    """
    Query text construction:
    prefer pair_text; otherwise fall back to structured fields.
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
    Evidence text construction:
    primary usually has statement; secondary may only have original_context.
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


class Specter2Embedder:
    """
    SPECTER2-family embeddings:
    - query_encoder: recommended allenai/specter2_adhoc_query
    - doc_encoder:   recommended allenai/specter2

    Both load from allenai/specter2_base + adapters.
    """
    def __init__(
        self,
        base_model_name: str = "allenai/specter2_base",
        query_adapter_name: str = "allenai/specter2_adhoc_query",
        doc_adapter_name: str = "allenai/specter2",
        max_length: int = 512,
        dtype: str = "float32",
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.torch_dtype = self._parse_dtype(dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)

        # query encoder
        self.query_model = AutoAdapterModel.from_pretrained(
            base_model_name,
            torch_dtype=self.torch_dtype,
        )
        self.query_model.load_adapter(
            query_adapter_name,
            source="hf",
            load_as="query_adapter",
            set_active=True,
        )
        self.query_model.to(self.device).eval()

        # doc encoder
        self.doc_model = AutoAdapterModel.from_pretrained(
            base_model_name,
            torch_dtype=self.torch_dtype,
        )
        self.doc_model.load_adapter(
            doc_adapter_name,
            source="hf",
            load_as="doc_adapter",
            set_active=True,
        )
        self.doc_model.to(self.device).eval()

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

    def _encode_texts(
        self,
        texts: List[str],
        model: AutoAdapterModel,
    ) -> torch.Tensor:
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            # Official example: use [CLS] embedding
            emb = outputs.last_hidden_state[:, 0, :]
            emb = F.normalize(emb, p=2, dim=-1)

        return emb

    def encode_queries(self, texts: List[str]) -> torch.Tensor:
        return self._encode_texts(texts, self.query_model)

    def encode_docs(self, texts: List[str]) -> torch.Tensor:
        return self._encode_texts(texts, self.doc_model)

    @torch.no_grad()
    def compute_scores(
        self,
        query_text: str,
        doc_texts: List[str],
        batch_size: int = 32,
    ) -> List[float]:
        query_emb = self.encode_queries([query_text])  # [1, d]

        scores = []
        for chunk in batched(doc_texts, batch_size):
            doc_embs = self.encode_docs(chunk)  # [b, d]
            chunk_scores = torch.matmul(doc_embs, query_emb.T).squeeze(-1)  # cosine since normalized
            scores.extend(chunk_scores.detach().cpu().tolist())

        return scores


def rerank_one_sample(
    sample: Dict[str, Any],
    embedder: Specter2Embedder,
    batch_size: int = 32,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    valid_items: List[Tuple[Dict[str, Any], str]] = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    if not valid_items:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    doc_texts = [doc_text for _, doc_text in valid_items]
    scores = embedder.compute_scores(
        query_text=query_text,
        doc_texts=doc_texts,
        batch_size=batch_size,
    )

    scored = []
    for (ev, _), score in zip(valid_items, scores):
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
    parser.add_argument("--output_dir", type=str, default="output")

    parser.add_argument("--base_model_name", type=str, default="model/specter2_base")
    parser.add_argument("--query_adapter_name", type=str, default="model/specter2_adhoc_query")
    parser.add_argument("--doc_adapter_name", type=str, default="model/specter2")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"]
    )
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    output_tag = (
        f"{args.query_adapter_name.split('/')[-1]}"
        f"_{args.doc_adapter_name.split('/')[-1]}"
    )
    output_path = os.path.join(args.output_dir, f"{input_file_name}_{output_tag}.jsonl")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    embedder = Specter2Embedder(
        base_model_name=args.base_model_name,
        query_adapter_name=args.query_adapter_name,
        doc_adapter_name=args.doc_adapter_name,
        max_length=args.max_length,
        dtype=args.dtype,
        device=args.device,
    )

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

        for sample in tqdm(iter_jsonl(args.input_path), desc="Embedding-Rerank", total=total_samples):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            result = rerank_one_sample(
                sample=sample,
                embedder=embedder,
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