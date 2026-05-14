import os
import json
import argparse
from typing import List, Dict, Any, Set, Iterable

import torch
from tqdm import tqdm
from transformers import AutoModel


def format_instruction(instruction: str, query: str) -> str:
    """
    jina-reranker-v3 的 query 构造方式：
    保持和原脚本一致，把 instruction 与 query 合并。
    """
    return (
        f"<Instruct>: {instruction}\n"
        f"<Query>: {query}"
    )


def build_query_text(sample: Dict[str, Any]) -> str:
    """
    query 文本构造方式与原脚本保持一致。
    默认直接用 pair_text；如果没有，就回退到结构化拼接。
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
    evidence 文本构造方式与原脚本保持一致。
    primary 一般有 statement；
    secondary 可能没有 statement，常见是 original_context。
    """
    if ev.get("statement"):
        return str(ev["statement"]).strip()

    if ev.get("original_context"):
        return str(ev["original_context"]).strip()

    # 最后兜底：把少量关键字段拼起来
    fields = []
    for k in ["statement", "original_context", "type"]:
        if ev.get(k):
            fields.append(f"{k}: {ev[k]}")
    return "\n".join(fields).strip()


class JinaReranker:
    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        device: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = self._parse_dtype(dtype)

        # 关键：这里必须用 AutoModel，而不是 AutoModelForSequenceClassification
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=self.dtype if self.device == "cuda" else torch.float32,
            trust_remote_code=True,
        )

        # 有些 custom model 不一定支持 .to() 后再 rerank，但大多数是可以的
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)

        if hasattr(self.model, "eval"):
            self.model.eval()

        # 启动时就做保护检查，避免跑到中途才炸
        if not hasattr(self.model, "rerank"):
            raise RuntimeError(
                f"Model loaded as {type(self.model).__name__}, but no `rerank()` method was found. "
                "Please load jina-reranker-v3 with AutoModel(..., trust_remote_code=True), "
                "and ensure the local model directory is a full snapshot."
            )

    @staticmethod
    def _parse_dtype(dtype: str):
        dtype = dtype.lower()
        if dtype in ["float16", "fp16"]:
            return torch.float16
        if dtype in ["bfloat16", "bf16"]:
            return torch.bfloat16
        if dtype in ["float32", "fp32"]:
            return torch.float32
        if dtype == "auto":
            return "auto"
        raise ValueError(f"Unsupported dtype: {dtype}")

    @torch.no_grad()
    def compute_scores(
        self,
        query: str,
        documents: List[str],
        max_length: int = 1024,
    ) -> List[float]:
        """
        返回与 documents 原顺序对齐的 score 列表。
        jina-reranker-v3 的 rerank 返回通常是按分数降序排序后的结果，
        因此这里需要根据返回内容恢复到原 documents 顺序。
        """
        if not documents:
            return []

        results = self.model.rerank(
            query,
            documents,
        )

        # 优先按 index 恢复原顺序
        if len(results) > 0 and "index" in results[0]:
            scores = [0.0] * len(documents)
            for r in results:
                idx = int(r["index"])
                scores[idx] = float(r["relevance_score"])
            return scores

        # 如果没有 index，则尝试用 document 文本匹配恢复
        # 这种方式在文档重复时可能有歧义，所以 index 更可靠
        used = [False] * len(documents)
        scores = [0.0] * len(documents)

        for r in results:
            doc = r.get("document", None)
            score = float(r["relevance_score"])
            if doc is None:
                continue
            for i, d in enumerate(documents):
                if (not used[i]) and d == doc:
                    scores[i] = score
                    used[i] = True
                    break

        return scores


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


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
                x = json.loads(line)
                done.add(x["pair_id"])
            except Exception:
                continue
    return done


def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: JinaReranker,
    instruction: str,
    max_length: int = 1024,
) -> Dict[str, Any]:
    raw_query_text = build_query_text(sample)
    query_text = format_instruction(instruction, raw_query_text)

    evidences = sample.get("evidences", [])

    # 过滤空文本 evidence
    valid_items = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    if not valid_items:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    documents = [doc_text for _, doc_text in valid_items]
    scores = reranker.compute_scores(
        query=query_text,
        documents=documents,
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
    parser.add_argument("--input_path", type=str, default="dataset/test_easy.jsonl")
    parser.add_argument("--model_name", type=str, default="model/jina-reranker-v3")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["auto", "bfloat16", "bf16", "float16", "fp16", "float32", "fp32"]
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--instruction",
        type=str,
        default="Given a causal relationship in materials science, retrieve evidence that best explain the causal mechanisms behind relationship."
    )
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--save_every", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_file_name = args.model_name.rstrip("/").split("/")[-1]
    print(f"Model file name for output: {model_file_name}")

    output_path = os.path.join(args.output_dir, f"{input_file_name}_{model_file_name}.jsonl")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = JinaReranker(
        model_name=args.model_name,
        dtype=args.dtype,
        device=args.device,
    )

    total = 0
    skipped = 0
    written = 0

    with open(args.input_path, "r", encoding="utf-8") as f:
        total_samples = sum(1 for _ in f)

    with open(output_path, "a", encoding="utf-8") as fout:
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
                max_length=args.max_length,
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