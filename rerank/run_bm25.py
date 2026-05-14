import os
import json
import argparse
import re
from typing import List, Dict, Any, Set

from tqdm import tqdm
from rank_bm25 import BM25Okapi

def build_query_text(sample: Dict[str, Any]) -> str:
    """
    你当前任务的 query 文本构造方式。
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
    evidence 文本构造方式。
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


class BM25Reranker:
    def __init__(self):
        # 如果处理的是中文，建议在这里引入 jieba 并替换 tokenizer
        pass

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        基础的英文/字母数字分词器。
        如果是特定领域的材料科学，或者包含中文，建议修改分词逻辑（比如使用 jieba.lcut）。
        """
        return re.findall(r'\w+', str(text).lower())

    def compute_scores(self, query: str, docs: List[str]) -> List[float]:
        if not docs:
            return []
        
        # 1. 对候选文档进行分词并构建 BM25 索引
        tokenized_docs = [self.tokenize(doc) for doc in docs]
        bm25 = BM25Okapi(tokenized_docs)
        
        # 2. 对 Query 进行分词并打分
        tokenized_query = self.tokenize(query)
        scores = bm25.get_scores(tokenized_query)
        
        return scores.tolist()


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


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: BM25Reranker,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    # 过滤空文本 evidence
    valid_evs = []
    doc_texts = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_evs.append(ev)
            doc_texts.append(doc_text)

    # 计算 BM25 分数
    scores = reranker.compute_scores(query_text, doc_texts)

    # 组装结果
    scored = []
    for ev, score in zip(valid_evs, scores):
        scored.append({
            "evidence_id": ev["evidence_id"],
            "score": float(score),
            "label": bool(ev.get("label", False)),
        })

    # 按分数降序排序并赋予 rank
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
    #移除了不需要的超参数 (batch_size, dtype, device_map 等)，让脚本更干净。
    args = parser.parse_args()
    
    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_name = "bm25"
    
    # 保持断点续传的目录和文件结构一致
    os.makedirs("output", exist_ok=True)
    output_path = f"output/{input_file_name}_{model_name}.jsonl"
    
    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = BM25Reranker()

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        # 获取总行数以支持 tqdm 进度条
        total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))
        
        for sample in tqdm(iter_jsonl(args.input_path), desc="BM25 Reranking", total=total_samples):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            result = rerank_one_sample(
                sample=sample,
                reranker=reranker,
            )

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            # BM25 速度很快，但为了安全起见我们还是保留 flush 逻辑
            if written % 100 == 0:
                fout.flush()
                os.fsync(fout.fileno())

    print(f"Done. total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()