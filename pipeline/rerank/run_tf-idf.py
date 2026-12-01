import os
import sys
# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
import json
import argparse
import re
import math
from typing import List, Dict, Any, Set
from collections import Counter, defaultdict

from tqdm import tqdm
from utils.build_prompt import build_query_text, build_doc_text



class TFIDFReranker:
    def __init__(self, sublinear_tf: bool = True, smooth_idf: bool = True):
        self.sublinear_tf = sublinear_tf
        self.smooth_idf = smooth_idf

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", str(text).lower())

    def _tf_weight(self, tf: int) -> float:
        if tf <= 0:
            return 0.0
        if self.sublinear_tf:
            return 1.0 + math.log(tf)
        return float(tf)

    def _build_idf(self, tokenized_docs: List[List[str]]) -> Dict[str, float]:
        N = len(tokenized_docs)
        df = defaultdict(int)

        for doc in tokenized_docs:
            for term in set(doc):
                df[term] += 1

        idf = {}
        for term, dfi in df.items():
            if self.smooth_idf:
                idf[term] = math.log((1 + N) / (1 + dfi)) + 1.0
            else:
                idf[term] = math.log(N / dfi) if dfi > 0 else 0.0
        return idf

    def _build_tfidf_vector(self, tokens: List[str], idf: Dict[str, float]) -> Dict[str, float]:
        tf = Counter(tokens)
        vec = {}
        for term, cnt in tf.items():
            if term in idf:
                vec[term] = self._tf_weight(cnt) * idf[term]
        return vec

    @staticmethod
    def _l2_norm(vec: Dict[str, float]) -> float:
        return math.sqrt(sum(v * v for v in vec.values()))

    @staticmethod
    def _cosine(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        if not vec1 or not vec2:
            return 0.0

        if len(vec1) > len(vec2):
            vec1, vec2 = vec2, vec1

        dot = 0.0
        for term, v in vec1.items():
            dot += v * vec2.get(term, 0.0)

        norm1 = TFIDFReranker._l2_norm(vec1)
        norm2 = TFIDFReranker._l2_norm(vec2)

        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return dot / (norm1 * norm2)

    def compute_scores(self, query: str, docs: List[str]) -> List[float]:
        if not docs:
            return []

        tokenized_docs = [self.tokenize(doc) for doc in docs]
        tokenized_query = self.tokenize(query)

        idf = self._build_idf(tokenized_docs)

        query_vec = self._build_tfidf_vector(tokenized_query, idf)
        doc_vecs = [self._build_tfidf_vector(doc_tokens, idf) for doc_tokens in tokenized_docs]

        scores = [self._cosine(query_vec, doc_vec) for doc_vec in doc_vecs]
        return scores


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
    reranker: TFIDFReranker,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    valid_evs = []
    doc_texts = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_evs.append(ev)
            doc_texts.append(doc_text)

    scores = reranker.compute_scores(query_text, doc_texts)

    scored = []
    for ev, score in zip(valid_evs, scores):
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
    parser.add_argument("--input_path", type=str, default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl")
    args = parser.parse_args()

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_name = "tfidf"

    os.makedirs("output", exist_ok=True)
    output_path = f"data/pipeline_output/rerank/revision/baseline/{input_file_name}_{model_name}.jsonl"

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = TFIDFReranker()

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

        for sample in tqdm(iter_jsonl(args.input_path), desc="TF-IDF Reranking", total=total_samples):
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

            if written % 100 == 0:
                fout.flush()
                os.fsync(fout.fileno())

    print(f"Done. total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()