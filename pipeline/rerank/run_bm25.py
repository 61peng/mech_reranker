import os
import sys
# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
import json
import argparse
import re
from typing import List, Dict, Any, Set

from tqdm import tqdm
from rank_bm25 import BM25Okapi

from utils.build_prompt import build_query_text, build_doc_text



class BM25Reranker:
    def __init__(self):
        # For Chinese text, consider using jieba here instead of the default tokenizer
        pass

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        Basic English/alphanumeric tokenizer.
        For domain-specific materials science text or Chinese, customize tokenization (e.g. jieba.lcut).
        """
        return re.findall(r'\w+', str(text).lower())

    def compute_scores(self, query: str, docs: List[str]) -> List[float]:
        if not docs:
            return []
        
        # 1. Tokenize candidate documents and build BM25 index
        tokenized_docs = [self.tokenize(doc) for doc in docs]
        bm25 = BM25Okapi(tokenized_docs)
        
        # 2. Tokenize query and score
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

    # Filter out empty evidence texts
    valid_evs = []
    doc_texts = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_evs.append(ev)
            doc_texts.append(doc_text)

    # Compute BM25 scores
    scores = reranker.compute_scores(query_text, doc_texts)

    # Build result list
    scored = []
    for ev, score in zip(valid_evs, scores):
        scored.append({
            "evidence_id": ev["evidence_id"],
            "score": float(score),
            "label": bool(ev.get("label", False)),
        })

    # Sort by score descending and assign ranks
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
    # No unused hyperparameters (batch_size, dtype, device_map, etc.) for a leaner script.
    args = parser.parse_args()
    
    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_name = "bm25"
    
    # Keep output directory layout consistent with resume/checkpointing
    os.makedirs("output", exist_ok=True)
    output_path = f"data/pipeline_output/rerank/revision/baseline/{input_file_name}_{model_name}.jsonl"
    
    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = BM25Reranker()

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        # Count lines for tqdm progress bar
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

            # BM25 is fast; flush periodically for safety
            if written % 100 == 0:
                fout.flush()
                os.fsync(fout.fileno())

    print(f"Done. total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()