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


class QLMDirichletReranker:
    def __init__(self, mu: float = 1000.0):
        self.mu = mu

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", str(text).lower())

    def compute_scores(self, query: str, docs: List[str]) -> List[float]:
        if not docs:
            return []

        tokenized_docs = [self.tokenize(doc) for doc in docs]
        query_tokens = self.tokenize(query)

        if not query_tokens:
            return [0.0 for _ in docs]

        collection_tf = Counter()
        collection_len = 0

        for doc_tokens in tokenized_docs:
            collection_tf.update(doc_tokens)
            collection_len += len(doc_tokens)

        if collection_len == 0:
            return [0.0 for _ in docs]

        scores = []
        for doc_tokens in tokenized_docs:
            doc_tf = Counter(doc_tokens)
            doc_len = len(doc_tokens)

            score = 0.0
            for term in query_tokens:
                p_wc = collection_tf[term] / collection_len
                p_td = (doc_tf[term] + self.mu * p_wc) / (doc_len + self.mu)
                if p_td > 0:
                    score += math.log(p_td)
                else:
                    score += -1e10

            scores.append(score)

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
    reranker: QLMDirichletReranker,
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
    parser.add_argument("--mu", type=float, default=1000.0)
    args = parser.parse_args()

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_name = f"qlm_dirichlet_mu{int(args.mu)}"

    os.makedirs("output", exist_ok=True)
    output_path = f"data/pipeline_output/rerank/revision/baseline/{input_file_name}_{model_name}.jsonl"

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = QLMDirichletReranker(mu=args.mu)

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

        for sample in tqdm(iter_jsonl(args.input_path), desc="QLM Dirichlet Reranking", total=total_samples):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            result = rerank_one_sample(sample, reranker)

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % 100 == 0:
                fout.flush()
                os.fsync(fout.fileno())

    print(f"Done. total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()