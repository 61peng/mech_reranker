import os
import json
import re
import numpy as np
from typing import List, Dict, Any, Tuple
import faiss


def sanitize_model_name(model_name: str) -> str:
    name = model_name.strip().split("/")[-1]
    name = re.sub(r"[^\w\-.]", "_", name)
    return name


def load_jsonl(jsonl_path: str) -> List[Dict[str, Any]]:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_faiss_index(embeddings: np.ndarray, use_gpu: bool = False) -> faiss.Index:
    """
    embeddings 必须已经做过 L2 normalize
    IndexFlatIP 对归一化向量等价于 cosine similarity
    """
    embeddings = embeddings.astype("float32")
    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)

    if use_gpu:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)

    index.add(embeddings)
    return index


def load_journal_data(
    journal_dir: str,
    model_name: str,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    model_tag = sanitize_model_name(model_name)

    jsonl_path = os.path.join(journal_dir, "pair_dataset.jsonl")
    emb_path = os.path.join(journal_dir, f"embeddings_{model_tag}.npy")

    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"Missing metadata file: {jsonl_path}")
    if not os.path.isfile(emb_path):
        raise FileNotFoundError(f"Missing embedding file: {emb_path}")

    metadata = load_jsonl(jsonl_path)
    embeddings = np.load(emb_path).astype("float32")

    if len(metadata) != len(embeddings):
        raise ValueError(
            f"Metadata size != embedding size: {len(metadata)} vs {len(embeddings)}"
        )

    return metadata, embeddings


def main():
    # ===== 1. 配置 =====
    base_data_dir = "data/pipeline_output/retrieval/step1_pair_data"
    model_name = "model/Qwen3-Embedding-8B"
    model_tag = sanitize_model_name(model_name)
    top_k = 100
    use_gpu_faiss = False
    batch_size = 1000  # 批量检索大小

    # ===== 2. 遍历加载所有期刊的 metadata 和 embedding =====
    global_metadata: List[Dict[str, Any]] = []
    global_embeddings_list: List[np.ndarray] = []
    global_journal_dirs: List[str] = []

    print(f"Scanning base directory: {base_data_dir}...")

    journal_dirs = []
    for item in sorted(os.listdir(base_data_dir)):
        journal_dir = os.path.join(base_data_dir, item)
        if not os.path.isdir(journal_dir):
            continue

        jsonl_path = os.path.join(journal_dir, "pair_dataset.jsonl")
        emb_path = os.path.join(journal_dir, f"embeddings_{model_tag}.npy")
        if not os.path.isfile(jsonl_path) or not os.path.isfile(emb_path):
            continue

        journal_dirs.append(journal_dir)

        try:
            meta, embs = load_journal_data(journal_dir=journal_dir, model_name=model_name)
            global_metadata.extend(meta)
            global_embeddings_list.append(embs)
            global_journal_dirs.extend([journal_dir] * len(meta))
            print(f"Loaded {len(meta)} pairs from {item}", flush=True)
        except Exception as e:
            print(f"Error loading {item}: {e}")

    if not global_metadata:
        print("No data loaded. Please check your directories.")
        return

    # 拼接全局向量
    global_embeddings = np.vstack(global_embeddings_list).astype("float32")
    total_pairs = len(global_metadata)

    print(f"\nTotal pairs loaded globally: {total_pairs}", flush=True)
    print(f"Global embeddings shape: {global_embeddings.shape}", flush=True)

    # ===== 3. 建全局 FAISS 索引 =====
    print("\nBuilding global FAISS index...")
    index = build_faiss_index(global_embeddings, use_gpu=use_gpu_faiss)
    print("FAISS index built successfully.")

    # ===== 4. 为每个期刊提前打开输出文件句柄 =====
    print("\nOpening output files...")
    output_files = {}
    try:
        for journal_dir in journal_dirs:
            out_path = os.path.join(
                journal_dir,
                f"retrieved_pairs_{model_tag}_top{top_k}.jsonl"
            )
            output_files[journal_dir] = open(out_path, "w", encoding="utf-8")
            print(f"Ready to write: {out_path}")

        # ===== 5. 批量全局自检索（保留自身） =====
        print(f"\nStarting global self-retrieval (Batch size: {batch_size})...", flush=True)

        # 保留自身，所以直接检索 top_k
        search_k = top_k

        for i in range(0, total_pairs, batch_size):
            end_idx = min(i + batch_size, total_pairs)
            query_vectors = global_embeddings[i:end_idx]

            # 批量检索
            batch_scores, batch_indices = index.search(query_vectors, search_k)

            for j in range(len(query_vectors)):
                global_idx = i + j
                query_meta = global_metadata[global_idx]
                query_journal_dir = global_journal_dirs[global_idx]

                row_scores = batch_scores[j]
                row_indices = batch_indices[j]

                retrieved_items = []
                for rank, (score, idx) in enumerate(zip(row_scores, row_indices), start=1):
                    if idx < 0:
                        continue

                    hit_meta = global_metadata[idx]

                    # 精简保存字段
                    retrieved_items.append({
                        "rank": rank,
                        "score": float(score),
                        "pair_id": hit_meta["pair_id"],
                        "doi": hit_meta.get("doi", ""),
                        "link": hit_meta.get("link", ""),
                        "aspect_idx": hit_meta.get("aspect_idx", ""),
                        "source_path": hit_meta.get("source_path", ""),
                    })

                # 精简 query 侧字段
                out_record = {
                    "query_pair_id": query_meta["pair_id"],
                    "query_doi": query_meta.get("doi", ""),
                    "query_link": query_meta.get("link", ""),
                    "query_aspect_idx": query_meta.get("aspect_idx", ""),
                    "top_k_results": retrieved_items,
                }

                output_files[query_journal_dir].write(
                    json.dumps(out_record, ensure_ascii=False) + "\n"
                )

            processed = end_idx
            if processed % 10000 == 0 or processed >= total_pairs:
                print(f"Processed {processed} / {total_pairs} queries...", flush=True)

    finally:
        for f in output_files.values():
            f.close()

    print("\nAll done!")


if __name__ == "__main__":
    main()