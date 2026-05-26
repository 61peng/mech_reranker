import os
import re
import sys
import json
import argparse
import urllib.request
from typing import List, Dict, Any, Set, Optional

from tqdm import tqdm
from huggingface_hub import snapshot_download


project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from utils.build_prompt import build_query_text, build_doc_text


# =========================================================
# 1. Basic IO
# =========================================================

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


# =========================================================
# 2. Download / import official inference code
# =========================================================

def ensure_matroyshka_inference_code(
    inference_code_dir: str,
    auto_download: bool = True,
):
    """
    Avoid git clone; download only the official inference source files needed.
    If the server is offline, place these 4 files in inference_code_dir manually.
    """
    os.makedirs(inference_code_dir, exist_ok=True)

    base_url = (
        "https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/"
        "master/research/Matroyshka_reranker/inference"
    )

    required_files = [
        "__init__.py",
        "mistral_config.py",
        "mistral_model.py",
        "rank_model.py",
    ]

    missing = [
        fn for fn in required_files
        if not os.path.exists(os.path.join(inference_code_dir, fn))
    ]

    if missing and not auto_download:
        raise FileNotFoundError(
            f"Missing official Matroyshka inference files: {missing}. "
            f"Please put them into {inference_code_dir}."
        )

    for fn in missing:
        url = f"{base_url}/{fn}"
        dst = os.path.join(inference_code_dir, fn)
        print(f"Downloading {fn} -> {dst}")
        urllib.request.urlretrieve(url, dst)

    if inference_code_dir not in sys.path:
        sys.path.insert(0, inference_code_dir)


# =========================================================
# 3. Helper functions
# =========================================================

def parse_int_list(x: str) -> List[int]:
    """
    Example:
    "8,16" -> [8, 16]
    "20,24" -> [20, 24]
    """
    if x is None or x.strip() == "":
        return []

    return [int(v.strip()) for v in x.split(",") if v.strip()]


def normalize_score(x) -> float:
    """
    MatroyshkaReranker may return list / tuple / tensor / ndarray with multiple cutoff_layers.
    Use the last score as the final ranking score.
    """
    try:
        import torch
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().float().view(-1).tolist()
    except Exception:
        pass

    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            x = x.reshape(-1).tolist()
    except Exception:
        pass

    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return 0.0
        return normalize_score(x[-1])

    try:
        return float(x)
    except Exception:
        return 0.0


def resolve_model_and_peft_path(
    model_name_or_path: str,
    peft_path: Optional[str],
    cache_dir: str,
):
    """
    Use model_name_or_path directly if it is a local path;
    otherwise snapshot_download from Hugging Face.
    """
    model_path = model_name_or_path


    if peft_path is None or peft_path == "" or peft_path.lower() == "auto":
        auto_peft = os.path.join(model_path, "compensate", "layer", "full")
        if os.path.exists(auto_peft):
            peft_paths = [auto_peft]
        else:
            print(
                f"[WARN] Auto PEFT path not found: {auto_peft}. "
                f"Will try to load without peft_path."
            )
            peft_paths = []
    else:
        peft_paths = [p.strip() for p in peft_path.split(",") if p.strip()]

    return model_path, peft_paths


# =========================================================
# 4. Matroyshka reranker wrapper
# =========================================================

class MatroyshkaBaselineReranker:
    def __init__(
        self,
        model_name_or_path: str,
        peft_path: Optional[str],
        cache_dir: str,
        use_fp16: bool,
        compress_ratio: int,
        compress_layers: List[int],
        cutoff_layers: List[int],
        inference_code_dir: str,
        auto_download_inference_code: bool,
    ):
        ensure_matroyshka_inference_code(
            inference_code_dir=inference_code_dir,
            auto_download=auto_download_inference_code,
        )

        from rank_model import MatroyshkaReranker

        model_path, peft_paths = resolve_model_and_peft_path(
            model_name_or_path=model_name_or_path,
            peft_path=peft_path,
            cache_dir=cache_dir,
        )

        print(f"Resolved model path: {model_path}")
        print(f"Resolved peft paths: {peft_paths}")
        print(f"compress_ratio: {compress_ratio}")
        print(f"compress_layers: {compress_layers}")
        print(f"cutoff_layers: {cutoff_layers}")

        self.reranker = MatroyshkaReranker(
            model_name_or_path=model_path,
            peft_path=peft_paths,
            use_fp16=use_fp16,
            cache_dir=cache_dir,
            compress_ratio=compress_ratio,
            compress_layers=compress_layers,
            cutoff_layers=cutoff_layers,
        )

    def compute_scores(self, pairs: List[List[str]]) -> List[float]:
        """
        pairs: [[query, passage], [query, passage], ...]

        With cutoff_layers=[20,24], MatroyshkaReranker usually returns:
        [
            [score_layer20_pair1, score_layer20_pair2, ...],
            [score_layer24_pair1, score_layer24_pair2, ...]
        ]

        By default, use scores from the last cutoff layer as the final score.
        """
        raw_scores = self.reranker.compute_score(pairs)

        # For a single pair, some implementations return a scalar directly
        if not isinstance(raw_scores, list):
            return [normalize_score(raw_scores)]

        # Multiple cutoff_layers:
        # raw_scores = [scores_layer_1, scores_layer_2, ...]
        if (
            len(raw_scores) > 0
            and isinstance(raw_scores[0], (list, tuple))
        ):
            final_layer_scores = raw_scores[-1]

            if len(final_layer_scores) != len(pairs):
                raise ValueError(
                    f"Score number mismatch: got {len(final_layer_scores)} scores "
                    f"for {len(pairs)} pairs. raw_scores outer len={len(raw_scores)}"
                )

            return [normalize_score(s) for s in final_layer_scores]

        # Single cutoff_layer:
        # raw_scores = [score_pair1, score_pair2, ...]
        if len(raw_scores) != len(pairs):
            raise ValueError(
                f"Score number mismatch: got {len(raw_scores)} scores "
                f"for {len(pairs)} pairs."
            )

        return [normalize_score(s) for s in raw_scores]


# =========================================================
# 5. Rerank one sample
# =========================================================

def rerank_one_sample_matroyshka(
    sample: Dict[str, Any],
    reranker: MatroyshkaBaselineReranker,
    batch_size: int,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    valid_items = []

    for ev in evidences:
        doc_text = build_doc_text(ev)
        if not doc_text:
            continue

        valid_items.append((ev, doc_text))

    if not valid_items:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    scored = []

    for chunk in batched(valid_items, batch_size):
        pairs = [
            [query_text, doc_text]
            for ev, doc_text in chunk
        ]

        scores = reranker.compute_scores(pairs)

        if len(scores) != len(chunk):
            raise ValueError(
                f"Batch score mismatch: got {len(scores)} scores for {len(chunk)} pairs."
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

    return {
        "pair_id": sample["pair_id"],
        "results": scored
    }


# =========================================================
# 6. Args
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    # Paths
    parser.add_argument(
        "--input_path",
        type=str,
        default="dataset/test_099_dedup.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output/baseline_v2",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
    )

    # Model
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="model/base_model/Matroyshka-ReRanker-passage",
    )
    parser.add_argument(
        "--peft_path",
        type=str,
        default="auto",
        help=(
            "Use 'auto' to locate compensate/layer/full under the downloaded model path. "
            "Or provide comma-separated local peft paths."
        ),
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="./model_cache",
    )

    # Official inference code
    parser.add_argument(
        "--inference_code_dir",
        type=str,
        default="third_party/inference",
    )
    parser.add_argument(
        "--auto_download_inference_code",
        action="store_false",
        default=True,
    )
    parser.add_argument(
        "--no_auto_download_inference_code",
        dest="auto_download_inference_code",
        action="store_true",
    )

    # Matroyshka compression config
    parser.add_argument(
        "--compress_ratio",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--compress_layers",
        type=str,
        default="",
    )
    parser.add_argument(
        "--cutoff_layers",
        type=str,
        default="24",
    )

    # Runtime
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--use_fp16",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no_use_fp16",
        dest="use_fp16",
        action="store_false",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Set to 20 for quick testing. None means run all samples.",
    )
    parser.add_argument(
        "--flush_every",
        type=int,
        default=10,
    )

    return parser.parse_args()


# =========================================================
# 7. Main
# =========================================================

def main():
    args = parse_args()

    compress_layers = parse_int_list(args.compress_layers)
    cutoff_layers = parse_int_list(args.cutoff_layers)

    safe_model_name = args.model_name_or_path.rstrip("/").split("/")[-1]

    if args.output_name is not None:
        output_file_name = args.output_name
    else:
        output_file_name = f"test_{safe_model_name}.jsonl"

    output_path = os.path.join(args.output_dir, output_file_name)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    done_pair_ids = load_done_pair_ids(output_path)

    print(f"Input path: {args.input_path}")
    print(f"Output path: {output_path}")
    print(f"Model: {args.model_name_or_path}")
    print(f"PEFT path: {args.peft_path}")
    print(f"Already done pair_ids: {len(done_pair_ids)}")
    print(f"Batch size: {args.batch_size}")

    reranker = MatroyshkaBaselineReranker(
        model_name_or_path=args.model_name_or_path,
        peft_path=args.peft_path,
        cache_dir=args.cache_dir,
        use_fp16=args.use_fp16,
        compress_ratio=args.compress_ratio,
        compress_layers=compress_layers,
        cutoff_layers=cutoff_layers,
        inference_code_dir=args.inference_code_dir,
        auto_download_inference_code=args.auto_download_inference_code,
    )

    total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(
            iter_jsonl(args.input_path),
            desc="Matroyshka Re-Ranker",
            total=total_samples,
        ):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            try:
                result = rerank_one_sample_matroyshka(
                    sample=sample,
                    reranker=reranker,
                    batch_size=args.batch_size,
                )
            except Exception as e:
                print(f"[ERROR] pair_id={pair_id}: {e}")
                continue

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % args.flush_every == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"written={written}, total={total}, skipped={skipped}")

            if args.max_samples is not None and written >= args.max_samples:
                print(f"max_samples={args.max_samples} reached. Stopping.")
                break

    print(f"Done. total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()