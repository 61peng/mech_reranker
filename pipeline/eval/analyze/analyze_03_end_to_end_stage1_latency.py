#!/usr/bin/env python3
"""Measure Table-6 stage-1 latency (ms/q) for DER/RER × BM25|Qwen.

Columns
-------
candidate_construction  query embedding encode time (Qwen only; BM25 = —)
retrieval               BM25/FAISS search time
evidence_aggregation    relation→evidence fill (RER only; DER = —)
reranking               wall_sec / n_queries from prior 2000-q runs (not re-run)
total                   sum of the applicable columns above

BM25 numbers are reused from step8_bm25_retrieval/summary.json.
Rerank numbers are supplied as wall seconds on 2000 queries.
Qwen DER/RER stage-1 is timed on a random subset of queries (default 100).

Query encode goes through the remote Embedding API (server-side GPU possible).
Exact FlatIP search backends:
  --search-backend faiss_cpu   (default)
  --search-backend faiss_gpu   (needs faiss built for this GPU arch; pip wheel
                                is often sm_80-only → fails on H100 with CUDA 209)
  --search-backend torch       (recommended on H100; exact matmul+topk)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.retrieval.step8_bm25_retrieval import (  # noqa: E402
    fill_relation_evidences,
    latency_summary,
)
from utils.build_prompt import INSTRUCTION  # noqa: E402

_MECH = Path("/public/home/lab2/project/mech_chain")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


EmbeddingClient = _load_module(
    "mech_embedding_client", _MECH / "utils" / "embedding_client.py"
).EmbeddingClient

DEFAULT_QUERIES = (
    _REPO / "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
)
DEFAULT_BM25_SUMMARY = (
    _REPO / "data/pipeline_output/retrieval/step8_bm25_retrieval/summary.json"
)
DEFAULT_RELATIONS_JSONL = (
    _REPO / "data/pipeline_output/retrieval/step8_bm25_retrieval/relations.jsonl"
)
DEFAULT_PAIR_DATA = _REPO / "data/pipeline_output/retrieval/step1_pair_data"
DEFAULT_EVIDENCE_DIR = (
    _MECH
    / "data_prepare"
    / "data"
    / "00_source_data"
    / "embedding"
    / "evidence_embedding"
)
DEFAULT_OUT = _REPO / "data/analysis/03_end_to_end_stage1_latency"

# Prior Mech-Ranker wall times on the full 2000-query test set (seconds).
DEFAULT_RERANK_WALL_SEC = {
    "0.6B": 1504.6,
    "4B": 4024.6,
    "8B": 5172.3,
}
DEFAULT_RERANK_N = 2000


def format_query(pair_text: str, instruction: str) -> str:
    text = pair_text or ""
    if not instruction:
        return text
    return f"Instruct: {instruction.strip()}\nQuery:{text}"


def load_queries(path: Path, n: int, seed: int) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            pair_id = row.get("pair_id") or ""
            pair_text = row.get("pair_text") or ""
            if pair_id and pair_text.strip():
                rows.append({"pair_id": pair_id, "pair_text": pair_text})
    if n <= 0 or n >= len(rows):
        return rows
    rng = random.Random(seed)
    return rng.sample(rows, n)


def mean_ms(block: Optional[dict], key: str = "mean_ms") -> Optional[float]:
    if not block:
        return None
    v = block.get(key)
    return float(v) if v is not None else None


def round1(x: Optional[float]) -> Optional[float]:
    if x is None:
        return None
    return round(float(x), 1)


def add_total(row: Dict[str, Any]) -> Dict[str, Any]:
    parts = [
        row.get("candidate_construction_ms"),
        row.get("retrieval_ms"),
        row.get("evidence_aggregation_ms"),
        row.get("reranking_ms"),
    ]
    total = 0.0
    for p in parts:
        if p is not None:
            total += float(p)
    row["total_ms"] = round1(total)
    return row


def bm25_rows(summary: dict, rerank_ms: Dict[str, float]) -> List[Dict[str, Any]]:
    rel = summary.get("relation_retrieval") or summary.get("recall_relation") or {}
    ev = summary.get("evidence_retrieval") or summary.get("recall_evidence") or {}
    rows = [
        {
            "retrieval": "DER (BM25)",
            "reranker": "MECH-Ranker-8B",
            "candidate_construction_ms": None,
            "retrieval_ms": round1(mean_ms(ev.get("search_ms") or ev.get("latency_ms"))),
            "evidence_aggregation_ms": None,
            "reranking_ms": round1(rerank_ms["8B"]),
            "source": "bm25_summary+rerank_wall",
            "n_queries_stage1": (ev.get("latency_ms") or {}).get("n"),
            "n_queries_rerank": DEFAULT_RERANK_N,
        },
        {
            "retrieval": "RER (BM25)",
            "reranker": "MECH-Ranker-8B",
            "candidate_construction_ms": None,
            "retrieval_ms": round1(mean_ms(rel.get("search_ms"))),
            "evidence_aggregation_ms": round1(mean_ms(rel.get("fill_ms"))),
            "reranking_ms": round1(rerank_ms["8B"]),
            "source": "bm25_summary+rerank_wall",
            "n_queries_stage1": (rel.get("search_ms") or {}).get("n"),
            "n_queries_rerank": DEFAULT_RERANK_N,
        },
    ]
    return [add_total(r) for r in rows]


def _load_relation_meta_jsonl(path: Path) -> List[Dict[str, Any]]:
    meta: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                meta.append(json.loads(line))
    return meta


def build_relation_index(
    pair_data_dir: Path,
    relations_jsonl: Path,
    cache_dir: Path,
) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """Load step1 relation embeddings + evidence_json for fill; cache FAISS on disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "relation_faiss_FlatIP_Qwen3-Embedding-8B.index"
    meta_path = cache_dir / "relation_meta_for_fill.jsonl"

    if index_path.is_file() and meta_path.is_file():
        index = faiss.read_index(str(index_path))
        meta = _load_relation_meta_jsonl(meta_path)
        if index.ntotal == len(meta):
            print(f"reuse FAISS {index_path} ntotal={index.ntotal}", flush=True)
            return index, meta
        print("cached relation index/meta mismatch; rebuilding", flush=True)

    pair_ids: List[str] = []
    emb_chunks: List[np.ndarray] = []
    for journal_dir in sorted(p for p in pair_data_dir.iterdir() if p.is_dir()):
        emb_path = journal_dir / "embeddings_Qwen3-Embedding-8B.npy"
        meta_src = journal_dir / "pair_dataset.jsonl"
        if not emb_path.is_file() or not meta_src.is_file():
            continue
        embs = np.load(emb_path).astype(np.float32)
        ids_here: List[str] = []
        with meta_src.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ids_here.append(json.loads(line)["pair_id"])
        if len(ids_here) != embs.shape[0]:
            raise RuntimeError(
                f"{journal_dir.name}: meta={len(ids_here)} emb={embs.shape[0]}"
            )
        pair_ids.extend(ids_here)
        emb_chunks.append(np.ascontiguousarray(embs))
        print(f"  loaded {journal_dir.name}: {len(ids_here)}", flush=True)

    embeddings = np.vstack(emb_chunks)
    print(f"relation embeddings {embeddings.shape}", flush=True)

    print(f"loading evidence_json map from {relations_jsonl}", flush=True)
    evidence_by_id: Dict[str, Dict[str, Any]] = {}
    with relations_jsonl.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            pid = row.get("pair_id") or ""
            if not pid:
                continue
            evidence_by_id[pid] = {
                "pair_id": pid,
                "doi": row.get("doi") or "",
                "journal": row.get("journal") or "",
                "source_path": row.get("source_path") or "",
                "link": row.get("link") or "",
                "aspect_idx": int(row.get("aspect_idx") or 0),
                "evidence_json": row.get("evidence_json") or "[]",
                "score": 0.0,
            }
    print(f"  evidence map size={len(evidence_by_id)}", flush=True)

    meta: List[Dict[str, Any]] = []
    missing = 0
    for pid in pair_ids:
        hit = evidence_by_id.get(pid)
        if hit is None:
            missing += 1
            meta.append(
                {
                    "pair_id": pid,
                    "doi": "",
                    "journal": "",
                    "source_path": "",
                    "link": "",
                    "aspect_idx": 0,
                    "evidence_json": "[]",
                    "score": 0.0,
                }
            )
        else:
            meta.append(dict(hit))
    print(f"  meta aligned={len(meta)} missing_evidence_json={missing}", flush=True)

    print("building relation FAISS IndexFlatIP ...", flush=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(index_path))
    with meta_path.open("w", encoding="utf-8") as f:
        for row in meta:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {index_path} and {meta_path}", flush=True)
    return index, meta


def faiss_flat_xb(index: faiss.Index) -> np.ndarray:
    """Export IndexFlat vectors as (ntotal, d) float32."""
    xb = np.empty((index.ntotal, index.d), dtype=np.float32)
    index.reconstruct_n(0, index.ntotal, xb)
    return np.ascontiguousarray(xb)

class FaissSearcher:
    def __init__(self, index: faiss.Index, name: str = "faiss"):
        self.index = index
        self.name = name

    def search(self, vec: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray, float]:
        q = np.ascontiguousarray(vec.reshape(1, -1), dtype=np.float32)
        t0 = time.perf_counter()
        scores, inds = self.index.search(q, top_k)
        ms = (time.perf_counter() - t0) * 1000.0
        return scores[0], inds[0], ms


class TorchFlatIPSearcher:
    """Exact FlatIP via torch matmul+topk. Works on H100 where faiss-gpu lacks sm_90.

    Single GPU, or sharded across ``devices`` for corpora that do not fit on one card
    (DER evidence ~65GB → use 2×80GB).
    """

    def __init__(
        self,
        xb: np.ndarray,
        device: str = "cuda:0",
        devices: Optional[Sequence[str]] = None,
    ):
        import torch

        self.torch = torch
        if not torch.cuda.is_available():
            raise SystemExit("torch CUDA unavailable; cannot use --search-backend torch")

        if devices is None:
            devices = [device]
        self.devices = [torch.device(d) for d in devices]
        n = int(xb.shape[0])
        if n == 0:
            raise SystemExit("empty corpus for TorchFlatIPSearcher")

        t0 = time.perf_counter()
        self.shards: List[Any] = []
        self.offsets: List[int] = []
        # Stream mmap/array in shard-sized host chunks to avoid a full 65GB RAM copy.
        for i, dev in enumerate(self.devices):
            start = (n * i) // len(self.devices)
            end = (n * (i + 1)) // len(self.devices)
            host = np.ascontiguousarray(xb[start:end], dtype=np.float32)
            tensor = torch.from_numpy(host).to(dev, non_blocking=False)
            del host
            torch.cuda.synchronize(dev)
            self.shards.append(tensor)
            self.offsets.append(start)
            print(
                f"  torch shard[{i}] {dev}: rows={end - start} "
                f"vram~{tensor.numel() * 4 / 1e9:.1f}GB offset={start}",
                flush=True,
            )
            # warmup
            q0 = tensor[:1]
            _ = torch.topk(torch.matmul(q0, tensor.T), k=min(5, tensor.shape[0]))
            torch.cuda.synchronize(dev)

        self.name = "torch_flatip[" + ",".join(str(d) for d in self.devices) + "]"
        print(
            f"  {self.name} ready n={n} load={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    def search(self, vec: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray, float]:
        torch = self.torch
        q_np = np.ascontiguousarray(vec.reshape(1, -1), dtype=np.float32)
        for dev in self.devices:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        all_vals = []
        all_inds = []
        for shard, offset, dev in zip(self.shards, self.offsets, self.devices):
            q = torch.from_numpy(q_np).to(dev, non_blocking=True)
            scores = torch.matmul(q, shard.T)
            k = min(top_k, shard.shape[0])
            vals, inds = torch.topk(scores, k=k, dim=1)
            all_vals.append(vals[0])
            all_inds.append(inds[0] + offset)
        # Merge shard top-k on first device
        merge_dev = self.devices[0]
        vals_cat = torch.cat([v.to(merge_dev) for v in all_vals], dim=0)
        inds_cat = torch.cat([i.to(merge_dev) for i in all_inds], dim=0)
        k = min(top_k, vals_cat.numel())
        vals, sel = torch.topk(vals_cat, k=k)
        inds = inds_cat[sel]
        for dev in self.devices:
            torch.cuda.synchronize(dev)
        ms = (time.perf_counter() - t0) * 1000.0
        return vals.detach().cpu().numpy(), inds.detach().cpu().numpy(), ms


def maybe_to_gpu(
    index: faiss.Index,
    use_gpu: bool,
    gpu_id: int = 0,
    shard_all_gpus: bool = False,
) -> faiss.Index:
    """Move a CPU FlatIP index to GPU. No-op when use_gpu is False.

    NOTE: pip faiss-gpu-cu12 wheels are often built for sm_80 only. On H100 (sm_90)
    this raises CUDA error 209 (no kernel image). Prefer --search-backend torch there.
    """
    if not use_gpu:
        return index
    n_gpus = faiss.get_num_gpus()
    if n_gpus <= 0:
        raise SystemExit("FAISS reports 0 GPUs; refuse --faiss-gpu on this node")
    t0 = time.perf_counter()
    try:
        if shard_all_gpus and n_gpus > 1:
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True
            gpu_index = faiss.index_cpu_to_all_gpus(index, co=co)
            print(
                f"  FAISS -> all {n_gpus} GPUs (shard) in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            return gpu_index
        if gpu_id < 0 or gpu_id >= n_gpus:
            raise SystemExit(f"--gpu-id {gpu_id} out of range (n_gpus={n_gpus})")
        res = faiss.StandardGpuResources()
        gpu_index = faiss.index_cpu_to_gpu(res, gpu_id, index)
        print(
            f"  FAISS -> GPU {gpu_id}/{n_gpus} in {time.perf_counter() - t0:.1f}s "
            f"(ntotal={index.ntotal})",
            flush=True,
        )
        return gpu_index
    except Exception as e:
        raise SystemExit(
            f"FAISS GPU failed ({e}). On H100 use: --search-backend torch "
            f"(current faiss-gpu wheel lacks sm_90 kernels)."
        ) from e


def parse_gpu_ids(gpu_ids: Optional[str], gpu_id: int) -> List[int]:
    if gpu_ids and str(gpu_ids).strip():
        ids = [int(x) for x in str(gpu_ids).split(",") if str(x).strip() != ""]
        if not ids:
            raise SystemExit("--gpu-ids is empty")
        return ids
    return [int(gpu_id)]


def build_searcher(
    index: Optional[faiss.Index],
    backend: str,
    gpu_id: int = 0,
    gpu_ids: Optional[Sequence[int]] = None,
    shard_all_gpus: bool = False,
    xb: Optional[np.ndarray] = None,
):
    backend = (backend or "faiss_cpu").lower()
    if backend == "faiss_cpu":
        if index is None:
            raise SystemExit("faiss_cpu requires a FAISS index")
        return FaissSearcher(index, name="faiss_cpu")
    if backend == "faiss_gpu":
        if index is None:
            raise SystemExit("faiss_gpu requires a FAISS index")
        return FaissSearcher(
            maybe_to_gpu(index, True, gpu_id=gpu_id, shard_all_gpus=shard_all_gpus),
            name="faiss_gpu",
        )
    if backend == "torch":
        if xb is None:
            if index is None:
                raise SystemExit("torch backend needs xb or faiss index")
            print("exporting FAISS FlatIP vectors for torch ...", flush=True)
            t0 = time.perf_counter()
            xb = faiss_flat_xb(index)
            print(f"  exported {xb.shape} in {time.perf_counter() - t0:.1f}s", flush=True)
        ids = list(gpu_ids) if gpu_ids is not None else [gpu_id]
        devices = [f"cuda:{i}" for i in ids]
        return TorchFlatIPSearcher(xb, device=devices[0], devices=devices)
    raise SystemExit(f"unknown --search-backend {backend}")


def load_evidence_index(evidence_dir: Path) -> faiss.Index:
    index_path = evidence_dir / "evidence_faiss_FlatIP_Qwen3-Embedding-8B.index"
    if not index_path.is_file():
        raise SystemExit(f"missing evidence FAISS: {index_path}")
    print(f"loading evidence FAISS {index_path} ...", flush=True)
    t0 = time.perf_counter()
    index = faiss.read_index(str(index_path))
    print(
        f"  loaded ntotal={index.ntotal} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return index


def load_evidence_xb_mmap(evidence_dir: Path) -> np.ndarray:
    """Memory-map the evidence embedding matrix (~65GB on disk, no full RAM copy)."""
    npy = evidence_dir / "evidence_embeddings_Qwen3-Embedding-8B.npy"
    if not npy.is_file():
        raise SystemExit(f"missing evidence embeddings: {npy}")
    print(f"mmap evidence embeddings {npy} ...", flush=True)
    xb = np.load(npy, mmap_mode="r")
    print(f"  shape={xb.shape} dtype={xb.dtype}", flush=True)
    return xb


def encode_one(client: EmbeddingClient, text: str) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    vec = client.encode(text)
    ms = (time.perf_counter() - t0) * 1000.0
    return np.ascontiguousarray(vec.astype(np.float32)), ms


def measure_qwen_der(
    queries: Sequence[Dict[str, str]],
    client: EmbeddingClient,
    searcher,
    top_k: int,
    instruction: str,
) -> Dict[str, Any]:
    encode_ms: List[float] = []
    search_ms: List[float] = []
    per_query: List[Dict[str, Any]] = []
    for i, q in enumerate(queries, 1):
        text = format_query(q["pair_text"], instruction)
        vec, e_ms = encode_one(client, text)
        _, _, s_ms = searcher.search(vec, top_k)
        encode_ms.append(e_ms)
        search_ms.append(s_ms)
        per_query.append(
            {
                "pair_id": q["pair_id"],
                "candidate_construction_ms": e_ms,
                "retrieval_ms": s_ms,
                "evidence_aggregation_ms": None,
            }
        )
        if i % 10 == 0 or i == len(queries):
            print(
                f"  [DER-Qwen/{searcher.name}] {i}/{len(queries)} "
                f"encode_mean={sum(encode_ms)/len(encode_ms):.1f} "
                f"search_mean={sum(search_ms)/len(search_ms):.1f}",
                flush=True,
            )
    return {
        "n_queries": len(queries),
        "search_backend": searcher.name,
        "candidate_construction_ms": latency_summary(encode_ms, warmup=5),
        "retrieval_ms": latency_summary(search_ms, warmup=5),
        "evidence_aggregation_ms": None,
        "per_query": per_query,
    }


def measure_qwen_rer(
    queries: Sequence[Dict[str, str]],
    client: EmbeddingClient,
    searcher,
    meta: Sequence[Dict[str, Any]],
    relation_pool: int,
    top_k: int,
) -> Dict[str, Any]:
    encode_ms: List[float] = []
    search_ms: List[float] = []
    fill_ms: List[float] = []
    per_query: List[Dict[str, Any]] = []
    cache: Dict[str, Any] = {}
    for i, q in enumerate(queries, 1):
        vec, e_ms = encode_one(client, q["pair_text"])
        scores, inds, s_ms = searcher.search(vec, relation_pool)
        hits = []
        for score, idx in zip(scores.tolist(), inds.tolist()):
            if int(idx) < 0:
                continue
            row = dict(meta[int(idx)])
            row["score"] = float(score)
            hits.append(row)
        t0 = time.perf_counter()
        _evs, _nrel = fill_relation_evidences(hits, top_k, cache)
        f_ms = (time.perf_counter() - t0) * 1000.0
        encode_ms.append(e_ms)
        search_ms.append(s_ms)
        fill_ms.append(f_ms)
        per_query.append(
            {
                "pair_id": q["pair_id"],
                "candidate_construction_ms": e_ms,
                "retrieval_ms": s_ms,
                "evidence_aggregation_ms": f_ms,
            }
        )
        if i % 10 == 0 or i == len(queries):
            print(
                f"  [RER-Qwen/{searcher.name}] {i}/{len(queries)} "
                f"encode_mean={sum(encode_ms)/len(encode_ms):.1f} "
                f"search_mean={sum(search_ms)/len(search_ms):.1f} "
                f"fill_mean={sum(fill_ms)/len(fill_ms):.1f}",
                flush=True,
            )
    return {
        "n_queries": len(queries),
        "search_backend": searcher.name,
        "candidate_construction_ms": latency_summary(encode_ms, warmup=5),
        "retrieval_ms": latency_summary(search_ms, warmup=5),
        "evidence_aggregation_ms": latency_summary(fill_ms, warmup=5),
        "per_query": per_query,
    }


def pick_report_ms(block: Optional[dict]) -> Optional[float]:
    if not block:
        return None
    # Prefer post-warmup mean when available (matches BM25 summary practice).
    if block.get("mean_ms_after_warmup") is not None:
        return round1(block["mean_ms_after_warmup"])
    return round1(block.get("mean_ms"))


def qwen_table_rows(
    der: Dict[str, Any],
    rer: Dict[str, Any],
    rerank_ms: Dict[str, float],
) -> List[Dict[str, Any]]:
    der_cand = pick_report_ms(der["candidate_construction_ms"])
    der_ret = pick_report_ms(der["retrieval_ms"])
    rer_cand = pick_report_ms(rer["candidate_construction_ms"])
    rer_ret = pick_report_ms(rer["retrieval_ms"])
    rer_agg = pick_report_ms(rer["evidence_aggregation_ms"])

    rows = [
        {
            "retrieval": "DER (Qwen3-Embedding-8B)",
            "reranker": "MECH-Ranker-8B",
            "candidate_construction_ms": der_cand,
            "retrieval_ms": der_ret,
            "evidence_aggregation_ms": None,
            "reranking_ms": round1(rerank_ms["8B"]),
            "source": "measured_qwen+rerank_wall",
            "n_queries_stage1": der["n_queries"],
            "n_queries_rerank": DEFAULT_RERANK_N,
        },
        {
            "retrieval": "RER (Qwen3-Embedding-8B)",
            "reranker": "MECH-Ranker-8B",
            "candidate_construction_ms": rer_cand,
            "retrieval_ms": rer_ret,
            "evidence_aggregation_ms": rer_agg,
            "reranking_ms": round1(rerank_ms["8B"]),
            "source": "measured_qwen+rerank_wall",
            "n_queries_stage1": rer["n_queries"],
            "n_queries_rerank": DEFAULT_RERANK_N,
        },
        {
            "retrieval": "RER (Qwen3-Embedding-8B)",
            "reranker": "MECH-Ranker-4B",
            "candidate_construction_ms": rer_cand,
            "retrieval_ms": rer_ret,
            "evidence_aggregation_ms": rer_agg,
            "reranking_ms": round1(rerank_ms["4B"]),
            "source": "measured_qwen+rerank_wall",
            "n_queries_stage1": rer["n_queries"],
            "n_queries_rerank": DEFAULT_RERANK_N,
        },
        {
            "retrieval": "RER (Qwen3-Embedding-8B)",
            "reranker": "MECH-Ranker-0.6B",
            "candidate_construction_ms": rer_cand,
            "retrieval_ms": rer_ret,
            "evidence_aggregation_ms": rer_agg,
            "reranking_ms": round1(rerank_ms["0.6B"]),
            "source": "measured_qwen+rerank_wall",
            "n_queries_stage1": rer["n_queries"],
            "n_queries_rerank": DEFAULT_RERANK_N,
        },
    ]
    return [add_total(r) for r in rows]


def fmt_cell(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.1f}"


def write_outputs(out_dir: Path, payload: dict, table_rows: List[Dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latency_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cols = [
        "retrieval",
        "reranker",
        "candidate_construction_ms",
        "retrieval_ms",
        "evidence_aggregation_ms",
        "reranking_ms",
        "total_ms",
    ]
    with (out_dir / "latency_table.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for row in table_rows:
            cells = []
            for c in cols:
                v = row.get(c)
                if v is None:
                    cells.append("")
                else:
                    cells.append(str(v))
            f.write(",".join(cells) + "\n")

    lines = [
        "# End-to-end latency (ms/q), candidate pool = 200",
        "",
        "| Retrieval | Reranker | Cand. construct | Retrieval | Evidence agg. | Reranking | Total |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in table_rows:
        lines.append(
            "| {retrieval} | {reranker} | {c} | {r} | {a} | {rr} | {t} |".format(
                retrieval=row["retrieval"],
                reranker=row["reranker"],
                c=fmt_cell(row.get("candidate_construction_ms")),
                r=fmt_cell(row.get("retrieval_ms")),
                a=fmt_cell(row.get("evidence_aggregation_ms")),
                rr=fmt_cell(row.get("reranking_ms")),
                t=fmt_cell(row.get("total_ms")),
            )
        )
    lines.append("")
    lines.append(
        "BM25 from `step8_bm25_retrieval/summary.json` (mean ms/q). "
        "Qwen stage-1 timed on a query subset. "
        "Rerank = wall_sec / 2000 × 1000. Evidence aggregation is RER-only."
    )
    (out_dir / "latency_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    p.add_argument("--n-queries", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top-k", type=int, default=200)
    p.add_argument("--relation-pool", type=int, default=200)
    p.add_argument("--bm25-summary", type=Path, default=DEFAULT_BM25_SUMMARY)
    p.add_argument("--pair-data-dir", type=Path, default=DEFAULT_PAIR_DATA)
    p.add_argument("--relations-jsonl", type=Path, default=DEFAULT_RELATIONS_JSONL)
    p.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--skip-qwen", action="store_true", help="Only emit BM25 + rerank rows")
    p.add_argument("--skip-der", action="store_true", help="Skip DER Qwen (large FAISS load)")
    p.add_argument("--skip-rer", action="store_true", help="Skip RER Qwen")
    p.add_argument(
        "--search-backend",
        choices=("faiss_cpu", "faiss_gpu", "torch"),
        default="faiss_cpu",
        help=(
            "Exact FlatIP backend. On H100 use 'torch' "
            "(pip faiss-gpu-cu12 often lacks sm_90 → CUDA error 209)."
        ),
    )
    p.add_argument(
        "--faiss-gpu",
        action="store_true",
        help="Deprecated alias for --search-backend faiss_gpu.",
    )
    p.add_argument("--gpu-id", type=int, default=0, help="Single CUDA device id (default)")
    p.add_argument(
        "--gpu-ids",
        default="",
        help="Comma-separated CUDA ids for torch sharding, e.g. 0,1 (DER ~65GB needs ≥2×80GB).",
    )
    p.add_argument(
        "--faiss-shard-all-gpus",
        action="store_true",
        help="Shard FAISS FlatIP across all visible GPUs (faiss_gpu only; not for H100).",
    )
    p.add_argument("--api-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--model", default=None)
    p.add_argument(
        "--rerank-06b-sec",
        type=float,
        default=DEFAULT_RERANK_WALL_SEC["0.6B"],
        help="Mech-Ranker-0.6B wall seconds on --rerank-n queries",
    )
    p.add_argument("--rerank-4b-sec", type=float, default=DEFAULT_RERANK_WALL_SEC["4B"])
    p.add_argument("--rerank-8b-sec", type=float, default=DEFAULT_RERANK_WALL_SEC["8B"])
    p.add_argument("--rerank-n", type=int, default=DEFAULT_RERANK_N)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    global DEFAULT_RERANK_N
    DEFAULT_RERANK_N = args.rerank_n

    rerank_ms = {
        "0.6B": args.rerank_06b_sec / args.rerank_n * 1000.0,
        "4B": args.rerank_4b_sec / args.rerank_n * 1000.0,
        "8B": args.rerank_8b_sec / args.rerank_n * 1000.0,
    }
    print(
        "rerank ms/q: "
        + ", ".join(f"{k}={v:.1f}" for k, v in rerank_ms.items()),
        flush=True,
    )

    backend = args.search_backend
    if args.faiss_gpu and backend == "faiss_cpu":
        backend = "faiss_gpu"
        print("note: --faiss-gpu mapped to --search-backend faiss_gpu", flush=True)

    bm25_summary = json.loads(args.bm25_summary.read_text(encoding="utf-8"))
    table_rows = bm25_rows(bm25_summary, rerank_ms)

    payload: Dict[str, Any] = {
        "n_queries_requested": args.n_queries,
        "seed": args.seed,
        "top_k": args.top_k,
        "relation_pool": args.relation_pool,
        "search_backend": backend,
        "rerank_wall_sec": {
            "0.6B": args.rerank_06b_sec,
            "4B": args.rerank_4b_sec,
            "8B": args.rerank_8b_sec,
            "n": args.rerank_n,
        },
        "rerank_ms_per_query": {k: round1(v) for k, v in rerank_ms.items()},
        "bm25": {
            "summary": str(args.bm25_summary),
            "rows": [r for r in table_rows if "BM25" in r["retrieval"]],
        },
        "gpu_id": args.gpu_id,
        "gpu_ids": args.gpu_ids,
        "faiss_shard_all_gpus": bool(args.faiss_shard_all_gpus),
        "note": (
            "candidate_construction = query embedding encode (Embedding API); "
            "evidence_aggregation only for RER; "
            "search backend: faiss_cpu | faiss_gpu | torch (H100→torch; DER use --gpu-ids)."
        ),
    }
    gpu_ids = parse_gpu_ids(args.gpu_ids, args.gpu_id)
    print(f"search backend={backend} gpu_ids={gpu_ids}", flush=True)

    der_stats = None
    rer_stats = None
    if not args.skip_qwen:
        queries = load_queries(args.queries, args.n_queries, args.seed)
        print(f"sampled queries={len(queries)} seed={args.seed}", flush=True)
        client = EmbeddingClient(
            api_url=args.api_url, api_key=args.api_key, model=args.model
        )
        print(f"embedding api={client.api_url} model={client.model}", flush=True)
        # warmup encode
        _ = client.encode("warmup")

        if not args.skip_rer:
            print(f"=== RER (Qwen3-Embedding-8B) backend={backend} ===", flush=True)
            rel_index, rel_meta = build_relation_index(
                args.pair_data_dir,
                args.relations_jsonl,
                args.out_dir / "cache",
            )
            rel_searcher = build_searcher(
                rel_index,
                backend,
                gpu_id=gpu_ids[0],
                gpu_ids=gpu_ids[:1] if backend == "torch" else gpu_ids,
                shard_all_gpus=args.faiss_shard_all_gpus,
            )
            rer_stats = measure_qwen_rer(
                queries,
                client,
                rel_searcher,
                rel_meta,
                args.relation_pool,
                args.top_k,
            )
            payload["qwen_rer"] = {
                k: v for k, v in rer_stats.items() if k != "per_query"
            }
            (args.out_dir / "qwen_rer_per_query.jsonl").parent.mkdir(
                parents=True, exist_ok=True
            )
            with (args.out_dir / "qwen_rer_per_query.jsonl").open(
                "w", encoding="utf-8"
            ) as f:
                for row in rer_stats["per_query"]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            # free relation corpus before loading the large evidence index
            del rel_searcher
            del rel_index

        if not args.skip_der:
            print(f"=== DER (Qwen3-Embedding-8B) backend={backend} ===", flush=True)
            if backend == "torch":
                if len(gpu_ids) < 2:
                    print(
                        "warn: evidence FlatIP ~65GB; recommend --gpu-ids 0,1 on 2×80GB.",
                        flush=True,
                    )
                # mmap npy → shard to GPUs (avoid loading the 65GB FAISS into RAM)
                ev_xb = load_evidence_xb_mmap(args.evidence_dir)
                ev_searcher = build_searcher(
                    None,
                    backend,
                    gpu_id=gpu_ids[0],
                    gpu_ids=gpu_ids,
                    xb=ev_xb,
                )
            else:
                ev_index = load_evidence_index(args.evidence_dir)
                ev_searcher = build_searcher(
                    ev_index,
                    backend,
                    gpu_id=gpu_ids[0],
                    gpu_ids=gpu_ids,
                    shard_all_gpus=args.faiss_shard_all_gpus,
                )
            der_stats = measure_qwen_der(
                queries, client, ev_searcher, args.top_k, INSTRUCTION
            )
            payload["qwen_der"] = {
                k: v for k, v in der_stats.items() if k != "per_query"
            }
            with (args.out_dir / "qwen_der_per_query.jsonl").open(
                "w", encoding="utf-8"
            ) as f:
                for row in der_stats["per_query"]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if der_stats is not None and rer_stats is not None:
            table_rows.extend(qwen_table_rows(der_stats, rer_stats, rerank_ms))
        elif rer_stats is not None:
            # partial: only RER qwen rows
            rer_cand = pick_report_ms(rer_stats["candidate_construction_ms"])
            rer_ret = pick_report_ms(rer_stats["retrieval_ms"])
            rer_agg = pick_report_ms(rer_stats["evidence_aggregation_ms"])
            for size in ("8B", "4B", "0.6B"):
                table_rows.append(
                    add_total(
                        {
                            "retrieval": "RER (Qwen3-Embedding-8B)",
                            "reranker": f"MECH-Ranker-{size}",
                            "candidate_construction_ms": rer_cand,
                            "retrieval_ms": rer_ret,
                            "evidence_aggregation_ms": rer_agg,
                            "reranking_ms": round1(rerank_ms[size]),
                            "source": "measured_qwen+rerank_wall",
                            "n_queries_stage1": rer_stats["n_queries"],
                            "n_queries_rerank": args.rerank_n,
                        }
                    )
                )
        elif der_stats is not None:
            table_rows.append(
                add_total(
                    {
                        "retrieval": "DER (Qwen3-Embedding-8B)",
                        "reranker": "MECH-Ranker-8B",
                        "candidate_construction_ms": pick_report_ms(
                            der_stats["candidate_construction_ms"]
                        ),
                        "retrieval_ms": pick_report_ms(der_stats["retrieval_ms"]),
                        "evidence_aggregation_ms": None,
                        "reranking_ms": round1(rerank_ms["8B"]),
                        "source": "measured_qwen+rerank_wall",
                        "n_queries_stage1": der_stats["n_queries"],
                        "n_queries_rerank": args.rerank_n,
                    }
                )
            )

    payload["table"] = table_rows
    write_outputs(args.out_dir, payload, table_rows)


if __name__ == "__main__":
    main()
