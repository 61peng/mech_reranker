#!/usr/bin/env python3
"""Direct evidence-retrieval candidates for the 2000 test queries.

``--emit-candidates`` writes ``test_direct.jsonl`` beside ``test_indirect.jsonl``.
Each query keeps the same top-200 evidences as
``step8_retrieval_baseline/final/test_top200.jsonl`` (expanded from
``retrieval.jsonl``). ``label`` is true only for an original positive:
the evidence pair id equals the query pair id. Relabeled positives are
not marked true.

The rest of this script is the retrieval run that produced ``retrieval.jsonl``.
Gold for that run is every label=True evidence inside the first
``--positive-depth`` candidates (default 220) of test_top300.jsonl.

Each gold item is aligned to the offline Qwen3-Embedding-8B corpus by
(retrieved_pair_id, type, normalized statement). Statement falls back to
original_context. Items absent from the corpus are embedded with the corpus
document template and kept only in this run's output:

  primary   -> Material / Method / Evidence
  secondary -> Material / Evidence

By default, queries are the stored pair_text and carry no instruction.
``--use-instruction`` wraps each query with utils.build_prompt.INSTRUCTION
in the Qwen3-Embedding template ``Instruct: ...\\nQuery:...``. Documents,
including supplemental evidences, stay on the corpus template.
Similarity is inner product on L2-normalized vectors. The shared corpus
npy / FAISS files are not modified.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.paths import rebuilded_matmech_root, resolve_path, retrieval_path  # noqa: E402
from pipeline.retrieval.step_5_indirect_candidates import normalize_link  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MECH = Path("/public/home/lab2/project/mech_chain")
INSTRUCTION = _load_module(
    "evid_ident_build_prompt", _REPO / "utils" / "build_prompt.py"
).INSTRUCTION
sys.path.insert(0, str(_MECH / "data_prepare" / "00_source_data" / "3_evidence_embedding"))

from text_builder import build_evidence_text, clean_text, format_methods  # noqa: E402

EmbeddingClient = _load_module(
    "mech_embedding_client", _MECH / "utils" / "embedding_client.py"
).EmbeddingClient

lookup_material = None


def _material_helpers():
    """Load material lookup from the annotator script moved under outdated/."""
    module = _load_module(
        "evid_ident_fn_annotate_train",
        _REPO / "outdated" / "script" / "retrieval" / "step_6_llm_fn_annotate_train.py",
    )
    return module.load_material_map, module.lookup_material

DEFAULT_INPUT = retrieval_path(
    "step7_relabel_dataset", "revision", "test_top300.jsonl"
)
DEFAULT_OUTPUT = retrieval_path("step8_retrieval_baseline")
DEFAULT_EVIDENCE_DIR = (
    _MECH
    / "data_prepare"
    / "data"
    / "00_source_data"
    / "embedding"
    / "evidence_embedding"
)


def format_query(pair_text: str, instruction: str) -> str:
    """Qwen3-Embedding query template. Documents do not use this wrapper."""
    text = pair_text or ""
    if not instruction:
        return text
    return f"Instruct: {instruction.strip()}\nQuery:{text}"


def evidence_text(ev: Dict[str, Any]) -> str:
    text = ev.get("statement")
    if text is None or not str(text).strip():
        text = ev.get("original_context") or ""
    return clean_text(text)


def gold_key(pair_id: str, etype: str, text: str) -> Tuple[str, str, str]:
    return (pair_id, clean_text(etype).lower(), clean_text(text))


def load_queries(path: Path, positive_depth: int, limit: int) -> List[Dict[str, Any]]:
    queries: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            evs = row["evidences"][:positive_depth]
            gold = []
            for ev in evs:
                if not ev.get("label"):
                    continue
                text = evidence_text(ev)
                etype = clean_text(ev.get("type")).lower() or "unknown"
                gold.append(
                    {
                        "evidence_id": int(ev["evidence_id"]),
                        "type": etype,
                        "text": text,
                        "methods": ev.get("methods"),
                        "retrieved_pair_id": ev.get("retrieved_pair_id") or "",
                        "retrieved_doi": ev.get("retrieved_doi") or "",
                        "retrieved_link": ev.get("retrieved_link") or "",
                        "retrieved_aspect_idx": ev.get("retrieved_aspect_idx"),
                        "retrieved_source_path": ev.get("retrieved_source_path") or "",
                    }
                )
            queries.append(
                {
                    "pair_id": row["pair_id"],
                    "doi": row.get("doi"),
                    "journal": row.get("journal"),
                    "link": row.get("link"),
                    "aspect_idx": row.get("aspect_idx"),
                    "pair_text": row.get("pair_text") or "",
                    "gold": gold,
                }
            )
            if limit and len(queries) >= limit:
                break
    return queries


def match_corpus(
    evidence_dir: Path,
    queries: List[Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Fill gold items in place. Return doi->material and pair_id->method."""
    wanted: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    pair_ids = set()
    n_gold = 0
    n_empty = 0
    for q in queries:
        for g in q["gold"]:
            n_gold += 1
            g["origin"] = None
            g["vector_index"] = None
            g["corpus_evidence_id"] = None
            g["supplemental_id"] = None
            if not g["text"]:
                n_empty += 1
                g["origin"] = "empty"
                continue
            key = gold_key(g["retrieved_pair_id"], g["type"], g["text"])
            wanted.setdefault(key, []).append(g)
            if g["retrieved_pair_id"]:
                pair_ids.add(g["retrieved_pair_id"])

    print(
        f"gold={n_gold} unique_keys={len(wanted)} empty_text={n_empty} "
        f"pair_ids={len(pair_ids)}",
        flush=True,
    )
    meta_path = evidence_dir / "evidence_metadata.parquet"
    pf = pq.ParquetFile(meta_path)
    pair_values = pa.array(list(pair_ids))
    material_by_doi: Dict[str, str] = {}
    method_by_pair: Dict[str, str] = {}
    n_hit_rows = 0
    seen_keys = set()
    for batch in pf.iter_batches(
        batch_size=200_000,
        columns=[
            "vector_index",
            "evidence_id",
            "pair_id",
            "evidence_type",
            "statement",
            "material",
            "method",
            "doi",
        ],
    ):
        mask = pc.is_in(batch.column("pair_id"), value_set=pair_values)
        sub = batch.filter(mask)
        if sub.num_rows == 0:
            continue
        n_hit_rows += sub.num_rows
        for row in sub.to_pylist():
            doi = row.get("doi") or ""
            material = clean_text(row.get("material"))
            if doi and material and doi not in material_by_doi:
                material_by_doi[doi] = material
            pid = row.get("pair_id") or ""
            method = clean_text(row.get("method"))
            if pid and method and pid not in method_by_pair:
                method_by_pair[pid] = method
            key = gold_key(
                row.get("pair_id") or "",
                row.get("evidence_type") or "",
                row.get("statement") or "",
            )
            group = wanted.get(key)
            if not group or key in seen_keys:
                continue
            seen_keys.add(key)
            for g in group:
                g["origin"] = "corpus"
                g["vector_index"] = int(row["vector_index"])
                g["corpus_evidence_id"] = row.get("evidence_id") or ""
    n_corpus = sum(1 for q in queries for g in q["gold"] if g["origin"] == "corpus")
    n_missing = sum(1 for q in queries for g in q["gold"] if g["origin"] is None)
    print(
        f"metadata rows touched={n_hit_rows} in_corpus={n_corpus} "
        f"missing={n_missing} empty={n_empty}",
        flush=True,
    )
    return material_by_doi, method_by_pair


def supplemental_id(pair_id: str, etype: str, embed_text: str) -> str:
    digest = hashlib.sha1(embed_text.encode("utf-8")).hexdigest()[:12]
    return f"supp::{pair_id}::{etype}::{digest}"


_doc_cache: Dict[str, Any] = {}
_method_cache: Dict[Tuple[str, str, int], str] = {}


def relation_method(source_path: str, link: str, aspect_idx: Any) -> str:
    """Method string on the relation aspect, not on the evidence item."""
    try:
        idx = int(aspect_idx)
    except (TypeError, ValueError):
        idx = 0
    key = (source_path or "", link or "", idx)
    if key in _method_cache:
        return _method_cache[key]
    method = ""
    if source_path:
        resolved = str(resolve_path(source_path))
        doc = _doc_cache.get(resolved)
        if doc is None and resolved not in _doc_cache:
            path = Path(resolved)
            if path.is_file():
                with path.open(encoding="utf-8") as f:
                    doc = json.load(f)
            else:
                doc = None
            _doc_cache[resolved] = doc
        content = (doc or {}).get("content") if isinstance(doc, dict) else None
        block = None
        if isinstance(content, dict):
            block = content.get(link)
            if block is None:
                target = normalize_link(link) if link else ""
                for name, value in content.items():
                    if normalize_link(name) == target:
                        block = value
                        break
        if isinstance(block, dict):
            aspects = block.get("aspects") or []
            if 0 <= idx < len(aspects) and isinstance(aspects[idx], dict):
                aspect = aspects[idx].get("aspect") or aspects[idx]
                if isinstance(aspect, dict):
                    method = format_methods(aspect.get("methods") or aspect.get("method"))
    _method_cache[key] = method
    return method


def resolve_material(doi: str, mat_map: Dict[str, str], material_by_doi: Dict[str, str]) -> str:
    material = lookup_material(mat_map, doi)
    if material == "unknown":
        material = material_by_doi.get(doi, "")
    return clean_text(material)


def build_missing(
    queries: List[Dict[str, Any]],
    material_by_doi: Dict[str, str],
    method_by_pair: Dict[str, str],
    mat_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    """One record per distinct missing embed_text."""
    by_id: Dict[str, Dict[str, Any]] = {}
    for q in queries:
        for g in q["gold"]:
            if g["origin"] is not None:
                continue
            etype = g["type"]
            method = relation_method(
                g.get("retrieved_source_path") or "",
                g.get("retrieved_link") or "",
                g.get("retrieved_aspect_idx"),
            )
            if not method:
                method = method_by_pair.get(g["retrieved_pair_id"], "")
            if not method:
                method = format_methods(g.get("methods"))
            material = resolve_material(g["retrieved_doi"], mat_map, material_by_doi)
            text = build_evidence_text(
                evidence_type=etype,
                material=material,
                statement=g["text"],
                method=method,
            )
            sid = supplemental_id(g["retrieved_pair_id"], etype, text)
            g["origin"] = "supplemental"
            g["supplemental_id"] = sid
            if sid not in by_id:
                by_id[sid] = {
                    "supplemental_id": sid,
                    "retrieved_pair_id": g["retrieved_pair_id"],
                    "retrieved_doi": g["retrieved_doi"],
                    "type": etype,
                    "material": material,
                    "method": method,
                    "statement": g["text"],
                    "embed_text": text,
                }
    records = list(by_id.values())
    n_no_material = sum(1 for r in records if not r["material"])
    n_no_method = sum(1 for r in records if r["type"] == "primary" and not r["method"])
    print(
        f"supplemental unique={len(records)} without_material={n_no_material} "
        f"primary_without_method={n_no_method}",
        flush=True,
    )
    return records


def embed_texts(
    client: EmbeddingClient,
    texts: Sequence[str],
    batch_size: int,
    retries: int,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 4096), dtype=np.float32)
    parts: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                parts.append(client.embed(batch))
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(min(30.0, 2.0 ** (attempt - 1)))
        if last_err is not None:
            raise RuntimeError(
                f"embedding failed at {start}/{len(texts)}: {last_err}"
            ) from last_err
        done = min(start + batch_size, len(texts))
        if done == len(texts) or done % (batch_size * 20) == 0:
            print(f"  embedded {done}/{len(texts)}", flush=True)
    return np.concatenate(parts, axis=0)


def load_or_embed(
    path: Path,
    ids: Sequence[str],
    texts: Sequence[str],
    client: EmbeddingClient,
    batch_size: int,
    retries: int,
    resume: bool,
) -> np.ndarray:
    id_path = path.with_suffix(".ids.json")
    if resume and path.is_file() and id_path.is_file():
        saved = json.loads(id_path.read_text(encoding="utf-8"))
        if saved == list(ids):
            arr = np.load(path)
            print(f"reuse {path} {arr.shape}", flush=True)
            return arr
    print(f"embed {len(texts)} -> {path.name}", flush=True)
    arr = embed_texts(client, texts, batch_size, retries)
    np.save(path, arr)
    id_path.write_text(json.dumps(list(ids), ensure_ascii=False), encoding="utf-8")
    return arr


def search_faiss(index_path: Path, queries: np.ndarray, top_k: int, batch: int):
    import faiss

    print(f"loading FAISS {index_path}", flush=True)
    index = faiss.read_index(str(index_path))
    nq = queries.shape[0]
    scores = np.empty((nq, top_k), dtype=np.float32)
    indices = np.empty((nq, top_k), dtype=np.int64)
    for start in range(0, nq, batch):
        end = min(start + batch, nq)
        s, i = index.search(np.ascontiguousarray(queries[start:end]), top_k)
        scores[start:end] = s
        indices[start:end] = i
        print(f"  searched {end}/{nq}", flush=True)
    return scores, indices


def merge_topk(
    faiss_scores: np.ndarray,
    faiss_index: np.ndarray,
    extra_scores: Optional[np.ndarray],
    top_k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    nq, kf = faiss_scores.shape
    out_s = np.empty((nq, top_k), dtype=np.float32)
    out_i = np.empty((nq, top_k), dtype=np.int64)
    for i in range(nq):
        scores = faiss_scores[i]
        inds = faiss_index[i]
        if extra_scores is not None and extra_scores.shape[1]:
            scores = np.concatenate([scores, extra_scores[i]])
            inds = np.concatenate(
                [inds, -(np.arange(extra_scores.shape[1], dtype=np.int64) + 1)]
            )
        if scores.shape[0] > top_k:
            sel = np.argpartition(scores, -top_k)[-top_k:]
            order = sel[np.argsort(-scores[sel])]
        else:
            order = np.argsort(-scores)
            order = order[:top_k]
        out_s[i] = scores[order]
        out_i[i] = inds[order]
    return out_s, out_i


def write_outputs(
    output_dir: Path,
    queries: List[Dict[str, Any]],
    supp_records: List[Dict[str, Any]],
    scores: np.ndarray,
    indices: np.ndarray,
    evidence_ids: Sequence[str],
    top_k: int,
    positive_depth: int,
    instruction: str,
) -> None:
    supp_pos = {rec["supplemental_id"]: i for i, rec in enumerate(supp_records)}
    out_path = output_dir / "retrieval.jsonl"
    micro_hit = 0
    micro_gold = 0
    macro_sum = 0.0
    macro_n = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for qi, q in enumerate(queries):
            retrieved = []
            rank_of_corpus: Dict[int, int] = {}
            rank_of_supp: Dict[str, int] = {}
            for rank, (score, ind) in enumerate(zip(scores[qi], indices[qi]), start=1):
                ind = int(ind)
                if ind >= 0:
                    eid = evidence_ids[ind] if ind < len(evidence_ids) else ""
                    retrieved.append(
                        {
                            "rank": rank,
                            "score": float(score),
                            "origin": "corpus",
                            "vector_index": ind,
                            "evidence_id": eid,
                        }
                    )
                    rank_of_corpus.setdefault(ind, rank)
                else:
                    spos = -ind - 1
                    sid = supp_records[spos]["supplemental_id"]
                    retrieved.append(
                        {
                            "rank": rank,
                            "score": float(score),
                            "origin": "supplemental",
                            "vector_index": None,
                            "evidence_id": sid,
                        }
                    )
                    rank_of_supp.setdefault(sid, rank)
            gold_out = []
            n_hit = 0
            for g in q["gold"]:
                if g["origin"] == "corpus" and g["vector_index"] is not None:
                    rank = rank_of_corpus.get(int(g["vector_index"]))
                elif g["origin"] == "supplemental":
                    rank = rank_of_supp.get(g["supplemental_id"])
                else:
                    rank = None
                hit = rank is not None
                n_hit += int(hit)
                gold_out.append(
                    {
                        "evidence_id": g["evidence_id"],
                        "type": g["type"],
                        "retrieved_pair_id": g["retrieved_pair_id"],
                        "origin": g["origin"],
                        "vector_index": g["vector_index"],
                        "corpus_evidence_id": g["corpus_evidence_id"],
                        "supplemental_id": g["supplemental_id"],
                        "rank": rank,
                        "hit_at_k": hit,
                    }
                )
            n_gold = len(q["gold"])
            micro_hit += n_hit
            micro_gold += n_gold
            if n_gold:
                macro_sum += n_hit / n_gold
                macro_n += 1
            fout.write(
                json.dumps(
                    {
                        "pair_id": q["pair_id"],
                        "doi": q["doi"],
                        "journal": q["journal"],
                        "link": q["link"],
                        "aspect_idx": q["aspect_idx"],
                        "pair_text": q["pair_text"],
                        "n_positive": n_gold,
                        "n_hit_at_k": n_hit,
                        "retrieved": retrieved,
                        "gold": gold_out,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    summary = {
        "positive_depth": positive_depth,
        "top_k": top_k,
        "n_queries": len(queries),
        "n_positive": micro_gold,
        "n_hit": micro_hit,
        "recall_micro": (micro_hit / micro_gold) if micro_gold else 0.0,
        "recall_macro": (macro_sum / macro_n) if macro_n else 0.0,
        "n_queries_with_positive": macro_n,
        "n_in_corpus": sum(
            1 for q in queries for g in q["gold"] if g["origin"] == "corpus"
        ),
        "n_supplemental_items": sum(
            1 for q in queries for g in q["gold"] if g["origin"] == "supplemental"
        ),
        "n_supplemental_vectors": len(supp_records),
        "n_empty": sum(1 for q in queries for g in q["gold"] if g["origin"] == "empty"),
        "query_text": "Instruct: {instruction}\\nQuery:{pair_text}" if instruction else "pair_text",
        "query_instruction": instruction or None,
        "document_template": {
            "primary": "Material / Method / Evidence",
            "secondary": "Material / Evidence",
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def original_positive(query_pair_id: str, retrieved_pair_id: str) -> bool:
    """True only when the evidence belongs to the query relation itself."""
    return bool(retrieved_pair_id) and retrieved_pair_id == query_pair_id


def emit_direct_candidates(expanded: Path, indirect: Path, out_path: Path) -> None:
    """Write step5-style candidates from the expanded direct-retrieval top-200.

    Evidence rows stay in retrieval order. Labels ignore later relabeling.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_q = 0
    n_ev = 0
    n_pos = 0
    with (
        indirect.open(encoding="utf-8") as fq,
        expanded.open(encoding="utf-8") as fe,
        out_path.open("w", encoding="utf-8") as fout,
    ):
        for line_q, line_e in zip(fq, fe):
            if not line_q.strip() and not line_e.strip():
                continue
            query = json.loads(line_q)
            expanded_row = json.loads(line_e)
            if query["pair_id"] != expanded_row["pair_id"]:
                raise SystemExit(
                    f"pair_id mismatch at query {n_q}: "
                    f"{query['pair_id']} vs {expanded_row['pair_id']}"
                )
            evidences = []
            for i, ev in enumerate(expanded_row.get("evidences") or []):
                item = dict(ev)
                item["evidence_id"] = i
                item["label"] = original_positive(
                    query["pair_id"], item.get("retrieved_pair_id") or ""
                )
                evidences.append(item)
                n_pos += int(item["label"])
            row = {
                "pair_id": query["pair_id"],
                "doi": query.get("doi"),
                "journal": query.get("journal"),
                "source_file": query.get("source_file"),
                "source_path": query.get("source_path"),
                "link": query.get("link"),
                "aspect_idx": query.get("aspect_idx"),
                "cause_aspect": query.get("cause_aspect") or expanded_row.get("cause_aspect"),
                "effect_aspect": query.get("effect_aspect") or expanded_row.get("effect_aspect"),
                "pair_text": query.get("pair_text") or expanded_row.get("pair_text"),
                "num_evidences": len(evidences),
                "evidences": evidences,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_q += 1
            n_ev += len(evidences)
            if n_q % 200 == 0:
                print(f"wrote {n_q} queries", flush=True)
        extra_q = sum(1 for line in fq if line.strip())
        extra_e = sum(1 for line in fe if line.strip())
    if extra_q or extra_e:
        raise SystemExit(
            f"query count mismatch: leftover indirect={extra_q} expanded={extra_e}"
        )
    print(
        f"queries={n_q} evidences={n_ev} original_positives={n_pos} -> {out_path}",
        flush=True,
    )


def load_evidence_ids(evidence_dir: Path, n_rows: int) -> List[str]:
    table = pq.read_table(
        evidence_dir / "evidence_id_mapping.parquet",
        columns=["vector_index", "evidence_id"],
    )
    ids = [""] * n_rows
    for vi, eid in zip(table.column("vector_index").to_pylist(), table.column("evidence_id").to_pylist()):
        if 0 <= int(vi) < n_rows:
            ids[int(vi)] = eid or ""
    return ids


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    p.add_argument("--positive-depth", type=int, default=220)
    p.add_argument("--top-k", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--search-batch-size", type=int, default=32)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--limit", type=int, default=0, help="Smoke-test query count. 0 means all.")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--use-instruction",
        action="store_true",
        help="Wrap pair_text with utils.build_prompt.INSTRUCTION on the query side only.",
    )
    p.add_argument(
        "--missing-dir",
        type=Path,
        default=None,
        help="Directory with an existing missing_embeddings.npy to reuse when ids match.",
    )
    p.add_argument("--api-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--model", default=None)
    p.add_argument(
        "--emit-candidates",
        action="store_true",
        help=(
            "Write test_direct.jsonl from the expanded top-200 file. "
            "Does not embed or search."
        ),
    )
    p.add_argument(
        "--expanded",
        type=Path,
        default=retrieval_path(
            "step8_retrieval_baseline", "final", "test_top200.jsonl"
        ),
        help="Expanded retrieval.jsonl with evidence text, same hit order.",
    )
    p.add_argument(
        "--indirect",
        type=Path,
        default=retrieval_path("step5_build_dataset", "test_indirect.jsonl"),
        help="Indirect candidates, used for query fields and pair_id alignment.",
    )
    p.add_argument(
        "--candidates-out",
        type=Path,
        default=retrieval_path("step5_build_dataset", "test_direct.jsonl"),
    )
    return p.parse_args()


def main() -> None:
    global lookup_material
    args = parse_args()
    if args.emit_candidates:
        emit_direct_candidates(args.expanded, args.indirect, args.candidates_out)
        return
    load_material_map, lookup_material = _material_helpers()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.evidence_dir / "evidence_faiss_FlatIP_Qwen3-Embedding-8B.index"
    if not index_path.is_file():
        raise SystemExit(f"FAISS index not found: {index_path}")

    queries = load_queries(args.input, args.positive_depth, args.limit)
    print(f"queries={len(queries)} positive_depth={args.positive_depth}", flush=True)
    print("loading material map", flush=True)
    mat_map = load_material_map(str(rebuilded_matmech_root()))
    print(f"material map={len(mat_map)}", flush=True)
    material_by_doi, method_by_pair = match_corpus(args.evidence_dir, queries)
    supp = build_missing(queries, material_by_doi, method_by_pair, mat_map)
    (args.output_dir / "missing_evidence.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in supp),
        encoding="utf-8",
    )

    client = EmbeddingClient(api_url=args.api_url, api_key=args.api_key, model=args.model)
    print(f"embedding api={client.api_url} model={client.model}", flush=True)
    instruction = INSTRUCTION if args.use_instruction else ""
    if instruction:
        print(f"query instruction: {instruction}", flush=True)
    missing_ids = [r["supplemental_id"] for r in supp]
    missing_path = args.output_dir / "missing_embeddings.npy"
    reuse_missing = None
    if args.missing_dir:
        reuse_missing = args.missing_dir / "missing_embeddings.npy"
    if (
        args.resume
        and reuse_missing is not None
        and reuse_missing.is_file()
        and reuse_missing.with_suffix(".ids.json").is_file()
    ):
        saved_ids = json.loads(reuse_missing.with_suffix(".ids.json").read_text(encoding="utf-8"))
        if saved_ids == missing_ids:
            extra = np.load(reuse_missing)
            print(f"reuse {reuse_missing} {extra.shape}", flush=True)
        else:
            print("missing ids differ from --missing-dir; re-embedding", flush=True)
            extra = load_or_embed(
                missing_path, missing_ids, [r["embed_text"] for r in supp],
                client, args.batch_size, args.retries, False,
            )
    else:
        extra = load_or_embed(
            missing_path, missing_ids, [r["embed_text"] for r in supp],
            client, args.batch_size, args.retries, args.resume,
        )
    query_ids = [q["pair_id"] for q in queries]
    if instruction:
        query_ids = [f"instruct::{q}" for q in query_ids]
    query_mat = load_or_embed(
        args.output_dir / "query_embeddings.npy",
        query_ids,
        [format_query(q["pair_text"], instruction) for q in queries],
        client,
        args.batch_size,
        args.retries,
        args.resume,
    )
    faiss_scores, faiss_index = search_faiss(
        index_path, query_mat, args.top_k, args.search_batch_size
    )
    extra_scores = None
    if extra.shape[0]:
        extra_scores = query_mat @ extra.T
    scores, indices = merge_topk(faiss_scores, faiss_index, extra_scores, args.top_k)
    n_rows = int(np.load(args.evidence_dir / "evidence_embeddings_Qwen3-Embedding-8B.npy", mmap_mode="r").shape[0])
    evidence_ids = load_evidence_ids(args.evidence_dir, n_rows)
    write_outputs(
        args.output_dir,
        queries,
        supp,
        scores,
        indices,
        evidence_ids,
        args.top_k,
        args.positive_depth,
        instruction,
    )
    print(f"wrote {args.output_dir / 'retrieval.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
