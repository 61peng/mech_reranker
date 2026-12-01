"""
FN annotation for revision test set.

Similarity (step5 test.jsonl):
  - If (pair_id, evidence_id) exists in revision all_tentative_neg_max_pos_sim.jsonl
    (built from CURRENT test.jsonl embeddings), use embedding cosine
  - Else: lexical sim like train (should be rare once revision emb is rebuilt)

Auto-support:
  - emb>=0.99 AND (same_doi OR same_material_system), or
    - same_doi + lexical exact/norm/difflib>=0.99 (train rules)

Direct retrieval (--from_retrieval, or a retrieval.jsonl with gold/retrieved):
  - gold items are reference positives and are not sent to the LLM
  - other retrieved items are candidates
  - evidence text comes from the corpus metadata statement, or from
    missing_evidence.jsonl for supplemental ids
  - no similarity and no auto-support
  - a stricter labeling constraint is appended to the guideline

LLM: single pool (no A/B/C strata), concurrent batches of --batch_size (default 30).
Includes verified_target_mechanism injection and updated guideline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
from tqdm import tqdm

# Allow `python pipeline/pipeline/retrieval/step_6_llm_fn_annotate_test.py` from repo root
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from pipeline.retrieval.step_6_llm_fn_annotate_train import (  # noqa: E402
    apply_auto_rules_lexical,
    build_user_prompt,
    call_llm_batch,
    extract_verified_target_mechanism,
    get_evidence_text,
    lexical_max_pos_match,
    list_missing_pair_files,
    load_guideline,
    load_jsonl,
    load_material_map,
    lookup_material,
    model_run_tag,
    parse_pair_text,
    pair_id_to_filename,
    print_query_label_breakdown,
    rebuild_aggregates_from_per_query,
    same_doi,
    truncate,
)


def normalize_ms(ms: str) -> str:
    return " ".join(str(ms).strip().lower().split())


def same_material_system(a: str, b: str) -> bool:
    if not a or not b or a == "unknown" or b == "unknown":
        return False
    return normalize_ms(a) == normalize_ms(b)

DEFAULT_TEST_PATH = "data/pipeline_output/retrieval/step5_build_dataset/revision/test.jsonl"
DEFAULT_GUIDELINE = "data/pipeline_output/retrieval/step6_false_negtive/annotation_guideline.md"
DEFAULT_OUT_DIR = "data/pipeline_output/retrieval/step6_false_negtive/test/revision"
DEFAULT_PAIR_DATA_ROOT = "data/pipeline_output/retrieval/step1_pair_data"
DEFAULT_MECHANISM_ROOT = "data/rebuilded_matmech"
DEFAULT_NEG_SIM_PATH = (
    "data/pipeline_output/retrieval/step6_false_negtive/test/revision/"
    "all_tentative_neg_max_pos_sim.jsonl"
)
DEFAULT_EVIDENCE_META = (
    "/public/home/lab2/project/mech_chain/data_prepare/data/"
    "00_source_data/embedding/evidence_embedding/evidence_metadata.parquet"
)

# Appended to the guideline only for direct-retrieval relabeling.
RETRIEVAL_STRICT_INSTRUCTION = """
## Additional constraint for direct-retrieval relabeling

Apply this constraint on top of the guideline above. It is stricter, and it overrides the earlier statement that a candidate need not use the same wording.

Reference positives are already accepted. Do not relabel them.

Label a candidate `supports` only when its evidence text is the same statement or original_context as a reference positive whose `source_pair_id` is exactly the target causal relation pair_id (`target_pair_id`).

Same wording means the evidence sentence itself matches. A paraphrase, a shared keyword, a similar measurement, the same material system, the same DOI, or a semantically related mechanism does not qualify. If no reference positive of the target pair_id has that same wording, label the candidate `not_supports`.

No similarity score is provided. Do not infer support from retrieval rank or from how close a passage seems to a positive.
""".strip()


def index_emb_sims(path: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Index embedding similarities by (pair_id, evidence_id)."""
    by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Index emb sim", unit="line"):
            if not line.strip():
                continue
            obj = json.loads(line)
            pid = obj.get("pair_id")
            eid = obj.get("evidence_id")
            if pid is None or eid is None:
                continue
            try:
                eid_int = int(eid)
            except Exception:
                continue
            by_key[(pid, eid_int)] = obj
    return by_key


def apply_auto_rules_emb(
    cand: Dict[str, Any],
    target_ms: str,
    target_doi: Optional[str],
) -> Optional[Dict[str, Any]]:
    if cand.get("sim_source") != "embedding":
        return None
    score = float(cand.get("max_pos_similarity") or 0.0)
    if score < 0.99:
        return None
    same_ms = same_material_system(
        cand.get("source_material_system", "unknown"), target_ms
    )
    same_paper = same_doi(cand.get("source_doi"), target_doi)
    if not (same_ms or same_paper):
        return None
    reasons = []
    if same_ms:
        reasons.append("same_material_system")
    if same_paper:
        reasons.append("same_doi")
    return {
        "final_label": "supports",
        "label_source": "auto_emb099_same_ms_or_doi",
        "llm_label": None,
        "llm_rationale": None,
        "auto_reason": f"embedding_max_pos_similarity>=0.99 and ({' | '.join(reasons)})",
    }


def labels_from_parsed(parsed: Any) -> List[Dict[str, Any]]:
    """Accept either {labels: [...]} or a bare list. A list used to crash .get."""
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    if isinstance(parsed, dict):
        labels = parsed.get("labels")
        if isinstance(labels, list):
            return [item for item in labels if isinstance(item, dict)]
        if isinstance(labels, dict):
            return [labels]
    return []


def is_retrieval_row(row: Dict[str, Any]) -> bool:
    return "retrieved" in row and "gold" in row and "evidences" not in row


def collect_retrieval_keys(
    rows: List[Dict[str, Any]],
) -> Tuple[set, set]:
    """Corpus vector indexes and supplemental ids that need a text lookup."""
    vectors = set()
    supplemental = set()
    for row in rows:
        for gold in row.get("gold") or []:
            if gold.get("origin") == "supplemental" and gold.get("supplemental_id"):
                supplemental.add(gold["supplemental_id"])
            elif gold.get("vector_index") is not None:
                vectors.add(int(gold["vector_index"]))
        for hit in row.get("retrieved") or []:
            if hit.get("origin") == "supplemental" or str(hit.get("evidence_id") or "").startswith("supp::"):
                if hit.get("evidence_id"):
                    supplemental.add(hit["evidence_id"])
            elif hit.get("vector_index") is not None:
                vectors.add(int(hit["vector_index"]))
    return vectors, supplemental


def load_supplemental_texts(path: Optional[str]) -> Dict[str, Dict[str, str]]:
    lookup: Dict[str, Dict[str, str]] = {}
    if not path or not os.path.isfile(path):
        print(f"Supplemental evidence file not found: {path}")
        return lookup
    for obj in load_jsonl(path):
        sid = obj.get("supplemental_id")
        if not sid:
            continue
        lookup[sid] = {
            "evidence_id": sid,
            "pair_id": obj.get("retrieved_pair_id") or "",
            "doi": obj.get("retrieved_doi") or "",
            "type": obj.get("type") or "",
            "statement": str(obj.get("statement") or "").strip(),
            "material": str(obj.get("material") or "").strip(),
        }
    print(f"Supplemental texts: {len(lookup)} from {path}")
    return lookup


def load_corpus_texts(meta_path: str, vector_indexes: set) -> Dict[int, Dict[str, str]]:
    """Statement text for corpus rows. Parquet stores statement, or original_context as statement."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    lookup: Dict[int, Dict[str, str]] = {}
    if not vector_indexes:
        return lookup
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"Evidence metadata not found: {meta_path}")
    needed = pa.array(np.fromiter(vector_indexes, dtype=np.int64))
    columns = [
        "vector_index",
        "evidence_id",
        "pair_id",
        "evidence_type",
        "doi",
        "statement",
        "material",
    ]
    pf = pq.ParquetFile(meta_path)
    print(
        f"Scanning evidence metadata for {len(vector_indexes)} vectors: {meta_path}",
        flush=True,
    )
    for batch in tqdm(
        pf.iter_batches(batch_size=200_000, columns=columns),
        desc="Evidence metadata",
        unit="batch",
    ):
        mask = pc.is_in(batch.column("vector_index"), value_set=needed)
        sub = batch.filter(mask)
        if sub.num_rows == 0:
            continue
        for row in sub.to_pylist():
            lookup[int(row["vector_index"])] = {
                "evidence_id": row.get("evidence_id") or "",
                "pair_id": row.get("pair_id") or "",
                "doi": row.get("doi") or "",
                "type": row.get("evidence_type") or "",
                "statement": str(row.get("statement") or "").strip(),
                "material": str(row.get("material") or "").strip(),
            }
    print(f"Corpus texts found: {len(lookup)} / {len(vector_indexes)}")
    return lookup


def _retrieval_record(hit_or_gold: Dict[str, Any], corpus: Dict[int, Dict[str, str]], supplemental: Dict[str, Dict[str, str]]) -> Optional[Dict[str, str]]:
    if hit_or_gold.get("origin") == "supplemental" or str(hit_or_gold.get("evidence_id") or "").startswith("supp::"):
        sid = hit_or_gold.get("supplemental_id") or hit_or_gold.get("evidence_id")
        return supplemental.get(sid) if sid else None
    if hit_or_gold.get("supplemental_id"):
        rec = supplemental.get(hit_or_gold["supplemental_id"])
        if rec is not None:
            return rec
    vector_index = hit_or_gold.get("vector_index")
    if vector_index is None:
        return None
    return corpus.get(int(vector_index))


def _material_of(rec: Optional[Dict[str, str]], doi: Optional[str], mat_map: Dict[str, str]) -> str:
    material = lookup_material(mat_map, doi)
    if material == "unknown" and rec and rec.get("material"):
        return rec["material"]
    return material


def _gold_keys(row: Dict[str, Any]) -> Tuple[set, set]:
    vectors = set()
    supplemental = set()
    for gold in row.get("gold") or []:
        if gold.get("vector_index") is not None:
            vectors.add(int(gold["vector_index"]))
        if gold.get("supplemental_id"):
            supplemental.add(gold["supplemental_id"])
        corpus_id = gold.get("corpus_evidence_id")
        if corpus_id:
            supplemental.add("eid::" + corpus_id)
    return vectors, supplemental


def _hit_is_gold(hit: Dict[str, Any], gold_vectors: set, gold_ids: set) -> bool:
    if hit.get("origin") == "supplemental" or str(hit.get("evidence_id") or "").startswith("supp::"):
        return hit.get("evidence_id") in gold_ids
    vector_index = hit.get("vector_index")
    if vector_index is not None and int(vector_index) in gold_vectors:
        return True
    evidence_id = hit.get("evidence_id")
    return bool(evidence_id) and ("eid::" + evidence_id) in gold_ids


def build_retrieval_user_prompt(
    row: Dict[str, Any],
    target_ms: str,
    reference_positives: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    verified_target_mechanism: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "stratum": "RETRIEVAL",
        "target_pair_id": row.get("pair_id"),
        "pair_text": parse_pair_text(row.get("pair_text"), row),
        "target_material_system": target_ms,
        "verified_target_mechanism": verified_target_mechanism,
        "labeling_constraint": (
            "Label supports only when the candidate evidence text is the same "
            "statement or original_context as a reference positive whose "
            "source_pair_id equals target_pair_id. Otherwise label not_supports."
        ),
        "reference_positives": [
            {
                "evidence_id": p["evidence_id"],
                "evidence_text": p["evidence_text"],
                "source_pair_id": p.get("source_pair_id"),
                "same_target_pair": p.get("source_pair_id") == row.get("pair_id"),
            }
            for p in reference_positives
            if p.get("evidence_text")
        ],
        "candidates_to_label": [
            {
                "evidence_id": c["evidence_id"],
                "evidence_text": c["evidence_text"],
                "source_pair_id": c.get("source_pair_id"),
                "source_material_system": c.get("source_material_system"),
                "source_doi": c.get("source_doi"),
            }
            for c in candidates
        ],
    }


def annotate_retrieval_query(
    row_idx: int,
    row: Dict[str, Any],
    corpus_texts: Dict[int, Dict[str, str]],
    supplemental_texts: Dict[str, Dict[str, str]],
    mat_map: Dict[str, str],
    system_prompt: str,
    client: Optional[OpenAI],
    model: str,
    batch_size: int,
    dry_run: bool,
    save_full_io: bool,
    pair_data_root: str = DEFAULT_PAIR_DATA_ROOT,
    mechanism_root: str = DEFAULT_MECHANISM_ROOT,
) -> Dict[str, Any]:
    """Gold stays a reference. Every other retrieved hit is sent to the LLM."""
    target_doi = row.get("doi")
    target_ms = lookup_material(mat_map, target_doi)
    pair_id = row.get("pair_id")
    verified_mech, mech_meta = extract_verified_target_mechanism(
        row, pair_data_root=pair_data_root, mechanism_root=mechanism_root
    )
    gold_vectors, gold_ids = _gold_keys(row)

    positives = []
    n_pos_missing = 0
    for gold in row.get("gold") or []:
        rec = _retrieval_record(gold, corpus_texts, supplemental_texts)
        text = (rec or {}).get("statement") or ""
        if not text:
            n_pos_missing += 1
        source_pair = (rec or {}).get("pair_id") or gold.get("retrieved_pair_id") or ""
        source_doi = (rec or {}).get("doi") or ""
        positives.append(
            {
                "evidence_id": gold.get("evidence_id"),
                "evidence_text": text,
                "source_pair_id": source_pair,
                "source_doi": source_doi,
                "source_material_system": _material_of(rec, source_doi, mat_map),
                "corpus_evidence_id": (rec or {}).get("evidence_id") or gold.get("corpus_evidence_id"),
                "vector_index": gold.get("vector_index"),
                "origin": gold.get("origin"),
            }
        )

    candidates: List[Dict[str, Any]] = []
    n_cand_missing = 0
    for hit in row.get("retrieved") or []:
        if _hit_is_gold(hit, gold_vectors, gold_ids):
            continue
        rec = _retrieval_record(hit, corpus_texts, supplemental_texts)
        text = (rec or {}).get("statement") or ""
        if not text:
            n_cand_missing += 1
        source_doi = (rec or {}).get("doi") or ""
        rank = int(hit.get("rank") or (len(candidates) + 1))
        candidates.append(
            {
                "evidence_id": rank,
                "evidence_text": text,
                "source_pair_id": (rec or {}).get("pair_id") or "",
                "source_doi": source_doi,
                "source_material_system": _material_of(rec, source_doi, mat_map),
                "origin_label": False,
                "corpus_evidence_id": (rec or {}).get("evidence_id") or hit.get("evidence_id"),
                "origin": hit.get("origin"),
                "vector_index": hit.get("vector_index"),
                "retrieved_rank": rank,
                "retrieved_score": hit.get("score"),
            }
        )

    bs = batch_size if batch_size > 0 else max(len(candidates), 1)
    batches = [candidates[i : i + bs] for i in range(0, len(candidates), bs)]
    jobs = []
    llm_model_inputs: List[Dict[str, Any]] = []
    for bi, batch in enumerate(batches):
        user_obj = build_retrieval_user_prompt(
            row, target_ms, positives, batch, verified_mech
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_obj, ensure_ascii=False, indent=2)},
        ]
        jobs.append((bi, batch, messages))
        llm_model_inputs.append(
            {
                "batch_index": bi,
                "n_candidates": len(batch),
                "messages": messages,
            }
        )

    results_by_bi: Dict[int, Dict[str, Any]] = {}
    if jobs:
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            future_map = {
                ex.submit(call_llm_batch, client, model, system_prompt, messages, dry_run): (bi, batch, messages)
                for bi, batch, messages in jobs
            }
            for fut in as_completed(future_map):
                bi, batch, messages = future_map[fut]
                raw, parsed, error = fut.result()
                results_by_bi[bi] = {
                    "batch_index": bi,
                    "n_candidates_sent": len(batch),
                    "raw_output": raw,
                    "parsed_output": parsed,
                    "error": error,
                    "messages": messages if save_full_io else None,
                }

    batch_ios = []
    merged_labels = []
    errors = []
    for bi in range(len(batches)):
        bio = results_by_bi.get(bi)
        if bio is None:
            continue
        batch_ios.append(bio)
        if bio.get("error"):
            errors.append(f"batch {bi + 1}: {bio['error']}")
        merged_labels.extend(labels_from_parsed(bio.get("parsed_output")))

    label_by_id = {}
    for lab in merged_labels:
        try:
            label_by_id[int(lab["evidence_id"])] = lab
        except Exception:
            continue

    llm_joined = []
    for cand in candidates:
        lab = label_by_id.get(int(cand["evidence_id"]))
        item = dict(cand)
        if lab is None:
            item.update(
                {
                    "final_label": None,
                    "label_source": "llm_missing" if not dry_run else "dry_run",
                    "llm_label": None,
                    "llm_rationale": None,
                }
            )
        else:
            item.update(
                {
                    "final_label": lab.get("llm_label"),
                    "label_source": "llm",
                    "llm_label": lab.get("llm_label"),
                    "llm_rationale": lab.get("llm_rationale"),
                }
            )
        llm_joined.append(item)

    n_llm_supports = sum(1 for x in llm_joined if x.get("final_label") == "supports")
    strata_io = [
        {
            "stratum": "RETRIEVAL",
            "similarity_range": "none",
            "n_candidates_total": len(candidates),
            "n_auto_supports": 0,
            "n_sent_to_llm": len(candidates),
            "n_api_calls": len(batch_ios),
            "auto_rule_counts": {},
            "auto_annotations": [],
            "llm_annotations_joined": llm_joined,
            "llm_labels_merged": merged_labels,
            "errors": errors,
            "batch_ios": batch_ios if save_full_io else None,
        }
    ]
    return {
        "row_idx": row_idx,
        "target_pair_id": pair_id,
        "target_pair_text": row.get("pair_text"),
        "target_material_system": target_ms,
        "target_doi": target_doi,
        "verified_target_mechanism": verified_mech,
        "verified_target_mechanism_meta": mech_meta,
        "n_reference_positives": len(positives),
        "n_tentative_negatives": len(candidates),
        "n_sim_from_embedding": 0,
        "n_sim_from_lexical": 0,
        "n_auto_supports": 0,
        "n_llm_supports": n_llm_supports,
        "n_sent_to_llm": len(candidates),
        "n_llm_jobs": len(jobs),
        "n_missing_positive_text": n_pos_missing,
        "n_missing_candidate_text": n_cand_missing,
        "auto_rule_counts": {},
        "llm_model_inputs": llm_model_inputs if save_full_io else None,
        "strata_io": strata_io,
        "all_annotations": llm_joined,
        "label_source_counts": dict(Counter(x.get("label_source") for x in llm_joined)),
        "final_label_counts": dict(Counter(x.get("final_label") for x in llm_joined)),
    }


def annotate_one_query(
    row_idx: int,
    row: Dict[str, Any],
    emb_sims: Dict[Tuple[str, int], Dict[str, Any]],
    mat_map: Dict[str, str],
    system_prompt: str,
    client: Optional[OpenAI],
    model: str,
    batch_size: int,
    dry_run: bool,
    save_full_io: bool,
    pair_data_root: str = DEFAULT_PAIR_DATA_ROOT,
    mechanism_root: str = DEFAULT_MECHANISM_ROOT,
) -> Dict[str, Any]:
    target_doi = row.get("doi")
    target_ms = lookup_material(mat_map, target_doi)
    pair_id = row.get("pair_id")
    verified_mech, mech_meta = extract_verified_target_mechanism(
        row, pair_data_root=pair_data_root, mechanism_root=mechanism_root
    )

    positives = []
    pos_text_by_id: Dict[int, str] = {}
    for ev in row.get("evidences", []):
        if not bool(ev.get("label", False)):
            continue
        eid = ev.get("evidence_id")
        text = get_evidence_text(ev)
        positives.append(
            {
                "evidence_id": eid,
                "evidence_text": text,
                "source_pair_id": ev.get("retrieved_pair_id") or pair_id,
                "source_material_system": target_ms,
            }
        )
        if eid is not None:
            try:
                pos_text_by_id[int(eid)] = text
            except Exception:
                pass

    candidates: List[Dict[str, Any]] = []
    n_emb = 0
    n_lex = 0
    for ev_idx, ev in enumerate(row.get("evidences", [])):
        if bool(ev.get("label", False)):
            continue
        ev_text = get_evidence_text(ev)
        source_doi = ev.get("retrieved_doi")
        try:
            eid = int(ev.get("evidence_id", ev_idx))
        except Exception:
            eid = ev_idx

        emb = emb_sims.get((pair_id, eid)) if pair_id else None
        if emb is not None:
            n_emb += 1
            score = float(emb["max_pos_similarity"])
            matched_id = emb.get("matched_pos_evidence_id", emb.get("matched_pos_ev_idx"))
            try:
                matched_id = int(matched_id) if matched_id is not None else None
            except Exception:
                matched_id = None
            matched_text = pos_text_by_id.get(matched_id, "") if matched_id is not None else ""
            sim_source = "embedding"
            match_kind = "emb"
        else:
            n_lex += 1
            score, matched_id, match_kind, matched_text = lexical_max_pos_match(
                ev_text, positives
            )
            sim_source = "lexical"

        candidates.append(
            {
                "evidence_id": eid,
                "evidence_text": ev_text,
                "source_pair_id": ev.get("retrieved_pair_id"),
                "source_doi": source_doi,
                "source_material_system": lookup_material(mat_map, source_doi),
                "origin_label": False,
                "max_pos_similarity": float(score),
                "sim_source": sim_source,
                "match_kind": match_kind,
                "matched_positive_evidence_id": matched_id,
                "matched_positive_text_short": truncate(matched_text, 300)
                if matched_text
                else None,
                "retrieved_rank": ev.get("retrieved_rank"),
                "retrieved_link": ev.get("retrieved_link"),
            }
        )

    auto_items: List[Dict[str, Any]] = []
    llm_pool: List[Dict[str, Any]] = []
    auto_rule_counts = Counter()
    for c in candidates:
        auto = apply_auto_rules_emb(c, target_ms, target_doi)
        if auto is None:
            auto = apply_auto_rules_lexical(c, target_doi)
        if auto is not None:
            item = dict(c)
            item.update(auto)
            auto_items.append(item)
            auto_rule_counts[auto["label_source"]] += 1
        else:
            llm_pool.append(c)

    llm_pool = sorted(llm_pool, key=lambda x: -float(x["max_pos_similarity"]))

    bs = batch_size if batch_size > 0 else max(len(llm_pool), 1)
    batches = [llm_pool[i : i + bs] for i in range(0, len(llm_pool), bs)]
    jobs = []
    llm_model_inputs: List[Dict[str, Any]] = []
    for bi, batch in enumerate(batches):
        user_obj = build_user_prompt(
            row, target_ms, positives, batch, verified_mech
        )
        user_raw = json.dumps(user_obj, ensure_ascii=False, indent=2)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_raw},
        ]
        jobs.append((bi, batch, messages))
        llm_model_inputs.append(
            {
                "batch_index": bi,
                "n_candidates": len(batch),
                "messages": messages,
            }
        )

    results_by_bi: Dict[int, Dict[str, Any]] = {}
    if jobs:
        max_workers = min(len(jobs), max(len(jobs), 1))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_map = {}
            for bi, batch, messages in jobs:
                fut = ex.submit(
                    call_llm_batch,
                    client,
                    model,
                    system_prompt,
                    messages,
                    dry_run,
                )
                future_map[fut] = (bi, batch, messages)
            for fut in as_completed(future_map):
                bi, batch, messages = future_map[fut]
                raw, parsed, error = fut.result()
                results_by_bi[bi] = {
                    "batch_index": bi,
                    "n_candidates_sent": len(batch),
                    "raw_output": raw,
                    "parsed_output": parsed,
                    "error": error,
                    "messages": messages if save_full_io else None,
                }

    all_annotated: List[Dict[str, Any]] = list(auto_items)
    batch_ios = []
    merged_labels = []
    errors = []
    for bi in range(len(batches)):
        bio = results_by_bi.get(bi)
        if bio is None:
            continue
        batch_ios.append(bio)
        if bio.get("error"):
            errors.append(f"batch {bi + 1}: {bio['error']}")
        merged_labels.extend(labels_from_parsed(bio.get("parsed_output")))

    label_by_id = {}
    for lab in merged_labels:
        try:
            label_by_id[int(lab["evidence_id"])] = lab
        except Exception:
            continue

    llm_joined = []
    for c in llm_pool:
        eid = int(c["evidence_id"])
        lab = label_by_id.get(eid)
        item = dict(c)
        if lab is None:
            item.update(
                {
                    "final_label": None,
                    "label_source": "llm_missing" if not dry_run else "dry_run",
                    "llm_label": None,
                    "llm_rationale": None,
                }
            )
        else:
            item.update(
                {
                    "final_label": lab.get("llm_label"),
                    "label_source": "llm",
                    "llm_label": lab.get("llm_label"),
                    "llm_rationale": lab.get("llm_rationale"),
                }
            )
        llm_joined.append(item)
        all_annotated.append(item)

    n_llm_supports = sum(1 for x in llm_joined if x.get("final_label") == "supports")
    n_auto_supports = len(auto_items)

    strata_io = [
        {
            "stratum": "AUTO",
            "similarity_range": "emb>=0.99+(same_doi|same_ms) OR same_doi+lex>=0.99",
            "n_candidates_total": len(auto_items),
            "n_auto_supports": n_auto_supports,
            "n_sent_to_llm": 0,
            "n_api_calls": 0,
            "auto_rule_counts": dict(auto_rule_counts),
            "auto_annotations": auto_items,
            "llm_annotations_joined": [],
            "llm_labels_merged": [],
            "errors": [],
            "batch_ios": None,
        },
        {
            "stratum": "LLM",
            "similarity_range": "remainder_single_pool_bs30",
            "n_candidates_total": len(llm_pool),
            "n_auto_supports": 0,
            "n_sent_to_llm": len(llm_pool),
            "n_api_calls": len(batch_ios),
            "auto_annotations": [],
            "llm_annotations_joined": llm_joined,
            "llm_labels_merged": merged_labels,
            "errors": errors,
            "batch_ios": batch_ios if save_full_io else None,
        },
    ]

    return {
        "row_idx": row_idx,
        "target_pair_id": pair_id,
        "target_pair_text": row.get("pair_text"),
        "target_material_system": target_ms,
        "target_doi": target_doi,
        "verified_target_mechanism": verified_mech,
        "verified_target_mechanism_meta": mech_meta,
        "n_reference_positives": len(positives),
        "n_tentative_negatives": len(candidates),
        "n_sim_from_embedding": n_emb,
        "n_sim_from_lexical": n_lex,
        "n_auto_supports": n_auto_supports,
        "n_llm_supports": n_llm_supports,
        "n_sent_to_llm": len(llm_pool),
        "n_llm_jobs": len(jobs),
        "auto_rule_counts": dict(auto_rule_counts),
        "llm_model_inputs": llm_model_inputs if save_full_io else None,
        "strata_io": strata_io,
        "all_annotations": all_annotated,
        "label_source_counts": dict(Counter(x.get("label_source") for x in all_annotated)),
        "final_label_counts": dict(Counter(x.get("final_label") for x in all_annotated)),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--test_path", default=DEFAULT_TEST_PATH)
    p.add_argument("--neg_sim_path", default=DEFAULT_NEG_SIM_PATH)
    p.add_argument("--output_file_root", default="data/rebuilded_matmech")
    p.add_argument("--pair_data_root", default=DEFAULT_PAIR_DATA_ROOT)
    p.add_argument("--mechanism_root", default=DEFAULT_MECHANISM_ROOT)
    p.add_argument("--guideline_path", default=DEFAULT_GUIDELINE)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--row_idx", type=int, default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--refill_missing", action="store_true")
    p.add_argument("--save_full_io", action="store_true")
    p.add_argument(
        "--base_url",
        default=None,
        help="OpenAI-compatible base URL (or set LOCAL_LLM_BASE_URL).",
    )
    p.add_argument(
        "--api_key",
        default=None,
        help="API key (or set OPENAI_API_KEY / LOCAL_LLM_API_KEY). Keyless local servers can use EMPTY.",
    )
    p.add_argument("--model", default="gemma-4-31B-it")
    p.add_argument("--no_model_subdir", action="store_true")
    p.add_argument("--batch_size", type=int, default=30)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument(
        "--from_retrieval",
        action="store_true",
        help="Read retrieval.jsonl. Gold items are reference positives; other hits are relabeled.",
    )
    p.add_argument("--evidence_meta", default=DEFAULT_EVIDENCE_META)
    p.add_argument(
        "--missing_evidence",
        default=None,
        help="Supplemental evidence jsonl. Defaults to missing_evidence.jsonl beside --test_path.",
    )
    return p.parse_args()


def annotation_record(row_idx: int, result: Dict[str, Any], item: Dict[str, Any]) -> Dict[str, Any]:
    rec = {
        "row_idx": row_idx,
        "pair_id": result["target_pair_id"],
        "evidence_id": item.get("evidence_id"),
        "final_label": item.get("final_label"),
        "label_source": item.get("label_source"),
        "max_pos_similarity": item.get("max_pos_similarity"),
        "sim_source": item.get("sim_source"),
        "source_pair_id": item.get("source_pair_id"),
        "source_doi": item.get("source_doi"),
        "llm_rationale": item.get("llm_rationale"),
    }
    if item.get("corpus_evidence_id") or item.get("origin"):
        rec["corpus_evidence_id"] = item.get("corpus_evidence_id")
        rec["origin"] = item.get("origin")
        rec["vector_index"] = item.get("vector_index")
        rec["retrieved_rank"] = item.get("retrieved_rank")
    return rec


def run_annotate(
    args: argparse.Namespace,
    retrieval_mode: bool,
    row_idx: int,
    row: Dict[str, Any],
    emb_sims: Dict[Tuple[str, int], Dict[str, Any]],
    corpus_texts: Dict[int, Dict[str, str]],
    supplemental_texts: Dict[str, Dict[str, str]],
    mat_map: Dict[str, str],
    system_prompt: str,
    client: Optional[OpenAI],
    save_full_io: bool,
) -> Dict[str, Any]:
    if retrieval_mode:
        return annotate_retrieval_query(
            row_idx=row_idx,
            row=row,
            corpus_texts=corpus_texts,
            supplemental_texts=supplemental_texts,
            mat_map=mat_map,
            system_prompt=system_prompt,
            client=client,
            model=args.model,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            save_full_io=save_full_io,
            pair_data_root=args.pair_data_root,
            mechanism_root=args.mechanism_root,
        )
    return annotate_one_query(
        row_idx=row_idx,
        row=row,
        emb_sims=emb_sims,
        mat_map=mat_map,
        system_prompt=system_prompt,
        client=client,
        model=args.model,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
        save_full_io=save_full_io,
        pair_data_root=args.pair_data_root,
        mechanism_root=args.mechanism_root,
    )


def main():
    args = parse_args()
    if args.refill_missing:
        args.all = True
    if not args.all and args.row_idx is None:
        args.row_idx = 0

    if not args.no_model_subdir:
        tag = model_run_tag(args.model)
        if os.path.basename(os.path.normpath(args.out_dir)) != tag:
            args.out_dir = os.path.join(args.out_dir, "runs", tag)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_dir) or ".", exist_ok=True)
    per_query_dir = os.path.join(args.out_dir, "per_query")
    os.makedirs(per_query_dir, exist_ok=True)
    print(f"Output dir (isolated by model): {args.out_dir}")

    print(f"Loading test set: {args.test_path}")
    rows = load_jsonl(args.test_path)
    print(f"Loaded queries: {len(rows)}")
    retrieval_mode = bool(args.from_retrieval) or bool(rows and is_retrieval_row(rows[0]))
    if retrieval_mode and rows and not is_retrieval_row(rows[0]):
        raise SystemExit(f"--from_retrieval expects retrieval.jsonl, got {args.test_path}")

    print(f"Loading guideline: {args.guideline_path}")
    system_prompt = load_guideline(args.guideline_path)
    if retrieval_mode:
        system_prompt = system_prompt + "\n\n" + RETRIEVAL_STRICT_INSTRUCTION
        print("Retrieval mode: gold is reference-only; no similarity; strict same-wording rule")

    print(f"Loading material map: {args.output_file_root}")
    mat_map = load_material_map(args.output_file_root)
    print(f"Material map size: {len(mat_map)}")

    emb_sims: Dict[Tuple[str, int], Dict[str, Any]] = {}
    corpus_texts: Dict[int, Dict[str, str]] = {}
    supplemental_texts: Dict[str, Dict[str, str]] = {}
    if retrieval_mode:
        missing_path = args.missing_evidence
        if not missing_path:
            missing_path = os.path.join(os.path.dirname(args.test_path) or ".", "missing_evidence.jsonl")
        vectors, _supp_ids = collect_retrieval_keys(rows)
        supplemental_texts = load_supplemental_texts(missing_path)
        corpus_texts = load_corpus_texts(args.evidence_meta, vectors)
    else:
        print(f"Indexing embedding similarities: {args.neg_sim_path}")
        emb_sims = index_emb_sims(args.neg_sim_path)
        print(f"Indexed emb sim entries: {len(emb_sims)}")

    base_url = args.base_url or os.environ.get("LOCAL_LLM_BASE_URL")
    api_key = (
        args.api_key
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("LOCAL_LLM_API_KEY")
        or "EMPTY"
    )
    if not args.dry_run and not base_url:
        raise SystemExit("Pass --base_url or set LOCAL_LLM_BASE_URL")
    client = None if args.dry_run else OpenAI(base_url=base_url, api_key=api_key)

    if args.all:
        end = args.end if args.end is not None else len(rows)
        if args.refill_missing:
            missing_files = set(list_missing_pair_files(per_query_dir))
            indices = []
            for i in range(max(0, args.start), min(end, len(rows))):
                fn = pair_id_to_filename(rows[i]["pair_id"])
                if fn in missing_files:
                    indices.append(i)
            print(f"--refill_missing: {len(indices)} queries")
        else:
            indices = list(range(max(0, args.start), min(end, len(rows))))

        ann_path = os.path.join(args.out_dir, "all_annotations.jsonl")
        append_ann = (not args.refill_missing) and args.resume and os.path.exists(ann_path)
        ann_mode = "a" if append_ann else "w"
        ann_f = None if args.refill_missing else open(ann_path, ann_mode, encoding="utf-8")

        global_src = Counter()
        global_lab = Counter()
        n_done = n_skip = n_fail = 0
        n_auto_total = n_llm_supports_total = 0
        n_emb_total = n_lex_total = 0

        try:
            for row_idx in tqdm(indices, desc="Queries", unit="query"):
                pair_id = rows[row_idx]["pair_id"]
                out_json = os.path.join(per_query_dir, pair_id_to_filename(pair_id))
                if args.resume and (not args.refill_missing) and os.path.isfile(out_json):
                    n_skip += 1
                    continue
                try:
                    result = run_annotate(
                        args,
                        retrieval_mode,
                        row_idx,
                        rows[row_idx],
                        emb_sims,
                        corpus_texts,
                        supplemental_texts,
                        mat_map,
                        system_prompt,
                        client,
                        args.save_full_io,
                    )
                except Exception as e:
                    n_fail += 1
                    with open(
                        os.path.join(args.out_dir, "failures.jsonl"),
                        "a",
                        encoding="utf-8",
                    ) as ff:
                        ff.write(
                            json.dumps(
                                {"row_idx": row_idx, "pair_id": pair_id, "error": str(e)},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    continue

                if not args.dry_run:
                    with open(out_json, "w", encoding="utf-8") as f:
                        json.dump(result, f, ensure_ascii=False)
                    if ann_f is not None:
                        for item in result["all_annotations"]:
                            ann_f.write(
                                json.dumps(
                                    annotation_record(row_idx, result, item),
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        ann_f.flush()

                global_src.update(result["label_source_counts"])
                global_lab.update(result["final_label_counts"])
                n_auto_total += int(result.get("n_auto_supports") or 0)
                n_llm_supports_total += int(result.get("n_llm_supports") or 0)
                n_emb_total += int(result.get("n_sim_from_embedding") or 0)
                n_lex_total += int(result.get("n_sim_from_lexical") or 0)
                n_done += 1
        finally:
            if ann_f is not None:
                ann_f.close()

        if args.refill_missing and not args.dry_run:
            summary = rebuild_aggregates_from_per_query(
                args.out_dir, per_query_dir, args.model, args.batch_size
            )
            summary["n_refilled"] = n_done
            summary["n_failed_refill"] = n_fail
            summary["n_auto_supports_total"] = n_auto_total
            summary["n_llm_supports_total"] = n_llm_supports_total
            summary["n_sim_from_embedding_total"] = n_emb_total
            summary["n_sim_from_lexical_total"] = n_lex_total
            with open(os.path.join(args.out_dir, "full_run_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return

        summary = {
            "n_queries_planned": len(indices),
            "n_done": n_done,
            "n_skipped_resume": n_skip,
            "n_failed": n_fail,
            "n_auto_supports_total": n_auto_total,
            "n_llm_supports_total": n_llm_supports_total,
            "n_sim_from_embedding_total": n_emb_total,
            "n_sim_from_lexical_total": n_lex_total,
            "label_source_counts": dict(global_src),
            "final_label_counts": dict(global_lab),
            "per_query_dir": per_query_dir,
            "all_annotations": ann_path,
            "batch_size": args.batch_size,
            "model": args.model,
            "neg_sim_path": None if retrieval_mode else args.neg_sim_path,
            "test_path": args.test_path,
            "from_retrieval": retrieval_mode,
        }
        with open(os.path.join(args.out_dir, "full_run_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    # single query
    row_idx = int(args.row_idx)
    result = run_annotate(
        args,
        retrieval_mode,
        row_idx,
        rows[row_idx],
        emb_sims,
        corpus_texts,
        supplemental_texts,
        mat_map,
        system_prompt,
        client,
        bool(args.save_full_io or (not args.all)),
    )

    print("verified_target_mechanism_meta:", result.get("verified_target_mechanism_meta"))
    print(
        f"sim_source: embedding={result.get('n_sim_from_embedding')} "
        f"lexical={result.get('n_sim_from_lexical')}"
    )
    print_query_label_breakdown(result)

    if not args.dry_run:
        out_json = os.path.join(
            per_query_dir, pair_id_to_filename(result["target_pair_id"])
        )
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Wrote: {out_json}")

        demo_json = os.path.join(args.out_dir, f"llm_fn_demo_query{row_idx}.json")
        with open(demo_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Wrote: {demo_json}")


if __name__ == "__main__":
    main()
