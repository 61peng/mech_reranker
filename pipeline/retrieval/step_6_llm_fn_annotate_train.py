"""
FN annotation for revision train set (no embedding).

Pipeline per query:
  1) Auto-support (same DOI + high textual match to any positive):
       - exact (whitespace-normalized)
       - stronger normalized equality
       - difflib ratio >= 0.99
  2) Remaining negatives → LLM in concurrent batches (default batch_size=30)

Output layout mirrors the test annotator:
  dataset/step6_false_negtive/train/runs/<model>/per_query/<pair_id>.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
from tqdm import tqdm

DEFAULT_TRAIN_PATH = "data/pipeline_output/retrieval/step5_build_dataset/revision/train.jsonl"
DEFAULT_GUIDELINE = "data/pipeline_output/retrieval/step6_false_negtive/annotation_guideline.md"
DEFAULT_OUT_DIR = "data/pipeline_output/retrieval/step6_false_negtive/train"
DEFAULT_PAIR_DATA_ROOT = "data/pipeline_output/retrieval/step1_pair_data"
DEFAULT_MECHANISM_ROOT = "data/rebuilded_matmech"

AUTO_LEX_THRESHOLD = 0.99

_pair_dataset_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
_mechanism_doc_cache: Dict[str, Optional[Dict[str, Any]]] = {}


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_guideline(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_material_map(output_root: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not os.path.isdir(output_root):
        return mapping
    for journal in os.listdir(output_root):
        path = os.path.join(output_root, journal, "json", "paper_type.json")
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            doi = item.get("doi") or ""
            content = item.get("content")
            if isinstance(content, str):
                try:
                    content = json.loads(content)
                except Exception:
                    continue
            if not isinstance(content, dict):
                continue
            ms = content.get("detected_material_system")
            if not doi or not ms:
                continue
            mapping[doi] = ms
            if doi.startswith("10.1007_"):
                mapping[doi[len("10.1007_") :]] = ms
            if "_" in doi:
                mapping[doi.split("_", 1)[1]] = ms
    return mapping


def lookup_material(mapping: Dict[str, str], doi: Optional[str]) -> str:
    if not doi:
        return "unknown"
    for key in (doi, f"10.1007_{doi}", doi.replace("/", "_")):
        if key in mapping:
            return mapping[key]
    for key, ms in mapping.items():
        if doi in key or key.endswith(doi):
            return ms
    return "unknown"


def normalize_doi(doi: Optional[str]) -> str:
    if not doi:
        return ""
    return str(doi).strip().lower()


def same_doi(a: Optional[str], b: Optional[str]) -> bool:
    na, nb = normalize_doi(a), normalize_doi(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    # tolerate missing publisher prefix on one side
    return na.endswith(nb) or nb.endswith(na) or na.split("_", 1)[-1] == nb.split("_", 1)[-1]


def normalize_link_key(link: str) -> str:
    link = (link or "").strip().replace("->", "→")
    link = " ".join(link.split())
    link = link.replace(" → ", "→").replace("→", " → ")
    return " ".join(link.split())


def _load_pair_index(pair_data_root: str, journal: str) -> Dict[str, Dict[str, Any]]:
    key = f"{pair_data_root}::{journal}"
    if key in _pair_dataset_cache:
        return _pair_dataset_cache[key]
    path = os.path.join(pair_data_root, journal, "pair_dataset.jsonl")
    index: Dict[str, Dict[str, Any]] = {}
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                x = json.loads(line)
                index[x["pair_id"]] = x
    _pair_dataset_cache[key] = index
    return index


def lookup_pair_record(
    pair_data_root: str,
    row: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Resolve LINK/aspect from step1 pair_dataset (exact pair_id, else doi+link+aspect)."""
    journal = row.get("journal") or ""
    index = _load_pair_index(pair_data_root, journal)
    pid = row.get("pair_id")
    if pid and pid in index:
        return index[pid]

    # short/long doi + same link/aspect/cause
    link = normalize_link_key(row.get("link") or "")
    aspect_idx = row.get("aspect_idx")
    cause = " ".join(str(row.get("cause_aspect") or "").split())
    doi = row.get("doi") or ""
    for rec in index.values():
        if rec.get("aspect_idx") != aspect_idx:
            continue
        if normalize_link_key(rec.get("link") or "") != link:
            continue
        if not same_doi(rec.get("doi"), doi):
            continue
        if cause and " ".join(str(rec.get("cause_aspect") or "").split()) == cause:
            return rec
    # fallback: doi + link + aspect only
    for rec in index.values():
        if (
            rec.get("aspect_idx") == aspect_idx
            and normalize_link_key(rec.get("link") or "") == link
            and same_doi(rec.get("doi"), doi)
        ):
            return rec
    return None


def resolve_mechanism_path(
    mechanism_root: str,
    journal: str,
    doi: Optional[str],
    source_path: Optional[str] = None,
) -> Optional[str]:
    candidates = []
    if doi:
        d = str(doi).strip()
        base_names = [d]
        if not d.startswith("10."):
            for pref in ("10.1007_", "10.1016_", "10.1002_", "10.1038_", "10.1021_"):
                base_names.append(pref + d)
        # also if already prefixed, try stripped
        if "_" in d and d.split("_", 1)[0].startswith("10."):
            base_names.append(d.split("_", 1)[1])
        for name in base_names:
            candidates.append(
                os.path.join(mechanism_root, journal, "json", "mechanism", f"{name}.json")
            )
    if source_path:
        # evidence/.../X.json -> mechanism/.../X.json (and with common prefixes)
        sp = source_path.replace("/json/evidence/", "/json/mechanism/")
        # Stored paths may still use the old output_file/ prefix
        if sp.startswith("output_file/"):
            sp = os.path.join("data", "rebuilded_matmech", sp[len("output_file/") :])
        elif sp.startswith("data/output_file/"):
            sp = "data/rebuilded_matmech/" + sp[len("data/output_file/") :]
        if not os.path.isabs(sp):
            candidates.append(sp)
        bn = os.path.basename(sp)
        candidates.append(os.path.join(mechanism_root, journal, "json", "mechanism", bn))

    for path in candidates:
        if os.path.isfile(path):
            return path
        # suffix match in mechanism dir
        dirname, basename = os.path.dirname(path), os.path.basename(path)
        if os.path.isdir(dirname) and basename:
            try:
                for fn in os.listdir(dirname):
                    if fn == basename or fn.endswith("_" + basename):
                        return os.path.join(dirname, fn)
            except OSError:
                pass
    return None


def load_mechanism_doc(path: str) -> Optional[Dict[str, Any]]:
    if path in _mechanism_doc_cache:
        return _mechanism_doc_cache[path]
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except Exception:
        doc = None
    _mechanism_doc_cache[path] = doc
    return doc


def extract_verified_target_mechanism(
    row: Dict[str, Any],
    pair_data_root: str,
    mechanism_root: str,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Returns (mechanism_field_or_None, debug_meta).
    mechanism_field is aspects[i].mechanism = {phenomenon, mechanism}.
    """
    meta: Dict[str, Any] = {
        "pair_record_pair_id": None,
        "link": None,
        "aspect_idx": None,
        "mechanism_path": None,
        "found": False,
        "error": None,
    }
    rec = lookup_pair_record(pair_data_root, row)
    link = normalize_link_key((rec or {}).get("link") or row.get("link") or "")
    aspect_idx = (rec or {}).get("aspect_idx", row.get("aspect_idx"))
    doi = (rec or {}).get("doi") or row.get("doi")
    journal = row.get("journal") or (rec or {}).get("journal") or ""
    meta["pair_record_pair_id"] = (rec or {}).get("pair_id")
    meta["link"] = link
    meta["aspect_idx"] = aspect_idx

    try:
        aspect_idx_int = int(aspect_idx)
    except Exception:
        meta["error"] = f"invalid aspect_idx={aspect_idx}"
        return None, meta

    path = resolve_mechanism_path(
        mechanism_root,
        journal,
        doi,
        source_path=row.get("source_path") or (rec or {}).get("source_path"),
    )
    meta["mechanism_path"] = path
    if not path:
        meta["error"] = "mechanism file not found"
        return None, meta

    doc = load_mechanism_doc(path)
    if not doc:
        meta["error"] = "failed to load mechanism json"
        return None, meta

    content = doc.get("content") or {}
    link_block = None
    if link in content:
        link_block = content[link]
    else:
        for k, v in content.items():
            if normalize_link_key(k) == link or normalize_link_key(
                (v or {}).get("link", k) if isinstance(v, dict) else k
            ) == link:
                link_block = v
                break
    if not isinstance(link_block, dict):
        meta["error"] = f"link not found in mechanism: {link}"
        return None, meta

    aspects = link_block.get("aspects") or []
    if aspect_idx_int < 0 or aspect_idx_int >= len(aspects):
        meta["error"] = f"aspect_idx out of range: {aspect_idx_int}/{len(aspects)}"
        return None, meta

    mech = aspects[aspect_idx_int].get("mechanism")
    if not isinstance(mech, dict):
        meta["error"] = "aspect has no mechanism field"
        return None, meta

    meta["found"] = True
    return mech, meta


def get_evidence_text(ev: Dict[str, Any]) -> str:
    text = ev.get("statement")
    if text is None or not str(text).strip():
        text = ev.get("original_context", "")
    return str(text).strip()


def normalize_ws(text: str) -> str:
    return " ".join(str(text).strip().split())


def normalize_evidence_text(text: str) -> str:
    t = normalize_ws(text).lower()
    t = (
        t.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    return t


def truncate(text: str, n: int = 500) -> str:
    text = normalize_ws(text)
    if len(text) <= n:
        return text
    return text[:n] + " ..."


def parse_pair_text(pair_text: Optional[str], row: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    text = pair_text or ""
    out = {"LINK": "", "CAUSE": "", "EFFECT": ""}
    m = re.search(
        r"\[LINK\]\s*(.*?)\s*\[CAUSE\]\s*(.*?)\s*\[EFFECT\]\s*(.*)\s*$",
        text,
        flags=re.DOTALL,
    )
    if m:
        out["LINK"] = m.group(1).strip()
        out["CAUSE"] = m.group(2).strip()
        out["EFFECT"] = m.group(3).strip()
        return out
    m = re.search(
        r"\[CAUSE\]\s*(.*?)\s*\[EFFECT\]\s*(.*)\s*$",
        text,
        flags=re.DOTALL,
    )
    if m:
        out["CAUSE"] = m.group(1).strip()
        out["EFFECT"] = m.group(2).strip()
        if row:
            out["LINK"] = str(row.get("link") or "")
        return out
    if row:
        out["LINK"] = str(row.get("link") or "")
        out["CAUSE"] = str(row.get("cause_aspect") or "")
        out["EFFECT"] = str(row.get("effect_aspect") or "")
        if out["CAUSE"] or out["EFFECT"]:
            return out
    out["LINK"] = text
    return out


def pair_id_to_filename(pair_id: str) -> str:
    # Keep readable pair_id; only neutralize path separators.
    safe = str(pair_id).replace("/", "_").replace("\\", "_").replace("\0", "")
    return f"{safe}.json"


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_json_object(text: str) -> str:
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("No JSON object found in model output")
    return m.group(0)


def _clear_llm_rationales(text: str) -> str:
    text2 = re.sub(
        r'"llm_rationale"\s*:\s*"(?:\\.|[^"\\])*"',
        '"llm_rationale": ""',
        text,
        flags=re.DOTALL,
    )
    text2 = re.sub(
        r'"llm_rationale"\s*:\s*".*?"(?=\s*[,}])',
        '"llm_rationale": ""',
        text2,
        flags=re.DOTALL,
    )
    return text2


def _fix_invalid_json_escapes(text: str) -> str:
    out = []
    i = 0
    while i < len(text):
        if text[i] != "\\":
            out.append(text[i])
            i += 1
            continue
        if i + 1 >= len(text):
            out.append("\\\\")
            i += 1
            continue
        nxt = text[i + 1]
        if nxt in ['"', "\\", "/", "b", "f", "n", "r", "t"]:
            out.append("\\" + nxt)
            i += 2
            continue
        if nxt == "u" and re.match(r"u[0-9a-fA-F]{4}", text[i + 1 : i + 6]):
            out.append(text[i : i + 6])
            i += 6
            continue
        out.append("\\\\")
        i += 1
    return "".join(out)


def extract_json(text: str) -> Dict[str, Any]:
    text = _strip_code_fence(text)
    candidates = [text]
    try:
        candidates.append(_extract_json_object(text))
    except ValueError:
        pass

    tried = []
    for base in candidates:
        for transform in (
            lambda s: s,
            _clear_llm_rationales,
            lambda s: _fix_invalid_json_escapes(_clear_llm_rationales(s)),
            _fix_invalid_json_escapes,
        ):
            s = transform(base)
            if s in tried:
                continue
            tried.append(s)
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                continue
    raise ValueError("Failed to parse model JSON after rationale/escape repair")


def lexical_max_pos_match(
    cand_text: str,
    positives: List[Dict[str, Any]],
) -> Tuple[float, Optional[int], str, str]:
    """
    Returns (best_ratio, matched_pos_evidence_id, match_kind, matched_text).
    match_kind in {exact, norm, lex, none}
    """
    if not cand_text or not positives:
        return 0.0, None, "none", ""

    cand_ws = normalize_ws(cand_text)
    cand_norm = normalize_evidence_text(cand_text)

    best_ratio = 0.0
    best_id = None
    best_kind = "none"
    best_text = ""

    for p in positives:
        p_text = p["evidence_text"]
        p_ws = normalize_ws(p_text)
        p_norm = normalize_evidence_text(p_text)
        pid = p.get("evidence_id")

        if cand_ws and cand_ws == p_ws:
            return 1.0, pid, "exact", p_text
        if cand_norm and cand_norm == p_norm:
            return 1.0, pid, "norm", p_text

        if not cand_norm or not p_norm:
            continue
        ratio = SequenceMatcher(None, cand_norm, p_norm).ratio()
        if ratio > best_ratio:
            best_ratio, best_id, best_kind, best_text = ratio, pid, "lex", p_text

    return best_ratio, best_id, best_kind, best_text


def apply_auto_rules_lexical(
    cand: Dict[str, Any],
    target_doi: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Strategies 1–3: same DOI + exact / norm / lex>=0.99."""
    if not same_doi(cand.get("source_doi"), target_doi):
        return None

    kind = cand.get("match_kind")
    score = float(cand.get("max_pos_similarity") or 0.0)

    if kind == "exact":
        return {
            "final_label": "supports",
            "label_source": "auto_same_doi_exact",
            "llm_label": None,
            "llm_rationale": None,
            "auto_reason": "same_doi and whitespace-normalized exact text match to a positive",
        }
    if kind == "norm":
        return {
            "final_label": "supports",
            "label_source": "auto_same_doi_norm",
            "llm_label": None,
            "llm_rationale": None,
            "auto_reason": "same_doi and normalized text match to a positive",
        }
    if kind == "lex" and score >= AUTO_LEX_THRESHOLD:
        return {
            "final_label": "supports",
            "label_source": "auto_same_doi_lex099",
            "llm_label": None,
            "llm_rationale": None,
            "auto_reason": (
                f"same_doi and difflib_ratio={score:.6f}>={AUTO_LEX_THRESHOLD} vs a positive"
            ),
        }
    # same DOI but score was computed as exact/norm already handled;
    # if ratio from lex path somehow >= threshold with kind none — ignore
    if score >= AUTO_LEX_THRESHOLD and same_doi(cand.get("source_doi"), target_doi):
        # exact/norm set kind; if SequenceMatcher hit 1.0 without string equality edge cases
        return {
            "final_label": "supports",
            "label_source": "auto_same_doi_lex099",
            "llm_label": None,
            "llm_rationale": None,
            "auto_reason": (
                f"same_doi and difflib_ratio={score:.6f}>={AUTO_LEX_THRESHOLD} vs a positive"
            ),
        }
    return None


def build_user_prompt(
    row: Dict[str, Any],
    target_ms: str,
    reference_positives: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    verified_target_mechanism: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    slim_cands = []
    for c in candidates:
        slim_cands.append(
            {
                "evidence_id": c["evidence_id"],
                "evidence_text": c["evidence_text"],
                "source_pair_id": c.get("source_pair_id"),
                "source_material_system": c.get("source_material_system"),
                "source_doi": c.get("source_doi"),
                "max_pos_similarity": c.get("max_pos_similarity"),
                "matched_positive_evidence_id": c.get("matched_positive_evidence_id"),
                "matched_positive_text_short": c.get("matched_positive_text_short"),
            }
        )
    return {
        "stratum": "LLM",
        "pair_text": parse_pair_text(row.get("pair_text"), row),
        "target_material_system": target_ms,
        "verified_target_mechanism": verified_target_mechanism,
        "reference_positives": [
            {"evidence_id": p["evidence_id"], "evidence_text": p["evidence_text"]}
            for p in reference_positives
        ],
        "candidates_to_label": slim_cands,
    }


def call_llm_batch(
    client: OpenAI,
    model: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    dry_run: bool,
) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    if dry_run:
        return "[dry_run: no API call]", {"stratum": "LLM", "labels": []}, None
    last_err = None
    for _ in range(2):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                extra_body={
                    "top_k": 20,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            raw = resp.choices[0].message.content
            parsed = extract_json(raw)
            return raw, parsed, None
        except Exception as e:
            last_err = str(e)
            continue
    return None, None, last_err


def annotate_one_query(
    row_idx: int,
    row: Dict[str, Any],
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
    verified_mech, mech_meta = extract_verified_target_mechanism(
        row, pair_data_root=pair_data_root, mechanism_root=mechanism_root
    )

    positives = []
    for ev in row.get("evidences", []):
        if not bool(ev.get("label", False)):
            continue
        positives.append(
            {
                "evidence_id": ev.get("evidence_id"),
                "evidence_text": get_evidence_text(ev),
                "source_pair_id": ev.get("retrieved_pair_id") or row["pair_id"],
                "source_material_system": target_ms,
            }
        )

    candidates: List[Dict[str, Any]] = []
    for ev_idx, ev in enumerate(row.get("evidences", [])):
        if bool(ev.get("label", False)):
            continue
        ev_text = get_evidence_text(ev)
        source_doi = ev.get("retrieved_doi")
        score, matched_id, kind, matched_text = lexical_max_pos_match(ev_text, positives)
        candidates.append(
            {
                "evidence_id": ev.get("evidence_id", ev_idx),
                "evidence_text": ev_text,
                "source_pair_id": ev.get("retrieved_pair_id"),
                "source_doi": source_doi,
                "source_material_system": lookup_material(mat_map, source_doi),
                "origin_label": False,
                "max_pos_similarity": float(score),
                "match_kind": kind,
                "matched_positive_evidence_id": matched_id,
                "matched_positive_text_short": truncate(matched_text, 300) if matched_text else None,
                "retrieved_rank": ev.get("retrieved_rank"),
                "retrieved_link": ev.get("retrieved_link"),
            }
        )

    auto_items: List[Dict[str, Any]] = []
    llm_pool: List[Dict[str, Any]] = []
    auto_rule_counts = Counter()
    for c in candidates:
        auto = apply_auto_rules_lexical(c, target_doi)
        if auto is not None:
            item = dict(c)
            item.update(auto)
            auto_items.append(item)
            auto_rule_counts[auto["label_source"]] += 1
        else:
            llm_pool.append(c)

    # Sort LLM pool by lexical score desc (still helpful for batching/debug)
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
        parsed = bio.get("parsed_output") or {}
        merged_labels.extend(parsed.get("labels") or [])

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
            "similarity_range": "same_doi + exact|norm|difflib>=0.99",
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
            "similarity_range": "remainder_after_lexical_prefilter",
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
        "target_pair_id": row.get("pair_id"),
        "target_pair_text": row.get("pair_text"),
        "target_material_system": target_ms,
        "target_doi": target_doi,
        "verified_target_mechanism": verified_mech,
        "verified_target_mechanism_meta": mech_meta,
        "n_reference_positives": len(positives),
        "n_tentative_negatives": len(candidates),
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
    p.add_argument("--train_path", default=DEFAULT_TRAIN_PATH)
    p.add_argument("--output_file_root", default="data/rebuilded_matmech")
    p.add_argument("--pair_data_root", default=DEFAULT_PAIR_DATA_ROOT)
    p.add_argument("--mechanism_root", default=DEFAULT_MECHANISM_ROOT)
    p.add_argument("--guideline_path", default=DEFAULT_GUIDELINE)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--row_idx", type=int, default=None, help="Single query index")
    p.add_argument("--all", action="store_true", help="Annotate all queries")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--refill_missing",
        action="store_true",
        help="Re-run per_query files with llm_missing>0, then rebuild aggregates",
    )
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
    p.add_argument("--model", default="qwen3.8-27b-fp8")
    p.add_argument("--no_model_subdir", action="store_true")
    p.add_argument("--batch_size", type=int, default=30)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def model_run_tag(model: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", model.strip()) or "model"


def list_missing_pair_files(per_query_dir: str) -> List[str]:
    missing = []
    if not os.path.isdir(per_query_dir):
        return missing
    for fn in sorted(os.listdir(per_query_dir)):
        if not fn.endswith(".json"):
            continue
        path = os.path.join(per_query_dir, fn)
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            missing.append(fn)
            continue
        src = d.get("label_source_counts") or {}
        if int(src.get("llm_missing", 0) or 0) > 0 or int(src.get("dry_run", 0) or 0) > 0:
            missing.append(fn)
            continue
        n_null = sum(
            1
            for x in d.get("all_annotations", [])
            if x.get("final_label") is None
            and x.get("label_source") in ("llm_missing", "dry_run")
        )
        if n_null > 0:
            missing.append(fn)
    return missing


def rebuild_aggregates_from_per_query(out_dir: str, per_query_dir: str, model: str, batch_size: int):
    ann_path = os.path.join(out_dir, "all_annotations.jsonl")
    global_src = Counter()
    global_lab = Counter()
    n_files = 0
    with open(ann_path, "w", encoding="utf-8") as ann_f:
        for fn in tqdm(sorted(os.listdir(per_query_dir)), desc="Rebuild aggregates", unit="file"):
            if not fn.endswith(".json"):
                continue
            path = os.path.join(per_query_dir, fn)
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            n_files += 1
            global_src.update(d.get("label_source_counts") or {})
            global_lab.update(d.get("final_label_counts") or {})
            row_idx = d.get("row_idx")
            pair_id = d.get("target_pair_id")
            for item in d.get("all_annotations") or []:
                rec = {
                    "row_idx": row_idx,
                    "pair_id": pair_id,
                    "evidence_id": item.get("evidence_id"),
                    "final_label": item.get("final_label"),
                    "label_source": item.get("label_source"),
                    "max_pos_similarity": item.get("max_pos_similarity"),
                    "source_pair_id": item.get("source_pair_id"),
                    "source_doi": item.get("source_doi"),
                    "llm_rationale": item.get("llm_rationale"),
                }
                ann_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "n_queries_planned": n_files,
        "n_done": n_files,
        "n_skipped_resume": 0,
        "n_failed": 0,
        "label_source_counts": dict(global_src),
        "final_label_counts": dict(global_lab),
        "per_query_dir": per_query_dir,
        "all_annotations": ann_path,
        "batch_size": batch_size,
        "model": model,
        "rebuilt_from_per_query": True,
    }
    summary_path = os.path.join(out_dir, "full_run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def print_query_label_breakdown(result: Dict[str, Any]) -> None:
    """Print how many supports came from prefilter vs LLM."""
    src = result.get("label_source_counts") or {}
    auto_keys = [k for k in src if str(k).startswith("auto_")]
    n_auto = sum(int(src[k]) for k in auto_keys)
    n_llm_supports = int(result.get("n_llm_supports") or 0)
    n_llm_sent = int(result.get("n_sent_to_llm") or 0)
    final = result.get("final_label_counts") or {}

    print("=" * 72)
    print(f"pair_id: {result.get('target_pair_id')}")
    print(f"row_idx: {result.get('row_idx')}")
    print(f"tentative_negatives: {result.get('n_tentative_negatives')}")
    print(f"reference_positives: {result.get('n_reference_positives')}")
    print("-" * 72)
    print(f"[auto prefilter → supports] {n_auto}")
    for k in sorted(auto_keys):
        print(f"    {k}: {src[k]}")
    print(f"[LLM → supports] {n_llm_supports}  (sent_to_llm={n_llm_sent})")
    print(f"[total supports] {n_auto + n_llm_supports}")
    print(f"label_source_counts: {src}")
    print(f"final_label_counts: {final}")
    print("=" * 72)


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
    per_query_dir = os.path.join(args.out_dir, "per_query")
    os.makedirs(per_query_dir, exist_ok=True)
    print(f"Output dir (isolated by model): {args.out_dir}")

    print(f"Loading guideline: {args.guideline_path}")
    system_prompt = load_guideline(args.guideline_path)

    print(f"Loading train set: {args.train_path}")
    rows = load_jsonl(args.train_path)
    print(f"Loaded queries: {len(rows)}")

    print(f"Loading material map: {args.output_file_root}")
    mat_map = load_material_map(args.output_file_root)
    print(f"Material map size: {len(mat_map)}")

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

        try:
            for row_idx in tqdm(indices, desc="Queries", unit="query"):
                pair_id = rows[row_idx]["pair_id"]
                out_json = os.path.join(per_query_dir, pair_id_to_filename(pair_id))
                if args.resume and (not args.refill_missing) and os.path.isfile(out_json):
                    n_skip += 1
                    continue
                try:
                    result = annotate_one_query(
                        row_idx=row_idx,
                        row=rows[row_idx],
                        mat_map=mat_map,
                        system_prompt=system_prompt,
                        client=client,
                        model=args.model,
                        batch_size=args.batch_size,
                        dry_run=args.dry_run,
                        save_full_io=args.save_full_io,
                        pair_data_root=args.pair_data_root,
                        mechanism_root=args.mechanism_root,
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
                            rec = {
                                "row_idx": row_idx,
                                "pair_id": result["target_pair_id"],
                                "evidence_id": item.get("evidence_id"),
                                "final_label": item.get("final_label"),
                                "label_source": item.get("label_source"),
                                "max_pos_similarity": item.get("max_pos_similarity"),
                                "source_pair_id": item.get("source_pair_id"),
                                "source_doi": item.get("source_doi"),
                                "llm_rationale": item.get("llm_rationale"),
                            }
                            ann_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ann_f.flush()

                global_src.update(result["label_source_counts"])
                global_lab.update(result["final_label_counts"])
                n_auto_total += int(result.get("n_auto_supports") or 0)
                n_llm_supports_total += int(result.get("n_llm_supports") or 0)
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
            "label_source_counts": dict(global_src),
            "final_label_counts": dict(global_lab),
            "per_query_dir": per_query_dir,
            "all_annotations": ann_path,
            "batch_size": args.batch_size,
            "model": args.model,
        }
        with open(os.path.join(args.out_dir, "full_run_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    # single query
    row_idx = int(args.row_idx)
    result = annotate_one_query(
        row_idx=row_idx,
        row=rows[row_idx],
        mat_map=mat_map,
        system_prompt=system_prompt,
        client=client,
        model=args.model,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
        save_full_io=bool(args.save_full_io or (not args.all)),
        pair_data_root=args.pair_data_root,
        mechanism_root=args.mechanism_root,
    )

    print("verified_target_mechanism_meta:", result.get("verified_target_mechanism_meta"))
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
