"""BM25 retrieval on the 2,000-query test set, without embeddings.

Two methods, same queries, same known positives:

1. relation: BM25 over all causal relations, then fill evidences from each
   hit the same way step_5_build_dataset.py does, until 200 evidences.
2. evidence: BM25 over the full evidence library, take the top 200 texts.

Stages, all writing under data/pipeline_output/retrieval/step8_bm25_retrieval:

    prepare              relations.jsonl + evidences.jsonl
    index                SQLite FTS5 BM25 indexes
    retrieve-relations   relation_top200.jsonl, per-query latency
    retrieve-evidences   evidence_top200.jsonl, per-query latency
    eval                 Recall@50/@100/@200 against the known positive union

Corpora come from data/matmech.db (relations.evidence), not the paper JSON
files. That table is the current relation pool minus 441 relations.

BM25 is SQLite FTS5 bm25() (Okapi, k1=1.2, b=0.75). Query text is the test
pair_text. Relation documents use "[CAUSE] ...[EFFECT] ...". Evidence
documents are the statement stored on each evidence item.

Gold is the union of label=True evidences in the step7 revision test set and
the step8 instruction-retrieval final set. Identity is
(retrieved_pair_id, type, whitespace-normalized text).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

DEFAULT_OUT = _REPO / "data/pipeline_output/retrieval/step8_bm25_retrieval"
DEFAULT_DB = _REPO / "data/matmech.db"
DEFAULT_QUERIES = (
    _REPO / "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
)
DEFAULT_GOLD = [
    DEFAULT_QUERIES,
    _REPO
    / "data/pipeline_output/retrieval/step8_retrieval_baseline_instruct/final/test_top200.jsonl",
]
TOP_K = 200
RECALL_KS = (50, 100, 200)
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def norm_text(text) -> str:
    return " ".join(str(text or "").split())


def evidence_text(item: dict) -> str:
    statement = item.get("statement")
    if statement is not None and str(statement).strip():
        return str(statement)
    return str(item.get("original_context") or "")


def evidence_key(pair_id: str, evidence_type: str, text: str):
    return (pair_id or "", (evidence_type or "").lower(), norm_text(text))


def relation_doc_text(cause: str, effect: str) -> str:
    return f"[CAUSE] {cause}[EFFECT] {effect}"


def fts_query(text: str) -> str:
    seen = []
    used = set()
    for token in _TOKEN_RE.findall(str(text).lower()):
        if token in used:
            continue
        used.add(token)
        seen.append(token.replace('"', ""))
    if not seen:
        return ""
    return " OR ".join(f'"{token}"' for token in seen)


def percentile(values, p: float):
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def latency_summary(rows_ms, warmup: int = 20):
    """Single-query latency after the index is already open. median_ms is the typical call."""
    if not rows_ms:
        return {"n": 0}
    out = {
        "n": len(rows_ms),
        "mean_ms": sum(rows_ms) / len(rows_ms),
        "median_ms": percentile(rows_ms, 0.50),
        "p95_ms": percentile(rows_ms, 0.95),
        "min_ms": min(rows_ms),
        "max_ms": max(rows_ms),
    }
    if len(rows_ms) > warmup:
        rest = rows_ms[warmup:]
        out["mean_ms_after_warmup"] = sum(rest) / len(rest)
        out["median_ms_after_warmup"] = percentile(rest, 0.50)
    return out


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_summary(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_summary(path: Path, summary: dict) -> None:
    write_json(path, summary)


def load_stored_evidences(raw) -> list[dict]:
    try:
        items = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    return [
        item
        for item in items
        if isinstance(item, dict) and norm_text(item.get("text"))
    ]


def parse_db_evidences(raw) -> list[dict]:
    """primary then secondary, each group ordered by the stored index."""
    try:
        items = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    grouped = {"primary": [], "secondary": []}
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("statement") or "")
        if not norm_text(text):
            continue
        evidence_type = (item.get("type") or "primary").lower()
        if evidence_type not in grouped:
            evidence_type = "secondary"
        grouped[evidence_type].append((item.get("index") or 0, text))
    merged = []
    for evidence_type in ("primary", "secondary"):
        for _, text in sorted(grouped[evidence_type], key=lambda x: x[0]):
            merged.append({"type": evidence_type, "text": text})
    return merged


def cmd_prepare(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    relations_path = out_dir / "relations.jsonl"
    evidences_path = out_dir / "evidences.jsonl"
    if relations_path.is_file() and evidences_path.is_file() and not args.rebuild:
        print(f"[SKIP] corpora exist: {relations_path} , {evidences_path}")
        print("       pass --rebuild to rewrite them")
        return

    db_path = Path(args.db)
    if not db_path.is_file():
        raise SystemExit(f"missing matmech db: {db_path}")

    n_relations = 0
    n_evidences = 0
    n_skipped = 0
    seen_pairs = set()
    t0 = time.perf_counter()
    relations_tmp = relations_path.with_suffix(".jsonl.tmp")
    evidences_tmp = evidences_path.with_suffix(".jsonl.tmp")
    src = _connect(db_path, readonly=True)
    query = """
        SELECT r.pair_id, r.doi, IFNULL(p.journal, ''), r.link, r.aspect_index,
               r.cause_origin_text, r.effect_origin_text, r.evidence
        FROM relations AS r
        LEFT JOIN papers AS p ON p.doi = r.doi
    """

    with relations_tmp.open("w", encoding="utf-8") as rel_out, evidences_tmp.open(
        "w", encoding="utf-8"
    ) as ev_out:
        for row in src.execute(query):
            pair_id, doi, journal, link, aspect_idx, cause_raw, effect_raw, evidence_raw = row
            if not pair_id or pair_id in seen_pairs:
                continue
            cause = norm_text(cause_raw)
            effect = norm_text(effect_raw)
            doc_text = relation_doc_text(cause, effect) if cause and effect else ""
            if not norm_text(doc_text):
                n_skipped += 1
                continue
            seen_pairs.add(pair_id)
            evidences = parse_db_evidences(evidence_raw)
            record = {
                "pair_id": pair_id,
                "doi": doi or "",
                "journal": journal or "",
                "source_path": "",
                "link": link or "",
                "aspect_idx": int(aspect_idx or 0),
                "cause_aspect": cause,
                "effect_aspect": effect,
                "pair_text": doc_text,
                "evidence_json": json.dumps(evidences, ensure_ascii=False),
            }
            rel_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_relations += 1
            for ev in evidences:
                ev_out.write(
                    json.dumps(
                        {
                            "pair_id": pair_id,
                            "doi": doi or "",
                            "journal": journal or "",
                            "source_path": "",
                            "link": link or "",
                            "aspect_idx": int(aspect_idx or 0),
                            "type": ev["type"],
                            "text": ev["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_evidences += 1
            if n_relations % 50000 == 0:
                print(
                    f"[prepare] relations={n_relations} evidences={n_evidences}",
                    flush=True,
                )
    src.close()

    os.replace(relations_tmp, relations_path)
    os.replace(evidences_tmp, evidences_path)
    elapsed = time.perf_counter() - t0
    stats = {
        "source": str(db_path),
        "n_relations": n_relations,
        "n_evidences": n_evidences,
        "n_skipped_empty_relation": n_skipped,
        "prepare_sec": elapsed,
    }
    summary = load_summary(out_dir / "summary.json")
    summary["prepare"] = stats
    save_summary(out_dir / "summary.json", summary)
    print(
        f"[prepare] relations={n_relations} evidences={n_evidences} "
        f"skipped={n_skipped} sec={elapsed:.1f}"
    )


def _connect(db_path: Path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    else:
        con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    return con


def _build_fts(jsonl_path: Path, db_path: Path, table: str, text_col: str, columns: list[str]) -> int:
    if db_path.exists():
        db_path.unlink()
    con = _connect(db_path)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=MEMORY")
    col_sql = ", ".join([text_col] + [f"{col} UNINDEXED" for col in columns])
    con.execute(
        f"CREATE VIRTUAL TABLE {table} USING fts5({col_sql}, tokenize='unicode61 remove_diacritics 2')"
    )
    placeholders = ", ".join(["?"] * (1 + len(columns)))
    insert_sql = f"INSERT INTO {table}({text_col}, {', '.join(columns)}) VALUES ({placeholders})"
    batch = []
    n = 0
    t0 = time.perf_counter()
    for row in read_jsonl(jsonl_path):
        text = row.get(text_col) or ""
        if not norm_text(text):
            continue
        batch.append(tuple([text] + [row.get(col) for col in columns]))
        if len(batch) >= 5000:
            con.executemany(insert_sql, batch)
            n += len(batch)
            batch.clear()
            if n % 100000 == 0:
                print(f"[index] {table} rows={n}", flush=True)
    if batch:
        con.executemany(insert_sql, batch)
        n += len(batch)
    con.commit()
    con.execute(f"INSERT INTO {table}({table}) VALUES('optimize')")
    con.commit()
    con.close()
    print(f"[index] {table} rows={n} sec={time.perf_counter() - t0:.1f} db={db_path}")
    return n


def cmd_index(args) -> None:
    out_dir = Path(args.out_dir)
    relations = out_dir / "relations.jsonl"
    evidences = out_dir / "evidences.jsonl"
    if not relations.is_file() or not evidences.is_file():
        raise SystemExit(f"missing corpora under {out_dir}; run prepare first")
    rel_db = out_dir / "relations.db"
    ev_db = out_dir / "evidences.db"
    if rel_db.is_file() and ev_db.is_file() and not args.rebuild:
        print(f"[SKIP] indexes exist: {rel_db} , {ev_db}")
        return
    n_rel = _build_fts(
        relations,
        rel_db,
        "relations",
        "pair_text",
        [
            "pair_id",
            "doi",
            "journal",
            "source_path",
            "link",
            "aspect_idx",
            "cause_aspect",
            "effect_aspect",
            "evidence_json",
        ],
    )
    n_ev = _build_fts(
        evidences,
        ev_db,
        "evidences",
        "text",
        ["pair_id", "doi", "journal", "source_path", "link", "aspect_idx", "type"],
    )
    summary = load_summary(out_dir / "summary.json")
    summary["index"] = {"n_relations": n_rel, "n_evidences": n_ev}
    save_summary(out_dir / "summary.json", summary)


def search_relations(con: sqlite3.Connection, query: str, limit: int):
    match = fts_query(query)
    if not match:
        return []
    return con.execute(
        """
        SELECT pair_id, doi, journal, source_path, link, aspect_idx,
               cause_aspect, effect_aspect, evidence_json, bm25(relations) AS score
        FROM relations
        WHERE relations MATCH ?
        ORDER BY score
        LIMIT ?
        """,
        (match, limit),
    ).fetchall()


def search_evidences(con: sqlite3.Connection, query: str, limit: int):
    match = fts_query(query)
    if not match:
        return []
    return con.execute(
        """
        SELECT pair_id, doi, journal, source_path, link, aspect_idx, type, text,
               bm25(evidences) AS score
        FROM evidences
        WHERE evidences MATCH ?
        ORDER BY score
        LIMIT ?
        """,
        (match, limit),
    ).fetchall()


def fill_relation_evidences(hits, top_k: int, cache: dict):
    evidences = []
    seen = set()
    n_relations = 0
    for rel_rank, hit in enumerate(hits, start=1):
        if len(evidences) >= top_k:
            break
        n_relations += 1
        link = hit["link"] or ""
        aspect_idx = int(hit["aspect_idx"] or 0)
        pair_id = hit["pair_id"]
        if pair_id not in cache:
            cache[pair_id] = load_stored_evidences(hit["evidence_json"])
        score = -float(hit["score"])
        for ev in cache[pair_id]:
            key = evidence_key(hit["pair_id"], ev["type"], ev["text"])
            if key in seen:
                continue
            seen.add(key)
            record = {
                "key": key,
                "rank": len(evidences) + 1,
                "retrieved_rank": rel_rank,
                "retrieved_score": score,
                "retrieved_pair_id": hit["pair_id"],
                "doi": hit["doi"],
                "link": link,
                "aspect_idx": aspect_idx,
                "type": ev["type"],
                "statement": ev["text"] if ev["type"] == "primary" else "",
                "original_context": ev["text"] if ev["type"] == "secondary" else "",
            }
            evidences.append(record)
            if len(evidences) >= top_k:
                break
    return evidences, n_relations


def output_evidence(record: dict) -> dict:
    item = dict(record)
    item.pop("key", None)
    return item


def iter_queries(path: Path):
    for row in read_jsonl(path):
        pair_id = row.get("pair_id") or ""
        pair_text = row.get("pair_text") or ""
        if pair_id and norm_text(pair_text):
            yield pair_id, pair_text


def cmd_retrieve_relations(args) -> None:
    out_dir = Path(args.out_dir)
    db_path = out_dir / "relations.db"
    if not db_path.is_file():
        raise SystemExit(f"missing {db_path}; run index first")
    out_path = out_dir / "relation_top200.jsonl"
    con = _connect(db_path, readonly=True)
    cache = {}
    latencies = []
    search_latencies = []
    fill_latencies = []
    n = 0
    t_all = time.perf_counter()
    with out_path.open("w", encoding="utf-8") as fout:
        for pair_id, pair_text in iter_queries(Path(args.queries)):
            t0 = time.perf_counter()
            hits = search_relations(con, pair_text, args.relation_pool)
            t1 = time.perf_counter()
            evidences, n_relations = fill_relation_evidences(hits, args.top_k, cache)
            t2 = time.perf_counter()
            search_ms = (t1 - t0) * 1000
            fill_ms = (t2 - t1) * 1000
            total_ms = (t2 - t0) * 1000
            latencies.append(total_ms)
            search_latencies.append(search_ms)
            fill_latencies.append(fill_ms)
            fout.write(
                json.dumps(
                    {
                        "pair_id": pair_id,
                        "pair_text": pair_text,
                        "method": "bm25_relation_then_fill",
                        "latency_ms": total_ms,
                        "search_ms": search_ms,
                        "fill_ms": fill_ms,
                        "n_relations_used": n_relations,
                        "evidences": [output_evidence(ev) for ev in evidences],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            n += 1
            if n % 100 == 0:
                print(f"[retrieve-relations] {n} median_ms={percentile(latencies, 0.5):.2f}", flush=True)
    con.close()
    stats = {
        "n_queries": n,
        "top_k": args.top_k,
        "relation_pool": args.relation_pool,
        "wall_sec": time.perf_counter() - t_all,
        "latency_ms": latency_summary(latencies),
        "search_ms": latency_summary(search_latencies),
        "fill_ms": latency_summary(fill_latencies),
        "output": str(out_path),
    }
    summary = load_summary(out_dir / "summary.json")
    summary["relation_retrieval"] = stats
    save_summary(out_dir / "summary.json", summary)
    lat = stats["latency_ms"]
    print(
        f"[retrieve-relations] n={n} "
        f"latency median={lat.get('median_ms'):.2f} ms "
        f"mean={lat.get('mean_ms'):.2f} ms p95={lat.get('p95_ms'):.2f} ms"
    )


def cmd_retrieve_evidences(args) -> None:
    out_dir = Path(args.out_dir)
    db_path = out_dir / "evidences.db"
    if not db_path.is_file():
        raise SystemExit(f"missing {db_path}; run index first")
    out_path = out_dir / "evidence_top200.jsonl"
    con = _connect(db_path, readonly=True)
    latencies = []
    n = 0
    t_all = time.perf_counter()
    fetch_limit = max(args.top_k * 2, args.top_k)
    with out_path.open("w", encoding="utf-8") as fout:
        for pair_id, pair_text in iter_queries(Path(args.queries)):
            t0 = time.perf_counter()
            hits = search_evidences(con, pair_text, fetch_limit)
            chosen = []
            seen = set()
            for hit in hits:
                text = hit["text"] or ""
                key = evidence_key(hit["pair_id"], hit["type"], text)
                if key in seen or not key[2]:
                    continue
                seen.add(key)
                evidence_type = (hit["type"] or "").lower()
                chosen.append(
                    {
                        "rank": len(chosen) + 1,
                        "retrieved_rank": len(chosen) + 1,
                        "retrieved_score": -float(hit["score"]),
                        "retrieved_pair_id": hit["pair_id"],
                        "doi": hit["doi"],
                        "link": hit["link"],
                        "aspect_idx": hit["aspect_idx"],
                        "type": evidence_type,
                        "statement": text if evidence_type == "primary" else "",
                        "original_context": text if evidence_type == "secondary" else "",
                    }
                )
                if len(chosen) >= args.top_k:
                    break
            total_ms = (time.perf_counter() - t0) * 1000
            latencies.append(total_ms)
            fout.write(
                json.dumps(
                    {
                        "pair_id": pair_id,
                        "pair_text": pair_text,
                        "method": "bm25_evidence",
                        "latency_ms": total_ms,
                        "search_ms": total_ms,
                        "evidences": chosen,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            n += 1
            if n % 100 == 0:
                print(f"[retrieve-evidences] {n} median_ms={percentile(latencies, 0.5):.2f}", flush=True)
    con.close()
    stats = {
        "n_queries": n,
        "top_k": args.top_k,
        "wall_sec": time.perf_counter() - t_all,
        "latency_ms": latency_summary(latencies),
        "output": str(out_path),
    }
    summary = load_summary(out_dir / "summary.json")
    summary["evidence_retrieval"] = stats
    save_summary(out_dir / "summary.json", summary)
    lat = stats["latency_ms"]
    print(
        f"[retrieve-evidences] n={n} "
        f"latency median={lat.get('median_ms'):.2f} ms "
        f"mean={lat.get('mean_ms'):.2f} ms p95={lat.get('p95_ms'):.2f} ms"
    )


def load_gold(paths: list[str]):
    gold = defaultdict(set)
    used = []
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            print(f"[WARN] gold file missing, skipped: {path}")
            continue
        used.append(str(path))
        for row in read_jsonl(path):
            pair_id = row.get("pair_id") or ""
            for ev in row.get("evidences") or []:
                if ev.get("label") is not True:
                    continue
                text = evidence_text(ev)
                key = evidence_key(ev.get("retrieved_pair_id") or "", ev.get("type") or "", text)
                if key[0] and key[2]:
                    gold[pair_id].add(key)
    return gold, used


def ranked_keys(evidences):
    keys = []
    for ev in evidences:
        text = evidence_text(ev)
        keys.append(evidence_key(ev.get("retrieved_pair_id") or "", ev.get("type") or "", text))
    return keys


def recall_block(retrieved_by_query: dict, gold, ks):
    n_pos = 0
    hits = {k: 0 for k in ks}
    macro = {k: [] for k in ks}
    n_queries_with_gold = 0
    for pair_id, gold_set in gold.items():
        if not gold_set:
            continue
        n_queries_with_gold += 1
        n_pos += len(gold_set)
        ranked = retrieved_by_query.get(pair_id) or []
        for k in ks:
            top = set(ranked[:k])
            hit = sum(1 for item in gold_set if item in top)
            hits[k] += hit
            macro[k].append(hit / len(gold_set))
    out = {
        "n_queries_with_gold": n_queries_with_gold,
        "n_positive": n_pos,
    }
    for k in ks:
        out[f"recall_micro@{k}"] = (hits[k] / n_pos) if n_pos else None
        out[f"recall_macro@{k}"] = (sum(macro[k]) / len(macro[k])) if macro[k] else None
        out[f"n_hit@{k}"] = hits[k]
    return out


def cmd_eval(args) -> None:
    out_dir = Path(args.out_dir)
    gold, used = load_gold(args.gold)
    n_gold = sum(len(v) for v in gold.values())
    methods = {
        "relation": out_dir / "relation_top200.jsonl",
        "evidence": out_dir / "evidence_top200.jsonl",
    }
    summary = load_summary(out_dir / "summary.json")
    summary["gold"] = {
        "definition": (
            "union of label=True evidences in the listed files; "
            "identity is (retrieved_pair_id, type, whitespace-normalized statement or original_context)"
        ),
        "files": used,
        "n_queries": len(gold),
        "n_positive": n_gold,
    }
    for name, path in methods.items():
        if not path.is_file():
            print(f"[WARN] missing retrieval file: {path}")
            continue
        retrieved = {}
        latencies = []
        search_ms = []
        fill_ms = []
        for row in read_jsonl(path):
            retrieved[row.get("pair_id") or ""] = ranked_keys(row.get("evidences") or [])
            if row.get("latency_ms") is not None:
                latencies.append(float(row["latency_ms"]))
            if row.get("search_ms") is not None:
                search_ms.append(float(row["search_ms"]))
            if row.get("fill_ms") is not None:
                fill_ms.append(float(row["fill_ms"]))
        block = recall_block(retrieved, gold, args.ks)
        block["latency_ms"] = latency_summary(latencies)
        block["search_ms"] = latency_summary(search_ms)
        if fill_ms:
            block["fill_ms"] = latency_summary(fill_ms)
        block["file"] = str(path)
        summary[f"recall_{name}"] = block
        lat = block["latency_ms"]
        print(
            f"[eval] {name} positives={block['n_positive']} "
            + " ".join(
                f"R@{k}={block[f'recall_micro@{k}']:.4f}/{block[f'recall_macro@{k}']:.4f}"
                for k in args.ks
            )
            + f" latency median={lat.get('median_ms'):.2f} ms mean={lat.get('mean_ms'):.2f} ms"
        )
    save_summary(out_dir / "summary.json", summary)
    print(f"[eval] wrote {out_dir / 'summary.json'}")


def cmd_run(args) -> None:
    cmd_prepare(args)
    cmd_index(args)
    cmd_retrieve_relations(args)
    cmd_retrieve_evidences(args)
    cmd_eval(args)


def build_parser():
    parser = argparse.ArgumentParser(description="BM25 relation-fill vs direct evidence retrieval")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="export relations and evidences from matmech.db")
    prep.add_argument("--out-dir", default=str(DEFAULT_OUT))
    prep.add_argument("--db", default=str(DEFAULT_DB))
    prep.add_argument("--rebuild", action="store_true")
    prep.set_defaults(func=cmd_prepare)

    index = sub.add_parser("index", help="build FTS5 BM25 indexes")
    index.add_argument("--out-dir", default=str(DEFAULT_OUT))
    index.add_argument("--rebuild", action="store_true")
    index.set_defaults(func=cmd_index)

    rel = sub.add_parser("retrieve-relations", help="BM25 relations, then fill top-k evidences")
    rel.add_argument("--out-dir", default=str(DEFAULT_OUT))
    rel.add_argument("--queries", default=str(DEFAULT_QUERIES))
    rel.add_argument("--top-k", type=int, default=TOP_K)
    rel.add_argument("--relation-pool", type=int, default=200, help="relations fetched before filling")
    rel.set_defaults(func=cmd_retrieve_relations)

    ev = sub.add_parser("retrieve-evidences", help="BM25 evidences, top-k")
    ev.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ev.add_argument("--queries", default=str(DEFAULT_QUERIES))
    ev.add_argument("--top-k", type=int, default=TOP_K)
    ev.set_defaults(func=cmd_retrieve_evidences)

    evl = sub.add_parser("eval", help="Recall@K and latency against known positives")
    evl.add_argument("--out-dir", default=str(DEFAULT_OUT))
    evl.add_argument("--gold", nargs="+", default=[str(p) for p in DEFAULT_GOLD])
    evl.add_argument("--ks", type=int, nargs="+", default=list(RECALL_KS))
    evl.set_defaults(func=cmd_eval)

    run = sub.add_parser("run", help="prepare, index, both retrievals, and eval")
    run.add_argument("--out-dir", default=str(DEFAULT_OUT))
    run.add_argument("--db", default=str(DEFAULT_DB))
    run.add_argument("--queries", default=str(DEFAULT_QUERIES))
    run.add_argument("--gold", nargs="+", default=[str(p) for p in DEFAULT_GOLD])
    run.add_argument("--top-k", type=int, default=TOP_K)
    run.add_argument("--relation-pool", type=int, default=200)
    run.add_argument("--ks", type=int, nargs="+", default=list(RECALL_KS))
    run.add_argument("--rebuild", action="store_true")
    run.set_defaults(func=cmd_run)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
