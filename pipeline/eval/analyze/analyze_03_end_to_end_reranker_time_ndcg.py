#!/usr/bin/env python3
"""Build reranker time vs nDCG@20 table (broken-axis figure input).

- Performance: data/analysis/03_end_to_end_reranker_time_ndcg/revised_baselines_and_mech_ranker.csv
- Baseline times: last tqdm rate in log/revision/baseline/*.log (s/query)
- Mech-Ranker times: [rank-eval] wall seconds / n_queries from hardneg-samelink logs

Writes:
  data/analysis/03_end_to_end_reranker_time_ndcg/reranker_time_ndcg.{csv,json}
  results/revision/03_end_to_end/reranker_time_ndcg.md

Run:
  python -u pipeline/eval/analyze/analyze_03_end_to_end_reranker_time_ndcg.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO = Path(__file__).resolve().parents[3]
CSV_PATH = (
    _REPO
    / "data/analysis/03_end_to_end_reranker_time_ndcg/revised_baselines_and_mech_ranker.csv"
)
LOG_DIR = _REPO / "log/revision/baseline"
OUT_DIR = _REPO / "data/analysis/03_end_to_end_reranker_time_ndcg"
REVIEW_MD = _REPO / "results/revision/03_end_to_end/reranker_time_ndcg.md"

LOG_TO_MODEL = {
    "rerank_monot5_29371.log": "monot5-base-msmarco",
    "rerank_rankt5_29372.log": "RankT5-base",
    "rerank_jina_reranker_29340.log": "jina-reranker-v3",
    "rerank_zeranker_29342.log": "zerank-2",
    "rerank_ctxl_reranker_29351.log": "ctxl-rerank-v2-instruct-multilingual-6b",
    "rerank_matroyshka_reranker_29358.log": (
        "Matroyshka-ReRanker-passage_quality_cr1_clnone_cut4to32_score32"
    ),
    "rerank_rankllama_29370.log": "rankllama-v1-7b-lora-passage",
    "rerank_bge_reranker_29350.log": "bge-reranker-v2.5-gemma2-lightweight",
    "rerank_erank_29369.log": "ERank-14B_direct",
    "rerank_qwen3_reranker_0.6b_29329.log": "Qwen3-Reranker-0.6B",
    "rerank_qwen3_reranker_4b_29328.log": "Qwen3-Reranker-4B",
    "rerank_qwen3_reranker_8b_29327.log": "Qwen3-Reranker-8B",
}

# Legend / point labels aligned with the paper Figure-2 naming.
DISPLAY_NAME = {
    "monot5-base-msmarco": "monoT5-base",
    "RankT5-base": "RankT5-base",
    "jina-reranker-v3": "Jina Reranker v3",
    "zerank-2": "ZeRank-2",
    "ctxl-rerank-v2-instruct-multilingual-6b": "Contextual AI v2",
    "Matroyshka-ReRanker-passage_quality_cr1_clnone_cut4to32_score32": "Matryoshka",
    "rankllama-v1-7b-lora-passage": "RankLLaMA-v1-7B",
    "bge-reranker-v2.5-gemma2-lightweight": "BGE-Reranker-v2.5",
    "ERank-14B_direct": "ERank",
    "Qwen3-Reranker-0.6B": "Qwen3-Reranker-0.6B",
    "Qwen3-Reranker-4B": "Qwen3-Reranker-4B",
    "Qwen3-Reranker-8B": "Qwen3-Reranker-8B",
}

# Mech-Ranker (Ours): wall seconds for 2000-query rank-eval at the CSV checkpoint
OURS_TIME_LOGS = (
    (
        "0.6B",
        _REPO
        / "log/revision/train_qwen3_reranker_0.6b_listwise_rerank_hardneg_samelink_30008.log",
        250,
    ),
    (
        "4B",
        _REPO
        / "log/revision/train_qwen3_reranker_4b_listwise_rerank_hardneg_samelink_30171.log",
        224,
    ),
    (
        "8B",
        _REPO / "log/revision/train_qwen3_reranker_8b_listwise_rerank_hardneg_30170.log",
        224,
    ),
)

# Soft pastel markers (notebook style), one per Figure-2 baseline (excl. Qwen sizes share family colors).
STYLE_BY_MODEL = {
    "monot5-base-msmarco": ("h", "#7fc97f"),
    "RankT5-base": ("v", "#fdc086"),
    "jina-reranker-v3": ("o", "#ff99cc"),
    "zerank-2": ("p", "#ffb347"),
    "ctxl-rerank-v2-instruct-multilingual-6b": ("D", "#beaed4"),
    "Matroyshka-ReRanker-passage_quality_cr1_clnone_cut4to32_score32": ("s", "#666666"),
    "rankllama-v1-7b-lora-passage": ("<", "#a6cee3"),
    "bge-reranker-v2.5-gemma2-lightweight": (">", "#386cb0"),
    "ERank-14B_direct": ("^", "#e377c2"),
    "Qwen3-Reranker-0.6B": ("X", "#66c2a5"),
    "Qwen3-Reranker-4B": ("P", "#e78ac3"),
    "Qwen3-Reranker-8B": ("8", "#bf5b17"),
}
# Break just after the main cluster (~3s); slow models on the right panel.
XBREAK = (3.0, 25.0)


def parse_tqdm_sec_per_query(path: Path) -> Optional[float]:
    """Last tqdm rate on a completed 2000/2000 bar → seconds / query."""
    text = path.read_bytes().decode("utf-8", "replace")
    frames = re.split(r"[\r\n]+", text)
    last = None
    for fr in frames:
        if not re.search(r"\d+%\|", fr):
            continue
        m = re.search(r"([0-9]*\.?[0-9]+)(s/it|it/s)", fr)
        if not m:
            continue
        val = float(m.group(1))
        unit = m.group(2)
        sec = val if unit == "s/it" else (1.0 / val if val > 0 else None)
        prog = re.search(r"(\d+)/(\d+)", fr)
        done = int(prog.group(1)) if prog else None
        total = int(prog.group(2)) if prog else None
        last = (sec, done, total)
    if last is None or last[0] is None:
        return None
    return float(last[0])


def parse_rank_eval_sec_per_query(path: Path, step: int, n_queries: int = 2000) -> float:
    text = path.read_text(encoding="utf-8", errors="replace")
    pat = rf"\[rank-eval\] step={step} n_queries={n_queries} seconds=([0-9.]+)"
    matches = re.findall(pat, text)
    if not matches:
        raise RuntimeError(f"no rank-eval seconds for step={step} in {path}")
    return float(matches[-1]) / float(n_queries)


def load_csv_metrics(path: Path) -> Dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["model"]] = row
    return out


def collect_points() -> Tuple[List[dict], List[dict]]:
    metrics = load_csv_metrics(CSV_PATH)
    baselines: List[dict] = []
    for log_name, model_key in LOG_TO_MODEL.items():
        log_path = LOG_DIR / log_name
        if model_key not in metrics:
            print(f"[skip] {model_key}: not in CSV")
            continue
        if not log_path.is_file():
            print(f"[skip] {model_key}: missing log {log_path}")
            continue
        sec = parse_tqdm_sec_per_query(log_path)
        if sec is None:
            print(f"[skip] {model_key}: no tqdm rate in {log_path.name}")
            continue
        row = metrics[model_key]
        baselines.append(
            {
                "model": model_key,
                "display": DISPLAY_NAME.get(model_key, row["display"]),
                "method": row["method"],
                "size": row.get("size") or "",
                "time_s": round(sec, 4),
                "ndcg20": float(row["nDCG@20_point"]),
                "log": str(log_path),
            }
        )

    ours: List[dict] = []
    ours_rows = [r for r in metrics.values() if r["method"] == "ours"]
    # keep CSV order 0.6 / 4 / 8
    ours_rows = sorted(
        ours_rows,
        key=lambda r: {"0.6B": 0, "4B": 1, "8B": 2}.get(r.get("size") or "", 9),
    )
    for (label, log_path, step), row in zip(OURS_TIME_LOGS, ours_rows):
        sec = parse_rank_eval_sec_per_query(log_path, step=step)
        ours.append(
            {
                "model": row["model"],
                "display": row["display"],
                "label": label,
                "method": "ours",
                "size": row.get("size") or label,
                "time_s": round(sec, 4),
                "ndcg20": float(row["nDCG@20_point"]),
                "log": str(log_path),
            }
        )
    return baselines, ours



def main() -> None:
    if not CSV_PATH.is_file():
        raise FileNotFoundError(CSV_PATH)
    baselines, ours = collect_points()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_MD.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "csv": str(CSV_PATH.relative_to(_REPO)),
        "log_dir": str(LOG_DIR.relative_to(_REPO)),
        "baselines": baselines,
        "ours": ours,
        "note": (
            "Baseline time = last tqdm s/query on 2000/2000. "
            "Ours time = rank-eval wall seconds / 2000."
        ),
    }
    # relative logs in payload
    for row in payload["baselines"] + payload["ours"]:
        p = Path(row["log"])
        try:
            row["log"] = str(p.relative_to(_REPO))
        except ValueError:
            pass
    (OUT_DIR / "reranker_time_ndcg.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    csv_path = OUT_DIR / "reranker_time_ndcg.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["group", "display", "size", "time_s", "ndcg20", "model", "log"],
        )
        w.writeheader()
        for r in sorted(baselines, key=lambda x: x["time_s"]):
            log = r["log"]
            try:
                log = str(Path(log).relative_to(_REPO))
            except Exception:
                pass
            w.writerow(
                {
                    "group": "baseline",
                    "display": r["display"],
                    "size": r["size"],
                    "time_s": r["time_s"],
                    "ndcg20": r["ndcg20"],
                    "model": r["model"],
                    "log": log,
                }
            )
        for r in ours:
            log = r["log"]
            try:
                log = str(Path(log).relative_to(_REPO))
            except Exception:
                pass
            w.writerow(
                {
                    "group": "ours",
                    "display": f"{r['display']} {r['label']}",
                    "size": r["size"],
                    "time_s": r["time_s"],
                    "ndcg20": r["ndcg20"],
                    "model": r["model"],
                    "log": log,
                }
            )

    lines = [
        "# Reranker time vs nDCG@20",
        "",
        "Figure: [`../../images/03_end_to_end_reranker_time_ndcg.pdf`](../../images/03_end_to_end_reranker_time_ndcg.pdf).",
        "",
        "Full table: `data/analysis/03_end_to_end_reranker_time_ndcg/reranker_time_ndcg.csv`.",
        "",
        "| Group | Model | Size | Time (s/query) | nDCG@20 |",
        "|---|---|---|---:|---:|",
    ]
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lines.append(
                f"| {row['group']} | {row['display']} | {row['size']} | "
                f"{float(row['time_s']):.4f} | {float(row['ndcg20']):.2f} |"
            )
    lines.append("")
    REVIEW_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {OUT_DIR / 'reranker_time_ndcg.json'}")
    print(f"Wrote {REVIEW_MD}")
    print(f"baselines={len(baselines)} ours={len(ours)}")


if __name__ == "__main__":
    main()
