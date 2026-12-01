#!/usr/bin/env python3
"""Dry-run path resolution after rebuilded_matmech / pipeline_output layout."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.paths import (
    get_data_root,
    matmech_root,
    rebuilded_matmech_root,
    pipeline_output_root,
    retrieval_path,
    training_path,
    rerank_path,
    resolve_path,
    prompt_path,
)


def main() -> None:
    dr = get_data_root()
    checks = {
        "data_root": dr,
        "matmech": matmech_root(dr),
        "rebuilded_matmech": rebuilded_matmech_root(dr),
        "pipeline_output": pipeline_output_root(dr),
        "retrieval/step6": retrieval_path("step6_false_negtive", data_root=dr),
        "retrieval/step5/revision/train.jsonl": retrieval_path(
            "step5_build_dataset", "revision", "train.jsonl", data_root=dr
        ),
        "training/train_reranker.jsonl": training_path("train_reranker.jsonl", data_root=dr),
        "rerank/revision": rerank_path("revision", data_root=dr),
        "legacy output_file → rebuilded": resolve_path("output_file"),
        "legacy dataset/step6 → retrieval": resolve_path("dataset/step6_false_negtive"),
        "legacy output/ → rerank": resolve_path("output/revision"),
        "legacy evidence json": resolve_path(
            "output_file/Advanced_Materials/json/mechanism"
        ),
        "prompt": prompt_path("rerank_llm.md"),
    }
    ok = True
    required = {
        "rebuilded_matmech",
        "pipeline_output",
        "retrieval/step6",
        "retrieval/step5/revision/train.jsonl",
        "legacy output_file → rebuilded",
        "legacy evidence json",
    }
    for k, p in checks.items():
        p = Path(p)
        flag = "OK" if p.exists() else "MISSING"
        if flag == "MISSING" and k in required:
            ok = False
        print(f"[{flag}] {k}: {p}")

    # step6 material map + mechanism sample
    mech = resolve_path(
        "output_file/Advanced_Composites_and_Hybrid_Materials/json/mechanism"
    )
    print(f"[{'OK' if mech.is_dir() else 'MISSING'}] mechanism dir: {mech}")
    if mech.is_dir():
        n = len(list(mech.glob("*.json")))
        print(f"       mechanism json count (sample journal): {n}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
