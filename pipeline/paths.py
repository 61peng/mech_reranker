"""Path helpers for Part2.

Layout::

    data/
      matmech/                 # Part1 inputs (parsed PDFs)
      rebuilded_matmech/       # Part1 outputs (evidence / mechanism JSON)
      pipeline_output/
        retrieval/             # step1–7 products
        training/              # training-format dumps
        rerank/                # rerank run outputs (was repo ``output/``)
"""

from __future__ import annotations

import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
PROMPTS_DIR = PKG_ROOT / "prompts"

# Subdir names under data/
REBUILDED_MATMECH = "rebuilded_matmech"
PIPELINE_OUTPUT = "pipeline_output"
RETRIEVAL_SUBDIR = "retrieval"
TRAINING_SUBDIR = "training"
RERANK_SUBDIR = "rerank"


def get_data_root(cli_data_root: str | None = None) -> Path:
    if cli_data_root:
        return Path(cli_data_root).expanduser().resolve()
    env = os.environ.get("PIPELINE_DATA_ROOT") or os.environ.get("DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_DATA_ROOT.resolve()


def matmech_root(data_root: Path | None = None) -> Path:
    return (data_root or get_data_root()) / "matmech"


def rebuilded_matmech_root(data_root: Path | None = None) -> Path:
    """Part1 journal outputs (formerly ``output_file``)."""
    return (data_root or get_data_root()) / REBUILDED_MATMECH


# Backward-compatible alias used by older call sites
def output_root(data_root: Path | None = None) -> Path:
    return rebuilded_matmech_root(data_root)


def pipeline_output_root(data_root: Path | None = None) -> Path:
    return (data_root or get_data_root()) / PIPELINE_OUTPUT


def retrieval_root(data_root: Path | None = None) -> Path:
    return pipeline_output_root(data_root) / RETRIEVAL_SUBDIR


def training_root(data_root: Path | None = None) -> Path:
    return pipeline_output_root(data_root) / TRAINING_SUBDIR


def rerank_root(data_root: Path | None = None) -> Path:
    return pipeline_output_root(data_root) / RERANK_SUBDIR


def retrieval_path(*parts: str, data_root: Path | None = None) -> Path:
    return retrieval_root(data_root).joinpath(*parts)


def training_path(*parts: str, data_root: Path | None = None) -> Path:
    return training_root(data_root).joinpath(*parts)


def rerank_path(*parts: str, data_root: Path | None = None) -> Path:
    return rerank_root(data_root).joinpath(*parts)


# Legacy name: "dataset" now means retrieval products under pipeline_output
def dataset_root(data_root: Path | None = None) -> Path:
    return retrieval_root(data_root)


def dataset_path(*parts: str, data_root: Path | None = None) -> Path:
    return retrieval_path(*parts, data_root=data_root)


def prompt_path(name: str) -> Path:
    path = PROMPTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path


def ensure_repo_on_syspath() -> None:
    import sys

    repo = str(REPO_ROOT)
    pkg = str(PKG_ROOT)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    if pkg not in sys.path:
        sys.path.insert(0, pkg)


def add_data_root_arg(parser) -> None:
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help=(
            f"Data root (default: {DEFAULT_DATA_ROOT} or $PIPELINE_DATA_ROOT). "
            f"Expects rebuilded_matmech/ and pipeline_output/."
        ),
    )


_TRAINING_TOP = {
    "biencoder_pairs",
    "constractive",
    "link_classification",
    "query_link_classification",
    "query_link_classification_v1",
    "train_qwen3_listwise_v1.jsonl",
    "train_qwen3_listwise_v2.jsonl",
    "train_reranker.jsonl",
    "train_classification.jsonl",
    "train_label_map.json",
    "train_v2.jsonl",
    "train.jsonl",
    "processed_specter2",
}


def _map_legacy_dataset_rel(rel: str, data_root: Path) -> Path:
    """Map old ``dataset/<rel>`` into retrieval/ or training/."""
    if not rel:
        return retrieval_root(data_root)
    first = rel.split("/", 1)[0]
    rest = rel.split("/", 1)[1] if "/" in rel else ""
    if first.startswith("step") or first in {
        "doi_prefix_fix_report.json",
        "data_description.md",
        "pair_data",
        "selected_test_queries.jsonl",
        "selected_train_queries.jsonl",
        "selected_train_queries_v2.jsonl",
        "selected_queries.jsonl",
        "test.jsonl",
        "test_v2.jsonl",
        "test_easy.jsonl",
        "test_099_dedup.jsonl",
        "test_099.jsonl",
        "test_relabel_probe",
    }:
        # pair_data historically == step1_pair_data
        if first == "pair_data":
            return retrieval_path("step1_pair_data", *([rest] if rest else []), data_root=data_root)
        return retrieval_path(*rel.split("/"), data_root=data_root)
    if first in _TRAINING_TOP or first.startswith("train_"):
        return training_path(*rel.split("/"), data_root=data_root)
    # default: retrieval
    return retrieval_path(*rel.split("/"), data_root=data_root)


def resolve_path(path: str | Path, *, data_root: Path | None = None) -> Path:
    """Resolve absolute or legacy relative paths into the current data layout."""
    root = data_root or get_data_root()
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    s = str(p).replace("\\", "/")

    if s == "output_file" or s.startswith("output_file/"):
        rel = s[len("output_file") :].lstrip("/")
        return rebuilded_matmech_root(root) / rel if rel else rebuilded_matmech_root(root)

    if s == "rebuilded_matmech" or s.startswith("rebuilded_matmech/"):
        rel = s[len("rebuilded_matmech") :].lstrip("/")
        return rebuilded_matmech_root(root) / rel if rel else rebuilded_matmech_root(root)

    if s == "matmech" or s.startswith("matmech/"):
        rel = s[len("matmech") :].lstrip("/")
        return matmech_root(root) / rel if rel else matmech_root(root)

    if s == "dataset" or s.startswith("dataset/"):
        rel = s[len("dataset") :].lstrip("/")
        return _map_legacy_dataset_rel(rel, root)

    if s == "output" or s.startswith("output/"):
        rel = s[len("output") :].lstrip("/")
        return rerank_path(*rel.split("/"), data_root=root) if rel else rerank_root(root)

    # Already-prefixed new layout
    if s.startswith("data/rebuilded_matmech") or s.startswith("data/pipeline_output") or s.startswith(
        "data/matmech"
    ):
        return (REPO_ROOT / p).resolve()

    # Old Phase-B prefix data/dataset/... and data/output_file/...
    if s.startswith("data/dataset/") or s == "data/dataset":
        rel = s[len("data/dataset") :].lstrip("/")
        return _map_legacy_dataset_rel(rel, root)
    if s.startswith("data/output_file/") or s == "data/output_file":
        rel = s[len("data/output_file") :].lstrip("/")
        return rebuilded_matmech_root(root) / rel if rel else rebuilded_matmech_root(root)

    return (REPO_ROOT / p).resolve()
