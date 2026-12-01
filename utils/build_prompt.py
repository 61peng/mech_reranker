from typing import Dict, Any, Tuple


# ---------------------------------------------------------------------------
# Shared rerank defaults (Qwen / BGE / CTXL and other baselines)
# ---------------------------------------------------------------------------

# Task instruction used for fair comparison across rerankers.
INSTRUCTION = (
    "Given a causal relation query in materials science, retrieve evidence "
    "statements that directly support, explain, or validate the relation."
)
# Alias kept for call sites that prefer the DEFAULT_* naming.
DEFAULT_INSTRUCTION = INSTRUCTION

DEFAULT_RERANK_TEST_PATH = (
    "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl"
)
DEFAULT_RERANK_MAX_LENGTH = 4096
DEFAULT_RERANK_BATCH_SIZE = 4
DEFAULT_RERANK_OUTPUT_DIR = "data/pipeline_output/rerank/revision"

# BGE pairwise trailing prompt (appended after A/B content).
BGE_PAIRWISE_PROMPT = (
    "Predict whether passage B directly supports, explains, or validates "
    "the causal relation in query A."
)

# Legacy instruction (kept for reference / old checkpoints only).
LEGACY_INSTRUCTION = (
    "Given a causal relationship in materials science, retrieve evidence that "
    "best explain the causal mechanisms behind relationship."
)


def format_instruction(instruction: str, query: str, doc: str) -> str:
    """Qwen3-Reranker (and LoRA / MechRanker) Instruct/Query/Document block."""
    return (
        f"<Instruct>: {instruction}\n"
        f"<Query>: {query}\n"
        f"<Document>: {doc}"
    )


def build_query_cls_prompt(query: str) -> str:
    return (
        f"<Query>: {query}\n"
        f"<Task>: Predict the causal link type of the query."
    )


def build_query_text(sample: Dict[str, Any]) -> str:
    """Query text used by rerank / classification pipelines."""
    cause = sample.get("cause_aspect", "")
    effect = sample.get("effect_aspect", "")
    return f"[CAUSE] {cause} [EFFECT] {effect}".strip()


def build_doc_text(ev: Dict[str, Any]) -> str:
    """
    Evidence text construction.
    primary usually has statement; secondary often uses original_context.
    """
    if ev.get("statement"):
        return str(ev["statement"]).strip()

    if ev.get("original_context"):
        return str(ev["original_context"]).strip()

    fields = []
    for k in ["statement", "original_context", "type"]:
        if ev.get(k):
            fields.append(f"{k}: {ev[k]}")
    return "\n".join(fields).strip()


# ---------------------------------------------------------------------------
# Qwen3-Reranker chat wrappers
# ---------------------------------------------------------------------------

PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\"."
    "<|im_end|>\n"
    "<|im_start|>user\n"
)

SUFFIX = (
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n\n"
    "</think>\n\n"
)


# ---------------------------------------------------------------------------
# ContextualAI CTXL official template (Document before Query)
# ---------------------------------------------------------------------------

CTXL_PROMPT_PREFIX = (
    "Check whether a given document contains information helpful to answer the query.\n"
    "<Document> "
)
CTXL_PROMPT_QUERY_OPEN = "\n<Query> "
CTXL_PROMPT_QUERY_CLOSE = " ??"


def format_ctxl_prompt(query: str, instruction: str, doc: str) -> str:
    """
    Official prompt template for ContextualAI/ctxl-rerank-v2-instruct-multilingual-*.
    Keep Document-before-Query order (model adaptation form).
    """
    instr = f" {instruction}" if instruction else ""
    return (
        f"{CTXL_PROMPT_PREFIX}{doc}"
        f"{CTXL_PROMPT_QUERY_OPEN}{query}{instr}{CTXL_PROMPT_QUERY_CLOSE}"
    )


def ctxl_fixed_affixes(query: str, instruction: str) -> Tuple[str, str]:
    """Return (prefix_including_<Document>_, suffix_from_<Query>_...) for doc budgeting."""
    instr = f" {instruction}" if instruction else ""
    return CTXL_PROMPT_PREFIX, f"{CTXL_PROMPT_QUERY_OPEN}{query}{instr}{CTXL_PROMPT_QUERY_CLOSE}"
