from typing import Dict, Any


# old instruction
# INSTRUCTION = "Given a causal relationship in materials science, retrieve evidence that best explain the causal mechanisms behind relationship."

# instruction for Qwen3Reranker training data
INSTRUCTION = "Given a causal relation query in materials science, retrieve evidence statements that directly support, explain, or validate the relation."

def format_instruction(instruction: str, query: str, doc: str) -> str:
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
    """
    你当前任务的 query 文本构造方式。
    """
    cause = sample.get("cause_aspect", "")
    effect = sample.get("effect_aspect", "")
    return f"[CAUSE] {cause} [EFFECT] {effect}".strip()


def build_doc_text(ev: Dict[str, Any]) -> str:
    """
    evidence 文本构造方式。
    primary 一般有 statement；
    secondary 可能没有 statement，常见是 original_context。
    """
    if ev.get("statement"):
        return str(ev["statement"]).strip()

    if ev.get("original_context"):
        return str(ev["original_context"]).strip()

    # 最后兜底：把少量关键字段拼起来
    fields = []
    for k in ["statement", "original_context", "type"]:
        if ev.get(k):
            fields.append(f"{k}: {ev[k]}")
    return "\n".join(fields).strip()


# Prompt templates for Qwen3Reranker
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