"""Pointwise yes/no input for the evidence-relation classifier.

The query slot is always the target relation. The document slot depends on
``fields``: ``relation_text`` is the evidence relation followed by its text,
``text`` is the evidence text alone, and ``text_link`` is the evidence link
type followed by its text. Qwen3-Reranker still scores
``log P(yes) - log P(no)``; ``sigmoid`` of that score is ``P(y=1)``.
"""

RELATION_BCE_INSTRUCTION = (
    "Judge whether the evidence supports the target causal relation. "
    "The query is the target relation. The document contains the evidence's "
    "own causal relation and its text. Answer yes if the evidence supports "
    "the target relation, otherwise no."
)

EVIDENCE_TEXT_INSTRUCTION = (
    "Judge whether the evidence supports the target causal relation. "
    "The query is the target relation. The document contains the evidence text. "
    "Answer yes if the evidence supports the target relation, otherwise no."
)

TEXT_LINK_INSTRUCTION = (
    "Judge whether the evidence supports the target causal relation. "
    "The query is the target relation. The document contains the evidence link "
    "type and its text. Answer yes if the evidence supports the target relation, "
    "otherwise no."
)

INSTRUCTIONS = {
    "relation_text": RELATION_BCE_INSTRUCTION,
    "text": EVIDENCE_TEXT_INSTRUCTION,
    "text_link": TEXT_LINK_INSTRUCTION,
}


def evidence_document(
    evidence_relation: str,
    evidence_text: str,
    fields: str = "relation_text",
    evidence_link: str = "",
) -> str:
    relation = " ".join(str(evidence_relation or "").split())
    text = " ".join(str(evidence_text or "").split())
    link = " ".join(str(evidence_link or "").split())
    if fields == "text":
        return text
    if fields == "text_link":
        head = f"[LINK] {link}" if link else ""
        if head and text:
            return f"{head}\n{text}"
        return head or text
    if fields != "relation_text":
        raise ValueError(f"Unknown document fields: {fields}")
    if relation and text:
        return f"{relation}\n{text}"
    return relation or text
