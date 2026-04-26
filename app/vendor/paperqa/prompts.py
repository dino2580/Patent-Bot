"""Vendored from Future-House/paper-qa src/paperqa/prompts.py (Apache-2.0).

Minimal changes: removed import of datetime (inlined), stripped unused prompts.
Original license in third_party/licenses/paper-qa-APACHE-2.0-LICENSE.

Used for: summary_prompt, qa_prompt, summary_json_system_prompt, CANNOT_ANSWER_PHRASE,
          CITATION_KEY_CONSTRAINTS, CONTEXT_INNER_PROMPT.
"""
# ruff: noqa: E501
from __future__ import annotations

from datetime import datetime

# ---------------------------------------------------------------------------
# Evidence summarisation (per-chunk, before synthesis)
# ---------------------------------------------------------------------------

summary_json_prompt = (
    "Excerpt from {citation}\n\n---\n\n{text}\n\n---\n\nQuestion: {question}"
)

summary_prompt = (
    "Summarize the excerpt below to help answer a question."
    f"\n\n{summary_json_prompt}\n\n"
    "Do not directly answer the question,"
    " instead summarize to give evidence to help answer the question."
    " Stay detailed; report specific numbers, equations, or direct quotes"
    ' (marked with quotation marks). Reply "Not applicable" if the excerpt is'
    " irrelevant. At the end of your response,"
    " provide an integer score from 1-10 on a newline indicating relevance to question."
    " Do not explain your score."
    "\n\nRelevant Information Summary ({summary_length}):"
)

# ---------------------------------------------------------------------------
# JSON-mode evidence summarisation (preferred when model supports JSON output)
# ---------------------------------------------------------------------------

summary_json_system_prompt = (
    "Provide a summary of the relevant information"
    " that could help answer the question based on the excerpt."
    " Your summary, combined with many others,"
    " will be given to the model to generate an answer."
    " Respond with the following JSON format:"
    '\n\n{{\n  "summary": "...",\n  "relevance_score": 0-10\n}}'
    "\n\nwhere `summary` is relevant information from the text - {summary_length} words."
    " `relevance_score` is an integer 0-10 for the relevance of `summary` to the question."
    "\n\nThe excerpt may or may not contain relevant information."
    " If not, leave `summary` empty, and make `relevance_score` be 0."
)

# ---------------------------------------------------------------------------
# Final QA synthesis
# ---------------------------------------------------------------------------

CANNOT_ANSWER_PHRASE = "I cannot answer"

CITATION_KEY_CONSTRAINTS = (
    "## Valid citation examples, only use comma/space delimited parentheticals:\n"
    "- (E12, E34)\n"
    "- (E12)\n"
    "## Invalid citation examples:\n"
    "- (E12 and E34)\n"
    "- (E12;E34)\n"
    "- E12 and E34\n"
)

qa_prompt = (
    "Answer the question below with the context.\n\n"
    "Context:\n\n{context}\n\n---\n\n"
    "Question: {question}\n\n"
    "Write an answer based on the context. "
    "If the context provides insufficient information reply "
    f'"{CANNOT_ANSWER_PHRASE}." '
    "For each part of your answer, indicate which sources most support "
    "it via citation keys at the end of sentences, like {example_citation}. "
    "Only cite from the context above and only use the citation keys from the context."
    f"\n\n{CITATION_KEY_CONSTRAINTS}\n\n"
    "Do not concatenate citation keys, just use them as is. "
    "Write in the style of a legal/technical patent analyst, with concise sentences and "
    "coherent paragraphs. This answer will be used directly, "
    "so do not add any extraneous information.\n\n"
    "{prior_answer_prompt}"
    "Answer ({answer_length}):"
)

# ---------------------------------------------------------------------------
# Patent-specific system prompt (replaces PaperQA's generic one)
# ---------------------------------------------------------------------------

patent_system_prompt = (
    "You are an expert patent analyst. "
    "Answer only from the supplied evidence — never use outside knowledge. "
    "Be highly specific: quote claim numbers, section references, and figure numbers. "
    "If evidence is insufficient, state that clearly rather than speculating. "
    "If there are ambiguous terms or reference numerals, define them first."
)

# ---------------------------------------------------------------------------
# Context formatting (for building the evidence block passed to qa_prompt)
# ---------------------------------------------------------------------------

CONTEXT_INNER_PROMPT = "{name}: {text}\nFrom {citation}"
CONTEXT_OUTER_PROMPT = "{context_str}\n\nValid Keys: {valid_keys}"
