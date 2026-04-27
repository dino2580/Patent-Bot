from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.chat.retrieval import EvidenceCandidate
from app.chat.synthesis import ChatSynthesisResult

_CITATION_RE = re.compile(r"\(E(\d+)\)")
_REACTION_LINE_RE = re.compile(r"(?:→|->|⇌|<=>|↔|=)")
_CHEM_TOKEN_RE = re.compile(
    r"\b(?:[A-Z][a-z]?\d*|CO2|CO|H2|H2O|CH3OH|DME|MeOH|NH3|O2|N2|NOx|SOx)\b"
)


@dataclass(frozen=True)
class ChatPresentation:
    answer: dict[str, Any]
    reactions: list[dict[str, Any]]
    compounds: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    inspector: None = None


def build_chat_presentation(
    *,
    question: str,
    synthesis: ChatSynthesisResult,
    evidence: list[EvidenceCandidate],
    routes: list[str],
) -> dict[str, Any]:
    answer_text = synthesis.answer.strip()
    citations = _extract_citations(answer_text)
    mode = "chemistry" if "chemistry" in routes or _looks_like_chemistry(question, evidence) else "general"
    reactions = _extract_reactions(answer_text, evidence)
    compounds = _extract_compounds(answer_text, evidence, reactions)

    return {
        "answer": {
            "text": answer_text,
            "citations": citations,
            "mode": mode,
        },
        "reactions": reactions,
        "compounds": compounds,
        "evidence": [_evidence_item(item) for item in evidence],
        "inspector": None,
        "follow_up_suggestions": list(getattr(synthesis, "follow_up_suggestions", [])),
        "confidence": synthesis.confidence,
        "insufficient_evidence": synthesis.insufficient_evidence,
    }


def _extract_citations(text: str) -> list[str]:
    seen: set[str] = set()
    citations: list[str] = []
    for match in _CITATION_RE.finditer(text):
        citation = f"E{match.group(1)}"
        if citation not in seen:
            seen.add(citation)
            citations.append(citation)
    return citations


def _looks_like_chemistry(question: str, evidence: list[EvidenceCandidate]) -> bool:
    lowered = question.lower()
    if any(term in lowered for term in ("reaction", "compound", "chemical", "chemistry", "formula")):
        return True
    for item in evidence:
        text = f"{item.section or ''} {item.block_type} {item.text}".lower()
        if any(term in text for term in ("reaction", "formula", "compound", "methanol", "syngas", "catalyst")):
            return True
    return False


def _extract_reactions(answer_text: str, evidence: list[EvidenceCandidate]) -> list[dict[str, Any]]:
    reactions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in evidence:
        citation = f"E{item.chunk_id}"
        for line in _reaction_lines(item.text):
            key = line.lower()
            if key in seen:
                continue
            seen.add(key)
            reactions.append(
                {
                    "label": _reaction_label(line),
                    "equation": line,
                    "citation": citation,
                    "source_page": item.page_number,
                    "section": item.section,
                }
            )
    if not reactions:
        for line in _reaction_lines(answer_text):
            if line.lower() not in seen:
                reactions.append(
                    {
                        "label": "Reaction",
                        "equation": line,
                        "citation": _extract_citations(answer_text)[0] if _extract_citations(answer_text) else None,
                    }
                )
    return reactions[:6]


def _reaction_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        if _REACTION_LINE_RE.search(line) and any(token in line for token in ("CO", "H2", "CH3OH", "Formula", "reaction", "React", "product", "reactant")):
            lines.append(line[:240])
    return lines


def _reaction_label(line: str) -> str:
    m = re.match(r"(Formula\s+\d+|Reaction\s+\d+|Step\s+\d+)", line, re.IGNORECASE)
    if m:
        return m.group(1)
    return "Reaction"


def _extract_compounds(
    answer_text: str,
    evidence: list[EvidenceCandidate],
    reactions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    compounds: list[dict[str, Any]] = []
    seen: set[str] = set()
    source_text = " ".join([answer_text, *[item.text for item in evidence], *[rx["equation"] for rx in reactions]])
    for token in _CHEM_TOKEN_RE.findall(source_text):
        name = token.strip()
        if len(name) < 2:
            continue
        key = name.lower()
        if key in seen:
            continue
        if any(ch.isdigit() for ch in name) or len(name) > 2 or key in {"co", "h2", "o2", "n2", "h2o", "co2", "ch3oh", "dme", "meoh", "nh3"}:
            seen.add(key)
            compounds.append({"name": name, "citation": _compound_citation(evidence), "smiles": None})
    return compounds[:10]


def _compound_citation(evidence: list[EvidenceCandidate]) -> str | None:
    if not evidence:
        return None
    return f"E{evidence[0].chunk_id}"


def _evidence_item(item: EvidenceCandidate) -> dict[str, Any]:
    return {
        "evidence_id": item.chunk_id,
        "page_number": item.page_number,
        "section": item.section,
        "block_type": item.block_type,
        "text": item.text,
        "bbox": item.bbox,
        "confidence": item.confidence,
        "source": item.source,
        "score": round(item.score, 4),
    }
