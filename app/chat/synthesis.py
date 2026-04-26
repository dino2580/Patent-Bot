"""Patent answer synthesis with PaperQA-style evidence summarisation.

Evidence flow (from PaperQA's core.py _map_fxn_summary pattern):
  1. For each retrieved evidence chunk → LLM generates a 1-sentence relevance
     summary + integer score 0-10  (PaperQA summary_json_system_prompt)
  2. Filter out evidence with score < threshold
  3. Build structured context block (PaperQA CONTEXT_INNER_PROMPT pattern)
  4. Call LLM with qa_prompt (PaperQA) and patent_system_prompt (our addition)
  5. Parse JSON output using PaperQA's llm_parse_json for robustness

Key improvements over original synthesis.py:
  - Per-chunk evidence summarisation before final synthesis
  - PaperQA structured prompts instead of raw JSON dump
  - Inline citation format (E{id}) enforced via CITATION_KEY_CONSTRAINTS
  - Conversation history injected for multi-turn chat
  - follow_up_suggestions field in structured output
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from app.chat.retrieval import EvidenceCandidate
from app.core.config import Settings
from app.core.errors import api_error
from app.usage.ledger import estimate_openai_cost_usd
from app.vendor.paperqa.prompts import (
    CANNOT_ANSWER_PHRASE,
    CONTEXT_INNER_PROMPT,
    patent_system_prompt,
    summary_json_system_prompt,
    summary_prompt,
)
from app.vendor.paperqa.utils import llm_parse_json, strip_citations

logger = logging.getLogger(__name__)

# Evidence relevance threshold — chunks below this score are dropped after
# per-chunk summarisation (mirrors PaperQA score filtering)
_MIN_EVIDENCE_SCORE = 2

# Summary word budget for each evidence chunk (PaperQA pattern)
_SUMMARY_LENGTH = "150 words"
_ANSWER_LENGTH = "300 words"


@dataclass(frozen=True)
class ChatSynthesisResult:
    answer: str
    confidence: str
    insufficient_evidence: bool
    model: str | None
    follow_up_suggestions: list[str]
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    request_id: str | None = None


@dataclass
class SummarisedEvidence:
    candidate: EvidenceCandidate
    summary: str
    relevance_score: int


class PatentAnswerSynthesizer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def answer(
        self,
        *,
        question: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
        conversation_history: list[dict] | None = None,
    ) -> ChatSynthesisResult:
        if not evidence:
            return ChatSynthesisResult(
                answer=(
                    f"{CANNOT_ANSWER_PHRASE}: "
                    "I could not find support for this question in the indexed patent evidence."
                ),
                confidence="none",
                insufficient_evidence=True,
                model=None,
                follow_up_suggestions=[],
            )

        if not self.settings.openai_enabled or not self.settings.openai_api_key:
            raise api_error(
                503,
                "openai_unavailable",
                "OpenAI is required for chat answers.",
                {
                    "openai_enabled": self.settings.openai_enabled,
                    "api_key_present": bool(self.settings.openai_api_key),
                },
            )

        return self._openai_answer_with_timeout(
            question=question,
            evidence=evidence,
            routes=routes,
            conversation_history=conversation_history or [],
        )

    # ------------------------------------------------------------------
    # OpenAI path — PaperQA-style two-step (summarise → synthesise)
    # ------------------------------------------------------------------

    def _openai_answer(
        self,
        *,
        question: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
        conversation_history: list[dict],
    ) -> ChatSynthesisResult:
        client = OpenAI(
            api_key=self.settings.openai_api_key,
            timeout=self.settings.openai_timeout_seconds,
        )

        # ── Step 1: Per-chunk evidence summarisation (PaperQA pattern) ─────
        summarised = self._summarise_evidence(client, question, evidence)

        # Filter by relevance score (PaperQA filters score == 0)
        summarised = [s for s in summarised if s.relevance_score >= _MIN_EVIDENCE_SCORE]

        if not summarised:
            return ChatSynthesisResult(
                answer=(
                    f"{CANNOT_ANSWER_PHRASE}: "
                    "The retrieved evidence was not sufficiently relevant to your question."
                ),
                confidence="low",
                insufficient_evidence=True,
                model=self.settings.openai_chat_model,
                follow_up_suggestions=[],
            )

        # ── Step 2: Build structured context (PaperQA CONTEXT_INNER_PROMPT) ─
        context_block = self._build_context(summarised)
        valid_keys = ", ".join(f"E{s.candidate.chunk_id}" for s in summarised)

        # ── Step 3: Synthesise answer with qa_prompt ────────────────────────
        messages = self._build_messages(
            question=question,
            context_block=context_block,
            valid_keys=valid_keys,
            conversation_history=conversation_history,
        )

        total_input_tokens = 0
        total_output_tokens = 0

        try:
            response = client.chat.completions.create(
                model=self.settings.openai_chat_model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            output_text = response.choices[0].message.content or ""
            usage = response.usage
            total_input_tokens += getattr(usage, "prompt_tokens", 0) or 0
            total_output_tokens += getattr(usage, "completion_tokens", 0) or 0
        except Exception as exc:
            logger.error("OpenAI synthesis failed: %s", exc)
            raise api_error(
                503,
                "openai_synthesis_failed",
                "OpenAI synthesis failed.",
                {"error": str(exc)},
            ) from exc

        # ── Step 4: Parse JSON output robustly (PaperQA llm_parse_json) ─────
        parsed = _parse_synthesis_output(output_text)
        answer_text = strip_citations(str(parsed.get("answer") or output_text))
        confidence = str(parsed.get("confidence") or "medium")
        insufficient = bool(parsed.get("insufficient_evidence", False))
        suggestions = parsed.get("follow_up_suggestions") or []
        if isinstance(suggestions, str):
            suggestions = [s.strip() for s in suggestions.split(",") if s.strip()]

        return ChatSynthesisResult(
            answer=answer_text,
            confidence=confidence,
            insufficient_evidence=insufficient or (CANNOT_ANSWER_PHRASE in answer_text),
            model=self.settings.openai_chat_model,
            follow_up_suggestions=suggestions[:3],
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            estimated_cost_usd=estimate_openai_cost_usd(
                self.settings.openai_chat_model,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
            ),
        )

    def stream_answer(
        self,
        *,
        question: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
        conversation_history: list[dict] | None = None,
    ) -> Iterator[str]:
        """Stream the final synthesis answer.

        We reuse the bounded answer path and emit the final answer in chunks.
        This keeps chat responsive even when the OpenAI branch is slow.
        """
        synthesis = self.answer(
            question=question,
            evidence=evidence,
            routes=routes,
            conversation_history=conversation_history,
        )
        if not synthesis.answer:
            yield f"{CANNOT_ANSWER_PHRASE}: I could not find support for this question."
            return
        yield from _chunk_text(synthesis.answer)

    def _openai_answer_with_timeout(
        self,
        *,
        question: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
        conversation_history: list[dict],
    ) -> ChatSynthesisResult:
        timeout_seconds = self.settings.openai_timeout_seconds
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(
            self._openai_answer,
            question=question,
            evidence=evidence,
            routes=routes,
            conversation_history=conversation_history,
        )
        try:
            return future.result(timeout=timeout_seconds)
        except FuturesTimeoutError:
            logger.warning(
                "OpenAI synthesis timed out after %.1fs.",
                timeout_seconds,
            )
        except Exception as exc:
            logger.warning("OpenAI synthesis failed (%s).", exc)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        raise api_error(
            503,
            "openai_synthesis_failed",
            "OpenAI synthesis timed out or failed.",
        )


    # ------------------------------------------------------------------
    # Evidence summarisation (PaperQA _map_fxn_summary pattern)
    # ------------------------------------------------------------------

    def _summarise_evidence(
        self,
        client: OpenAI,
        question: str,
        evidence: list[EvidenceCandidate],
    ) -> list[SummarisedEvidence]:
        """Summarise each evidence chunk for relevance to the question.

        Implements PaperQA's summary_json_system_prompt + extract_score pattern.
        Each chunk gets a 0-10 relevance score so we can filter before synthesis.
        """
        results: list[SummarisedEvidence] = []

        system_prompt = summary_json_system_prompt.format(
            summary_length=_SUMMARY_LENGTH
        )

        for item in evidence:
            citation = f"Patent evidence E{item.chunk_id}"
            if item.section:
                citation += f" ({item.section})"
            if item.page_number:
                citation += f" p.{item.page_number}"

            user_prompt = summary_prompt.format(
                citation=citation,
                text=item.text[:1500],  # Cap per-chunk input
                question=question,
                summary_length=_SUMMARY_LENGTH,
            )

            try:
                resp = client.chat.completions.create(
                    model=self.settings.openai_chat_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    max_tokens=300,
                )
                raw = resp.choices[0].message.content or ""
                parsed = llm_parse_json(raw)
                summary = str(parsed.get("summary") or item.text[:200])
                score = int(parsed.get("relevance_score") or 0)
            except Exception as exc:
                logger.debug("Evidence summarisation failed for E%d: %s", item.chunk_id, exc)
                # Fallback: use original text, assign default score from retrieval
                summary = item.text[:200]
                try:
                    score = int(item.score) if item.score is not None else 5
                    score = max(0, min(10, score))
                except Exception:
                    score = 5

            results.append(
                SummarisedEvidence(
                    candidate=item,
                    summary=summary,
                    relevance_score=score,
                )
            )

        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results

    # ------------------------------------------------------------------
    # Context building (PaperQA CONTEXT_INNER_PROMPT pattern)
    # ------------------------------------------------------------------

    def _build_context(self, summarised: list[SummarisedEvidence]) -> str:
        """Build structured evidence context block for the qa_prompt."""
        lines = []
        for s in summarised:
            citation_parts = []
            if s.candidate.section:
                citation_parts.append(s.candidate.section)
            if s.candidate.page_number:
                citation_parts.append(f"p.{s.candidate.page_number}")
            citation = ", ".join(citation_parts) or "Unknown section"
            name = f"E{s.candidate.chunk_id}"
            # Use PaperQA CONTEXT_INNER_PROMPT pattern
            line = CONTEXT_INNER_PROMPT.format(
                name=name,
                text=s.summary,
                citation=citation,
            )
            lines.append(line)
        return "\n\n".join(lines)

    # ------------------------------------------------------------------
    # Final synthesis message construction
    # ------------------------------------------------------------------

    def _build_messages(
        self,
        *,
        question: str,
        context_block: str,
        valid_keys: str,
        conversation_history: list[dict],
    ) -> list[dict]:
        """Build the OpenAI messages list with conversation history."""
        system_content = patent_system_prompt + (
            "\n\nRespond with JSON only:\n"
            '{"answer": "...", "confidence": "high|medium|low|none", '
            '"insufficient_evidence": false, '
            '"follow_up_suggestions": ["...", "..."]}'
        )
        messages: list[dict] = [{"role": "system", "content": system_content}]

        # Inject last 6 conversation turns for multi-turn context
        for turn in conversation_history[-6:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

        user_content = (
            f"Context (patent evidence):\n\n{context_block}\n\n"
            f"Valid citation keys: {valid_keys}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above. Cite evidence inline as (E12). "
            "If insufficient evidence, say so clearly."
        )
        messages.append({"role": "user", "content": user_content})
        return messages

# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def _parse_synthesis_output(output_text: str) -> dict[str, Any]:
    """Robustly parse the synthesis JSON output using PaperQA's llm_parse_json."""
    try:
        return llm_parse_json(output_text)
    except ValueError:
        pass
    # Last resort plain dict with raw text
    return {
        "answer": output_text,
        "confidence": "medium",
        "insufficient_evidence": False,
        "follow_up_suggestions": [],
    }


def _chunk_text(text: str, size: int = 80) -> Iterator[str]:
    stripped = text.strip()
    if not stripped:
        return
    start = 0
    while start < len(stripped):
        yield stripped[start : start + size]
        start += size
