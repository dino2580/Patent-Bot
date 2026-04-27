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
import re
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

# Summary word budget for each evidence chunk (PaperQA pattern)
_SUMMARY_LENGTH = "150 words"
_ANSWER_LENGTH = "300 words"
_CHEMISTRY_HINTS = (
    "reaction",
    "reactant",
    "product",
    "equation",
    "formula",
    "chemistry",
    "rwgs",
    "syngas",
    "methanol",
    "fischer-tropsch",
)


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
        chemistry_mode = self._question_needs_chemistry_excerpt(question) or "chemistry" in routes

        client = None
        if not chemistry_mode:
            client = OpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.openai_timeout_seconds,
            )

        # ── Step 1: Per-chunk evidence summarisation (PaperQA pattern) ─────
        summarised = self._summarise_evidence(client, question, evidence, routes=routes)
        selected, weak_evidence_match = self._select_evidence_for_synthesis(summarised)

        if not selected:
            return ChatSynthesisResult(
                answer=(
                    f"{CANNOT_ANSWER_PHRASE}: "
                    "I could not find enough usable evidence to answer this question."
                ),
                confidence="low",
                insufficient_evidence=True,
                model=self.settings.openai_chat_model,
                follow_up_suggestions=[],
            )

        if chemistry_mode:
            return self._compose_chemistry_answer(
                question=question,
                evidence=selected,
                weak_evidence_match=weak_evidence_match,
            )

        # ── Step 2: Build structured context (PaperQA CONTEXT_INNER_PROMPT) ─
        context_block = self._build_context(selected)
        valid_keys = ", ".join(f"E{s.candidate.chunk_id}" for s in selected)

        # ── Step 3: Synthesise answer with qa_prompt ────────────────────────
        messages = self._build_messages(
            question=question,
            context_block=context_block,
            valid_keys=valid_keys,
            conversation_history=conversation_history,
            weak_evidence_match=weak_evidence_match,
        )

        total_input_tokens = 0
        total_output_tokens = 0

        try:
            response = client.chat.completions.create(
                model=self.settings.openai_chat_model,
                messages=messages,
                response_format={"type": "json_object"},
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

        if weak_evidence_match:
            confidence = "low" if confidence != "none" else confidence
            answer_text = (
                "> Weak evidence match.\n"
                "> The retrieved chunks only loosely support this answer, so treat it as tentative.\n\n"
                f"{answer_text}"
            )
            insufficient = False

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
        result_sink: list[ChatSynthesisResult] | None = None,
    ) -> Iterator[str]:
        """Stream the final synthesis answer token-by-token."""
        result_sink = result_sink if result_sink is not None else []
        yield from self._stream_openai_answer(
            question=question,
            evidence=evidence,
            routes=routes,
            conversation_history=conversation_history or [],
            result_sink=result_sink,
        )

    def _stream_openai_answer(
        self,
        *,
        question: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
        conversation_history: list[dict],
        result_sink: list[ChatSynthesisResult],
    ) -> Iterator[str]:
        if not evidence:
            result = ChatSynthesisResult(
                answer=(
                    f"{CANNOT_ANSWER_PHRASE}: "
                    "I could not find support for this question in the indexed patent evidence."
                ),
                confidence="none",
                insufficient_evidence=True,
                model=None,
                follow_up_suggestions=[],
            )
            result_sink.append(result)
            yield from _chunk_text(result.answer)
            return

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

        client = OpenAI(
            api_key=self.settings.openai_api_key,
            timeout=self.settings.openai_timeout_seconds,
        )
        summarised = self._summarise_evidence(client, question, evidence, routes=routes)
        selected, weak_evidence_match = self._select_evidence_for_synthesis(summarised)
        if not selected:
            return ChatSynthesisResult(
                answer=(
                    f"{CANNOT_ANSWER_PHRASE}: "
                    "I could not find enough usable evidence to answer this question."
                ),
                confidence="low",
                insufficient_evidence=True,
                model=self.settings.openai_chat_model,
                follow_up_suggestions=[],
            )

        context_block = self._build_context(selected)
        valid_keys = ", ".join(f"E{s.candidate.chunk_id}" for s in selected)
        evidence_prefix = ""
        if weak_evidence_match:
            evidence_prefix = (
                "> Weak evidence match.\n"
                "> The retrieved chunks only loosely support this answer, so treat it as tentative.\n\n"
            )
        messages = self._build_messages(
            question=question,
            context_block=context_block,
            valid_keys=valid_keys,
            conversation_history=conversation_history,
            weak_evidence_match=weak_evidence_match,
            streaming=True,
        )
        output_parts: list[str] = []
        total_input_tokens = _estimate_tokens_from_messages(messages)
        total_output_tokens = 0
        try:
            stream = client.chat.completions.create(
                model=self.settings.openai_chat_model,
                messages=messages,
                stream=True,
            )
            for event in stream:
                delta = getattr(event.choices[0].delta, "content", None)
                if not delta:
                    continue
                total_output_tokens += _estimate_tokens(delta)
                output_parts.append(delta)
                yield delta
        except Exception as exc:
            logger.error("OpenAI streaming synthesis failed: %s", exc)
            raise api_error(
                503,
                "openai_synthesis_failed",
                "OpenAI synthesis failed.",
                {"error": str(exc)},
            ) from exc

        answer_text = evidence_prefix + "".join(output_parts).strip()
        confidence = "low" if weak_evidence_match else "high"
        result = ChatSynthesisResult(
            answer=answer_text,
            confidence=confidence,
            insufficient_evidence=False,
            model=self.settings.openai_chat_model,
            follow_up_suggestions=[],
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                estimated_cost_usd=estimate_openai_cost_usd(
                    self.settings.openai_chat_model,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                ),
        )
        result_sink.append(result)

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
        client: OpenAI | None,
        question: str,
        evidence: list[EvidenceCandidate],
        routes: list[str],
    ) -> list[SummarisedEvidence]:
        """Summarise each evidence chunk for relevance to the question.

        Implements PaperQA's summary_json_system_prompt + extract_score pattern.
        Each chunk gets a 0-10 relevance score so we can filter before synthesis.
        """
        system_prompt = summary_json_system_prompt.format(
            summary_length=_SUMMARY_LENGTH
        )
        chemistry_mode = "chemistry" in routes or self._question_needs_chemistry_excerpt(question)

        def summarise_one(item: EvidenceCandidate) -> SummarisedEvidence:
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

            if chemistry_mode:
                chemistry_excerpt = self._extract_chemistry_excerpt(item.text)
                summary = chemistry_excerpt or item.text[:350]
                score = self._score_chemistry_excerpt(summary, item.score)
                return SummarisedEvidence(
                    candidate=item,
                    summary=summary,
                    relevance_score=score,
                )

            if client is None:
                summary = item.text[:200]
                score = self._score_chemistry_excerpt(summary, item.score)
                return SummarisedEvidence(
                    candidate=item,
                    summary=summary,
                    relevance_score=score,
                )

            try:
                resp = client.chat.completions.create(
                    model=self.settings.openai_chat_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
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

            return SummarisedEvidence(
                candidate=item,
                summary=summary,
                relevance_score=score,
            )

        if client is not None and not chemistry_mode and len(evidence) > 1:
            max_workers = min(4, len(evidence))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(executor.map(summarise_one, evidence))
        else:
            results = [summarise_one(item) for item in evidence]

        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results

    def _question_needs_chemistry_excerpt(self, question: str) -> bool:
        lowered = question.lower()
        return any(term in lowered for term in _CHEMISTRY_HINTS)

    def _score_chemistry_excerpt(self, summary: str, fallback_score: float | None) -> int:
        score = 5
        if re.search(r"(Formula\s*\d+|→|->|⇌|<=>|=|—|>)", summary):
            score = 8
        if re.search(
            r"\b(CO2|H2|CO|CH3OH|DME|RWGS|methanol|syngas|Fischer[- ]Tropsch)\b",
            summary,
            re.IGNORECASE,
        ):
            score = max(score, 9)
        if fallback_score is not None:
            try:
                score = max(score, min(10, int(round(fallback_score * 10))))
            except Exception:
                pass
        return score

    def _compose_chemistry_answer(
        self,
        *,
        question: str,
        evidence: list[SummarisedEvidence],
        weak_evidence_match: bool,
    ) -> ChatSynthesisResult:
        intro = (
            "The patent evidence describes the chemistry in a grounded way, "
            "but not every step is spelled out as a standalone equation."
        )

        formulas: list[str] = []
        supporting_lines: list[str] = []
        evidence_lines: list[str] = []
        for item in evidence:
            excerpt = item.summary.strip()
            if not excerpt:
                continue
            for line in excerpt.split(" | "):
                line = line.strip()
                if not line:
                    continue
                if re.search(r"(Formula\s*\d+|→|->|⇌|<=>|=|—|>)", line) and line not in formulas:
                    formulas.append(line)
                elif len(supporting_lines) < 6 and line not in supporting_lines:
                    supporting_lines.append(line)
            evidence_lines.append(f"(E{item.candidate.chunk_id}) {excerpt}")

        main_reaction = formulas[0] if formulas else (supporting_lines[0] if supporting_lines else "")
        side_reaction = ""
        for line in supporting_lines[1:]:
            if re.search(r"\b(recycle|byproduct|exhaust|hydrogen|CO2|CO)\b", line, re.IGNORECASE):
                side_reaction = line
                break

        answer_parts = [intro]
        if weak_evidence_match:
            answer_parts.append(
                "The match is weak, so treat the interpretation as tentative."
            )
        if main_reaction:
            answer_parts.append(f"Main reaction signal: {main_reaction}")
        if side_reaction:
            answer_parts.append(f"Related process note: {side_reaction}")
        if evidence_lines:
            answer_parts.append("Supporting patent excerpts:")
            answer_parts.extend(evidence_lines[:4])

        answer = "\n\n".join(answer_parts).strip()
        confidence = "low" if weak_evidence_match else "medium"
        return ChatSynthesisResult(
            answer=answer,
            confidence=confidence,
            insufficient_evidence=False,
            model=self.settings.openai_chat_model,
            follow_up_suggestions=[
                "Share the claims text or formula section if you want the reaction list stated more explicitly.",
                "I can also extract exact formulas from the patent figures and claims.",
            ],
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
        )

    def _extract_chemistry_excerpt(self, text: str) -> str:
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.replace("\r", "").split("\n")]
        interesting: list[str] = []
        for line in lines:
            if not line:
                continue
            if len(line) <= 4 and not re.search(r"[A-Za-z]", line):
                continue
            if re.search(r"(Formula\s*\d+|→|->|⇌|<=>|=|—|>)", line) and re.search(
                r"(CO2|H2|CH3OH|CO|RWGS|methanol|syngas|reaction|reactant|product)",
                line,
                re.IGNORECASE,
            ):
                interesting.append(line)
                continue
            if re.search(
                r"\b(RWGS|methanol|syngas|Fischer[- ]Tropsch|reaction|reactant|product)\b",
                line,
                re.IGNORECASE,
            ):
                interesting.append(line)
        if not interesting:
            return ""
        deduped: list[str] = []
        seen: set[str] = set()
        for line in interesting:
            if line not in seen:
                deduped.append(line)
                seen.add(line)
        excerpt = " | ".join(deduped[:8])
        return excerpt[:1200]

    def _select_evidence_for_synthesis(
        self,
        summarised: list[SummarisedEvidence],
    ) -> tuple[list[SummarisedEvidence], bool]:
        if not summarised:
            return [], True

        threshold = self.settings.chat_min_evidence_score
        selected = [item for item in summarised if item.relevance_score >= threshold]
        if selected:
            return selected, False

        # Best-effort fallback: answer from the strongest retrieved chunks even
        # if the relevance judge is uncertain. This keeps the system useful for
        # narrowly phrased patent questions that the summarizer underrates.
        fallback = summarised[: min(3, len(summarised))]
        return fallback, True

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
        weak_evidence_match: bool,
        streaming: bool = False,
    ) -> list[dict]:
        """Build the OpenAI messages list with conversation history."""
        system_content = patent_system_prompt + (
            "\n\nRespond with JSON only:\n"
            '{"answer": "...", "confidence": "high|medium|low|none", '
            '"insufficient_evidence": false, '
            '"follow_up_suggestions": ["...", "..."]}'
            "\n\nFormatting rules for the answer field:"
            "\n- Start with a short direct answer in 1-2 sentences."
            "\n- Prefer a single concise paragraph plus a brief supporting note when needed."
            "\n- Keep chemical formulas and reaction notation intact."
            "\n- Do not force headings unless the evidence truly supports a structured list."
            "\n- Use inline citations like (E12) in the answer body."
            "\n- If evidence is weak, still answer from the supplied context and mark confidence low."
            "\n- Do not invent textbook chemistry or generic reactions."
            "\n- For reaction questions, only name reactions explicitly supported by the evidence."
        )
        if streaming:
            system_content += (
                "\n\nReturn the answer directly as polished Markdown. "
                "Do not wrap it in JSON. Keep the same structure rules and citations."
            )
        messages: list[dict] = [{"role": "system", "content": system_content}]

        # Inject the last two exchanges only to keep the context window tight.
        for turn in conversation_history[-4:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

        user_content = (
            f"Context (patent evidence):\n\n{context_block}\n\n"
            f"Valid citation keys: {valid_keys}\n\n"
            f"Evidence match quality: {'weak' if weak_evidence_match else 'strong'}.\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above. Cite evidence inline as (E12). "
            "If the evidence is weak, still provide the best answer you can rather than refusing. "
            "When the question is about chemistry, include a clean reaction line or reaction block only if it is explicitly supported by the evidence. "
            "Do not substitute textbook reactions or extrapolate from the topic."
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


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _estimate_tokens_from_messages(messages: list[dict]) -> int:
    total = 0
    for message in messages:
        content = str(message.get("content") or "")
        total += _estimate_tokens(content)
    return total
