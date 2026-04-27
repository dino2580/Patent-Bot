"""Patent-aware chunker.

Implements structural + recursive text splitting tuned for patent documents.
Inspired by Verba's configurable chunking strategies and the best-practice
recommendation to respect patent section boundaries before splitting by size.

Key design decisions (from research):
- Split first on patent section boundaries (structural)
- Within each section, split on paragraph breaks (\\n\\n)
- If a paragraph exceeds max_tokens, recursively split on sentences
- Target 256–512 tokens per chunk with ~50 token overlap
- Prepend section metadata to every chunk for contextual enrichment
  (best practice adopted from PaperQA context building)
- Claim chunks are atomic — one chunk per claim
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class PatentChunk:
    text: str
    section: str
    page_number: int | None
    chunk_index: int
    block_type: str = "text"
    claim_number: int | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def contextual_text(self) -> str:
        """Text prefixed with section metadata for embedding (contextual enrichment)."""
        prefix = f"[{self.section}"
        if self.page_number:
            prefix += f", p.{self.page_number}"
        if self.claim_number:
            prefix += f", Claim {self.claim_number}"
        prefix += "] "
        return prefix + self.text


# ---------------------------------------------------------------------------
# Constants — tuned for all-MiniLM-L6-v2 (256-token window)
# ---------------------------------------------------------------------------

_MAX_CHARS = 1800   # ≈ 400 tokens at ~4.5 chars/token
_OVERLAP_CHARS = 220  # ≈ 50 tokens overlap
_MIN_CHUNK_CHARS = 80  # Don't emit trivially short chunks

# Patent section header patterns
_SECTION_PATTERNS = [
    (r"(?:^|\n)(?:ABSTRACT|Abstract)\s*\n", "Abstract"),
    (r"(?:^|\n)(?:BACKGROUND|Background(?:\s+of\s+(?:the\s+)?(?:Invention|Art))?)\s*\n", "Background"),
    (r"(?:^|\n)(?:SUMMARY|Summary(?:\s+of\s+(?:the\s+)?Invention)?)\s*\n", "Summary"),
    (r"(?:^|\n)(?:BRIEF\s+DESCRIPTION|Brief\s+Description)\s*(?:OF\s+(?:THE\s+)?DRAWINGS?)?\s*\n", "Brief Description"),
    (r"(?:^|\n)(?:DETAILED\s+DESCRIPTION|Detailed\s+Description)(?:\s+OF\s+(?:THE\s+)?(?:INVENTION|PREFERRED\s+EMBODIMENTS?))?\s*\n", "Detailed Description"),
    (r"(?:^|\n)(?:CLAIMS?|Claims?)\s*\n", "Claims"),
    (r"(?:^|\n)(?:DESCRIPTION\s+OF\s+(?:THE\s+)?EMBODIMENTS?)\s*\n", "Description of Embodiments"),
    (r"(?:^|\n)(?:FIELD|Field(?:\s+of\s+(?:the\s+)?Invention)?)\s*\n", "Field"),
    (r"(?:^|\n)(?:INDUSTRIAL\s+APPLICABILITY|Industrial\s+Applicability)\s*\n", "Industrial Applicability"),
]

# Claim number detection
_CLAIM_HEADER_RE = re.compile(
    r"(?m)^\s*(?:Claim\s+)?(?:\(?(\d+)\)?)[\.\):]\s+"
)
_CLAIM_DEP_RE = re.compile(r"\b(?:claim|claims)\s+(\d+)\b", re.IGNORECASE)


class PatentChunker:
    """Patent-aware recursive text splitter.

    Verba-inspired configurable chunking with patent-specific structural splits.
    """

    def __init__(
        self,
        max_chars: int = _MAX_CHARS,
        overlap_chars: int = _OVERLAP_CHARS,
        min_chars: int = _MIN_CHUNK_CHARS,
    ) -> None:
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.min_chars = min_chars

    def chunk_document(
        self,
        blocks: list[dict],
    ) -> list[PatentChunk]:
        """Chunk a list of document blocks into PatentChunks.

        Args:
            blocks: List of dicts with keys: text, page_number, section,
                    block_type (from Docling/OCR pipeline).

        Returns:
            Ordered list of PatentChunk objects.
        """
        all_chunks: list[PatentChunk] = []
        chunk_index = 0
        current_section = "Detailed Description"

        for b in blocks:
            text = (b.get("text") or "").strip()
            page = b.get("page_number")
            btype = b.get("block_type", "text")
            section = self._resolve_section(b, current_section)

            if section != current_section:
                current_section = section

            if not text or len(text) < self.min_chars:
                continue

            # Claims section: split per claim atomically
            if section == "Claims" or btype == "claim":
                claim_chunks = self._split_claims(text, page, chunk_index)
                all_chunks.extend(claim_chunks)
                chunk_index += len(claim_chunks)
            else:
                # Structural paragraph split → recursive token split
                sub_chunks = self._split_text(
                    text,
                    section=section,
                    page=page,
                    block_type=btype,
                    start_index=chunk_index,
                )
                all_chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)

        return all_chunks

    # ------------------------------------------------------------------
    # Private methods
    # ------------------------------------------------------------------

    def _resolve_section(self, block: dict, current_section: str) -> str:
        """Resolve a block section using metadata first, then heading text, then context."""
        raw_section = (block.get("section") or "").strip()
        text = (block.get("text") or "").strip()

        if raw_section:
            return self._normalise_section(raw_section)

        detected = self._detect_section_from_text(text)
        if detected:
            return detected

        return current_section or "Detailed Description"

    def _normalise_section(self, raw: str) -> str:
        raw_upper = raw.upper()
        for _, canonical in _SECTION_PATTERNS:
            if canonical.upper() in raw_upper or raw_upper in canonical.upper():
                return canonical
        if "CLAIM" in raw_upper:
            return "Claims"
        if "ABSTRACT" in raw_upper:
            return "Abstract"
        if "BACKGROUND" in raw_upper:
            return "Background"
        if "SUMMARY" in raw_upper:
            return "Summary"
        return raw.strip() or "Detailed Description"

    def _detect_section_from_text(self, text: str) -> str | None:
        """Detect a section heading from the beginning of a text block."""
        if not text:
            return None
        for pattern, canonical in _SECTION_PATTERNS:
            if re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE):
                return canonical
        return None

    def _split_text(
        self,
        text: str,
        section: str,
        page: int | None,
        block_type: str,
        start_index: int,
    ) -> list[PatentChunk]:
        """Recursively split text: paragraphs → sentences → characters."""
        if len(text) <= self.max_chars:
            return [
                PatentChunk(
                    text=text,
                    section=section,
                    page_number=page,
                    chunk_index=start_index,
                    block_type=block_type,
                )
            ]

        # Try paragraph splits first
        paragraphs = re.split(r"\n\s*\n+", text)
        if len(paragraphs) > 1:
            return self._merge_splits(
                paragraphs, section, page, block_type, start_index
            )

        # Try sentence splits
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) > 1:
            return self._merge_splits(
                sentences, section, page, block_type, start_index
            )

        # Last resort: hard character split with overlap
        return self._hard_split(text, section, page, block_type, start_index)

    def _merge_splits(
        self,
        splits: list[str],
        section: str,
        page: int | None,
        block_type: str,
        start_index: int,
    ) -> list[PatentChunk]:
        """Greedily merge splits into max_chars chunks with overlap."""
        chunks: list[PatentChunk] = []
        current_parts: list[str] = []
        current_len = 0

        for part in splits:
            part = part.strip()
            if not part:
                continue
            if current_len + len(part) + 1 > self.max_chars and current_parts:
                chunk_text = " ".join(current_parts)
                if len(chunk_text) >= self.min_chars:
                    chunks.append(
                        PatentChunk(
                            text=chunk_text,
                            section=section,
                            page_number=page,
                            chunk_index=start_index + len(chunks),
                            block_type=block_type,
                        )
                    )
                # Overlap: keep last part(s) totalling up to overlap_chars
                overlap_parts: list[str] = []
                overlap_len = 0
                for p in reversed(current_parts):
                    if overlap_len + len(p) <= self.overlap_chars:
                        overlap_parts.insert(0, p)
                        overlap_len += len(p)
                    else:
                        break
                current_parts = overlap_parts
                current_len = overlap_len

            current_parts.append(part)
            current_len += len(part) + 1

        if current_parts:
            chunk_text = " ".join(current_parts).strip()
            if len(chunk_text) >= self.min_chars:
                chunks.append(
                    PatentChunk(
                        text=chunk_text,
                        section=section,
                        page_number=page,
                        chunk_index=start_index + len(chunks),
                        block_type=block_type,
                    )
                )
        return chunks

    def _hard_split(
        self,
        text: str,
        section: str,
        page: int | None,
        block_type: str,
        start_index: int,
    ) -> list[PatentChunk]:
        """Character-level split as last resort."""
        chunks: list[PatentChunk] = []
        start = 0
        while start < len(text):
            end = start + self.max_chars
            chunk_text = text[start:end].strip()
            if len(chunk_text) >= self.min_chars:
                chunks.append(
                    PatentChunk(
                        text=chunk_text,
                        section=section,
                        page_number=page,
                        chunk_index=start_index + len(chunks),
                        block_type=block_type,
                    )
                )
            next_start = end - self.overlap_chars
            start = next_start if next_start > start else start + 1
        return chunks

    def _split_claims(
        self, text: str, page: int | None, start_index: int
    ) -> list[PatentChunk]:
        """Split claims section into atomic per-claim chunks."""
        chunks: list[PatentChunk] = []
        matches = list(_CLAIM_HEADER_RE.finditer(text))

        if not matches:
            # Fallback: treat entire text as one claim block
            if len(text) >= self.min_chars:
                chunks.append(
                    PatentChunk(
                        text=text,
                        section="Claims",
                        page_number=page,
                        chunk_index=start_index,
                        block_type="claim",
                    )
                )
            return chunks

        for index, m in enumerate(matches):
            claim_num = int(m.group(1))
            start = m.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            claim_text = text[start:end].strip()
            if not claim_text or len(claim_text) < self.min_chars:
                continue

            # Detect dependency
            dep_match = _CLAIM_DEP_RE.search(claim_text)
            dependency = f" (depends on claim {dep_match.group(1)})" if dep_match else ""

            chunks.append(
                PatentChunk(
                    text=claim_text,
                    section="Claims",
                    page_number=page,
                    chunk_index=start_index + len(chunks),
                    block_type="claim",
                    claim_number=claim_num,
                    metadata={"dependency": dependency},
                )
            )

        return chunks
