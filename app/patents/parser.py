from __future__ import annotations

import re
from typing import Any

from app.ingestion.services import PatentParseResult

SECTION_PATTERNS = {
    "abstract": re.compile(r"\bABSTRACT\b", re.IGNORECASE),
    "background": re.compile(r"\bBACKGROUND\b", re.IGNORECASE),
    "summary": re.compile(r"\bSUMMARY\b", re.IGNORECASE),
    "brief_description_of_drawings": re.compile(
        r"\bBRIEF DESCRIPTION OF THE DRAWINGS\b",
        re.IGNORECASE,
    ),
    "detailed_description": re.compile(r"\bDETAILED DESCRIPTION\b", re.IGNORECASE),
    "claims": re.compile(r"\bCLAIMS\b", re.IGNORECASE),
}


class PatentParser:
    def parse(self, text_by_page: dict[int, str]) -> PatentParseResult:
        sections = _extract_sections(text_by_page)
        claims = _extract_claims(text_by_page)
        figures = _extract_figures(text_by_page)
        reference_numerals = _extract_reference_numerals(text_by_page)
        return PatentParseResult(
            sections=sections,
            claims=claims,
            figures=figures,
            reference_numerals=reference_numerals,
        )


def _extract_sections(text_by_page: dict[int, str]) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    for page_number, text in text_by_page.items():
        matches = sorted(
            [
                (name, match.start(), match.group(0))
                for name, pattern in SECTION_PATTERNS.items()
                if (match := pattern.search(text))
            ],
            key=lambda item: item[1],
        )
        for index, (name, start, heading) in enumerate(matches):
            end = matches[index + 1][1] if index + 1 < len(matches) else len(text)
            sections.append(
                {
                    "type": name,
                    "heading": heading.upper(),
                    "page_number": page_number,
                    "text": text[start:end].strip(),
                }
            )
    return sections


def _extract_claims(text_by_page: dict[int, str]) -> list[dict[str, Any]]:
    combined = "\n".join(text_by_page[page] for page in sorted(text_by_page))
    claim_matches = list(re.finditer(r"(?m)(?:^|\n)\s*(\d{1,3})\.\s+", combined))
    claims: list[dict[str, Any]] = []
    for index, match in enumerate(claim_matches):
        number = int(match.group(1))
        start = match.end()
        end = claim_matches[index + 1].start() if index + 1 < len(claim_matches) else len(combined)
        text = combined[start:end].strip()
        depends_on = [
            int(value)
            for value in re.findall(r"\bclaim\s+(\d{1,3})\b", text, re.IGNORECASE)
        ]
        claims.append({"number": number, "text": text, "depends_on": sorted(set(depends_on))})
    return claims


def _extract_figures(text_by_page: dict[int, str]) -> list[dict[str, Any]]:
    figures: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for page_number, text in text_by_page.items():
        for match in re.finditer(r"\bFIGS?\.\s*\d+[A-Z]?\b", text, re.IGNORECASE):
            figure = match.group(0).upper().replace("FIGS.", "FIG.")
            key = (figure, page_number)
            if key not in seen:
                figures.append({"figure": figure, "page_number": page_number})
                seen.add(key)
    return figures


def _extract_reference_numerals(text_by_page: dict[int, str]) -> list[dict[str, Any]]:
    numerals: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    pattern = re.compile(r"\b([A-Za-z][A-Za-z -]{1,40}?)\s+(\d{2,5})\b")
    for page_number, text in text_by_page.items():
        for match in pattern.finditer(text):
            label = match.group(1).strip().split()[-1].lower()
            number = match.group(2)
            key = (number, page_number, label)
            if key not in seen:
                numerals.append({"number": number, "page_number": page_number, "text": label})
                seen.add(key)
    return numerals
