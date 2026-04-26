"""Vendored from Future-House/paper-qa src/paperqa/utils.py (Apache-2.0).

Kept only the self-contained, dependency-free functions:
  - maybe_is_text         (entropy check for OCR quality)
  - extract_score         (parse relevance score from LLM text)
  - strip_citations       (remove stray citation artefacts from LLM output)
  - llm_parse_json        (robust JSON parser for LLM outputs — from core.py)
  - name_in_text          (word-boundary name search)
  - strings_similarity    (Jaccard word-set similarity)

Removed: httpx, pybtex, litellm, aviary, lmi imports (not in this project).
Original license in third_party/licenses/paper-qa-APACHE-2.0-LICENSE.
"""
# ruff: noqa: E501
from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from collections import Counter
from typing import Any

logger = logging.getLogger(__name__)

MAX_TEXT_ENTROPY = 8.0


def name_in_text(name: str, text: str) -> bool:
    sname = name.strip()
    pattern = rf"\b({re.escape(sname)})\b(?!\w)"
    return bool(re.search(pattern, text))


def maybe_is_text(s: str, thresh: float = 2.5) -> bool:
    """Calculate string entropy to discard OCR noise.

    PDF parsing sometimes represents horizontal distances between words on title
    pages and in tables with spaces, which should not be included in this
    calculation.  From PaperQA utils.py unchanged.
    """
    if not s:
        return False
    s_wo_spaces = s.replace(" ", "")
    if not s_wo_spaces:
        return False
    counts = Counter(s_wo_spaces)
    entropy = 0.0
    length = len(s_wo_spaces)
    for count in counts.values():
        p = count / length
        entropy += -p * math.log2(p)
    return MAX_TEXT_ENTROPY > entropy > thresh


def strings_similarity(s1: str, s2: str, case_insensitive: bool = True) -> float:
    """Jaccard word-set similarity between two strings."""
    if not s1 or not s2:
        return 0.0
    ss1 = set(s1.lower().split()) if case_insensitive else set(s1.split())
    ss2 = set(s2.lower().split()) if case_insensitive else set(s2.split())
    return len(ss1.intersection(ss2)) / len(ss1.union(ss2))


def strip_citations(text: str) -> str:
    """Remove stray Author et al. (YYYY) / (author, year) citations from LLM output."""
    citation_regex = r"\b[\w\-]+\set\sal\.\s\([0-9]{4}\)|\((?:[^\)]*?[a-zA-Z][^\)]*?[0-9]{4}[^\)]*?)\)"
    return re.sub(citation_regex, "", text, flags=re.MULTILINE)


def extract_score(text: str) -> int:
    """Extract an integer relevance score 0-10 from LLM output text.

    From PaperQA utils.py — unchanged.  Used after evidence summarisation.
    """
    last_line = text.rsplit("\n", maxsplit=1)[-1]
    if (
        "n/a" in last_line.lower()
        or "not applicable" in text.lower()
        or "not relevant" in text.lower()
    ):
        return 0

    score = re.search(r"[sS]core[:is\s]+([0-9]+)", text)
    if not score:
        score = re.search(r"\(([0-9])\w*\/", text)
    if not score:
        score = re.search(r"([0-9]+)\w*\/", text)
    if score:
        s = int(score.group(1))
        if s > 10:
            s = int(s / 10)
        return s
    last_few = text[-15:]
    scores = re.findall(r"([0-9]+)", last_few)
    if scores:
        s = int(scores[-1])
        if s > 10:
            s = int(s / 10)
        return s
    raise ValueError(f"Failed to extract score from text {text!r}.")


def llm_parse_json(text: str) -> dict[str, Any]:
    """Robustly parse JSON from LLM output. From PaperQA core.py — unchanged.

    Handles markdown code fences, reasoning-model <think> tags, fraction scores,
    missing commas, trailing commas, and nested quote issues.
    """
    # Remove <think> tags for reasoning models
    ptext = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Strip markdown ```json fences
    ptext = ptext.split("```json")[-1].split("```")[0]
    # Fix raw fractions in relevance_score
    ptext = re.sub(
        r'"relevance_score"\s*:\s*(\d+)/(\d+)',
        lambda m: f'"relevance_score": {round(int(m.group(1)) / int(m.group(2)) * 10)}',
        ptext,
    )
    # Wrap non-JSON text
    if "{" not in ptext and "}" not in ptext:
        ptext = json.dumps({"summary": ptext})

    ptext = ("{" + ptext.split("{", 1)[-1]).rsplit("}", 1)[0] + "}"

    def escape_newlines(match: re.Match) -> str:
        return match.group(0).replace("\n", "\\n")

    ptext = re.sub(r'"(?:[^"\\]|\\.)*"', escape_newlines, ptext)
    ptext = re.sub(r'\\([^"\\/bfnrtu])', r"\\\\\\1", ptext)

    def fraction_replacer(match: re.Match) -> str:
        key = match.group(1)
        if match.group(2) and match.group(3):
            numerator, denominator = int(match.group(2)), int(match.group(3))
        elif match.group(4) and match.group(5):
            numerator, denominator = int(match.group(4)), int(match.group(5))
        else:
            return match.group(0)
        return f"{key}{round(numerator / denominator * 10)}"

    ptext = re.sub(
        r'("\s*(?:relevance|score)[\w\s\-]*"\s*:\s*)(?:"(\d+)\s*/\s*(\d+)"|(\d+)\s*/\s*(\d+))',
        fraction_replacer,
        ptext,
    )
    # Fix missing commas, trailing commas
    ptext = re.sub(r'(?<=[}\]0-9"])\s*(?="[^"\\]*"\s*:)', ", ", ptext)
    ptext = re.sub(r",\s*,+", ",", ptext)
    ptext = re.sub(r",\s*}", "}", ptext)
    ptext = re.sub(r"\{\s*,", "{", ptext)

    try:
        data = json.loads(ptext)
    except json.JSONDecodeError as e:
        if "summary" in ptext and '"relevance_score"' in ptext:
            summary_match = re.search(
                r'"summary"\s*:\s*"(.*?)",\s*"relevance_score"', ptext, re.DOTALL
            )
            score_match = re.search(r'"relevance_score"\s*:\s*"?(\d+)"?', ptext)
            if summary_match and score_match:
                return {
                    "summary": summary_match.group(1).replace(r"\'", "'"),
                    "relevance_score": int(score_match.group(1)),
                }
        raise ValueError(f"Failed to load JSON from text {text!r}.") from e

    # Normalise key names
    for key in list(data):
        if re.search(r"relevance|score", key, re.IGNORECASE):
            data["relevance_score"] = data.pop(key)

    if "relevance_score" in data and not isinstance(data["relevance_score"], int):
        try:
            data["relevance_score"] = round(float(data["relevance_score"]))
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Failed to extract 'relevance_score' of {data['relevance_score']!r}"
                " to an integer."
            ) from exc

    return data
