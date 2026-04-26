"""Vendored from HKUDS/RAG-Anything raganything/prompt.py (MIT).

Kept: PromptRegistry class (atomic snapshot swapping), PROMPTS registry,
      and the vision/table/equation/query prompt templates.
Added: patent-specific prompts that extend the registry.
Original license in third_party/licenses/RAG-Anything-MIT-LICENSE.
"""
# mypy: ignore-errors
# ruff: noqa: E501
from __future__ import annotations

from collections.abc import ItemsView, Iterator, KeysView, ValuesView
from typing import Any


class PromptRegistry:
    """Stable prompt container with atomic snapshot swapping.

    Readers keep a reference to this object, while language switches replace the
    underlying prompt dictionary in one step via :meth:`swap`.

    From RAG-Anything raganything/prompt.py — unchanged.
    """

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}

    def swap(self, prompts: dict[str, Any]) -> None:
        """Atomically replace the active prompt snapshot."""
        self._data = dict(prompts)

    def snapshot(self) -> dict[str, Any]:
        """Return a copy of the active prompt set."""
        return dict(self._data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def keys(self) -> KeysView[str]:
        return self._data.keys()

    def items(self) -> ItemsView[str, Any]:
        return self._data.items()

    def values(self) -> ValuesView[Any]:
        return self._data.values()

    def __repr__(self) -> str:
        return f"PromptRegistry({self._data!r})"


# ---------------------------------------------------------------------------
# Global registry — populated below (RAG-Anything pattern)
# ---------------------------------------------------------------------------

PROMPTS = PromptRegistry()

# System prompts (from RAG-Anything, unchanged)
PROMPTS["IMAGE_ANALYSIS_SYSTEM"] = (
    "You are an expert image analyst. Provide detailed, accurate descriptions."
)
PROMPTS["TABLE_ANALYSIS_SYSTEM"] = (
    "You are an expert data analyst. Provide detailed table analysis with specific insights."
)
PROMPTS["EQUATION_ANALYSIS_SYSTEM"] = (
    "You are an expert mathematician. Provide detailed mathematical analysis."
)

# Image analysis prompt (from RAG-Anything, unchanged)
PROMPTS["vision_prompt"] = """\
Please analyze this image in detail and provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive and detailed visual description of the image:\n\
    - Describe overall composition and layout\n\
    - Identify all objects, text, and visual elements\n\
    - Explain relationships between elements\n\
    - Include technical details if relevant (charts, diagrams, etc.)\n\
    - Always use specific names instead of pronouns",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "image",
        "summary": "concise summary of the image content (max 100 words)"
    }}
}}

Additional context:
- Image Path: {image_path}
- Captions: {captions}
- Footnotes: {footnotes}

Focus on providing accurate, detailed visual analysis useful for knowledge retrieval.\
"""

# Table analysis prompt (from RAG-Anything, unchanged)
PROMPTS["table_prompt"] = """\
Please analyze this table content and provide a JSON response with the following structure:

{{
    "detailed_description": "A comprehensive analysis of the table including:\n\
    - Table structure and organization\n\
    - Column headers and their meanings\n\
    - Key data points, patterns, and trends\n\
    - Relationships between data elements\n\
    - Significance of the data presented\n\
    Always use specific names and values instead of general references.",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "table",
        "summary": "concise summary of the table's purpose and key findings (max 100 words)"
    }}
}}

Table Information:
Image Path: {table_img_path}
Caption: {table_caption}
Body: {table_body}
Footnotes: {table_footnote}\
"""

# Equation analysis prompt (from RAG-Anything, unchanged)
PROMPTS["equation_prompt"] = """\
Please analyze this mathematical equation and provide a JSON response:

{{
    "detailed_description": "Analysis including:\n\
    - Mathematical meaning and interpretation\n\
    - Variables and their definitions\n\
    - Operations and functions used\n\
    - Application domain and significance\n\
    Always use specific mathematical terminology.",
    "entity_info": {{
        "entity_name": "{entity_name}",
        "entity_type": "equation",
        "summary": "concise summary of the equation's purpose (max 100 words)"
    }}
}}

Equation: {equation_text}
Format: {equation_format}\
"""

# Query helper prompts (from RAG-Anything, unchanged)
PROMPTS["QUERY_IMAGE_DESCRIPTION"] = (
    "Briefly describe the main content, key elements, and important information in this image."
)
PROMPTS["QUERY_TABLE_ANALYSIS"] = (
    "Analyze the main content, structure, and key information of this table:\n\n"
    "Table data: {table_data}\nCaption: {table_caption}\n\n"
    "Summarize the main content, data characteristics, and important findings."
)
PROMPTS["QUERY_EQUATION_ANALYSIS"] = (
    "Explain the meaning and purpose of this formula:\n\n"
    "LaTeX: {latex}\nCaption: {equation_caption}\n\n"
    "Briefly explain the mathematical meaning and application scenarios."
)
PROMPTS["QUERY_ENHANCEMENT_SUFFIX"] = (
    "\n\nPlease provide a comprehensive answer based on the user query "
    "and the provided multimodal content information."
)

# ---------------------------------------------------------------------------
# Patent-specific extensions (our additions on top of RAG-Anything registry)
# ---------------------------------------------------------------------------

PROMPTS["PATENT_FIGURE_ANALYSIS"] = """\
You are analyzing a figure from a patent document. Provide a detailed description that would
help answer technical questions about the invention.

Include:
- What the figure depicts (apparatus, method, graph, schematic, etc.)
- Key components labeled with their reference numerals (e.g. "element 102")
- Relationships and connections between components
- What aspect of the invention this figure illustrates
- Any measurements, scales, or quantitative information shown

Context: {context}
Figure: {image_path}
Caption: {captions}
Answer in plain technical language suitable for a patent analyst.\
"""

PROMPTS["PATENT_CLAIM_CHUNK"] = (
    "[Patent Claim {claim_number}]{dependency} {text}"
)

PROMPTS["PATENT_SECTION_CHUNK"] = (
    "[{section}, p.{page}] {text}"
)
