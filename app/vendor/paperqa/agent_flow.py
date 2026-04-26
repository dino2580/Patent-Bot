"""Vendored PaperQA agent-flow constants (Apache-2.0).

Derived from paperqa/agents/main.py run_fake_agent lines 234-249: propose
searches, gather evidence, generate answer, then complete. Original license
copied to third_party/licenses/paper-qa-APACHE-2.0-LICENSE.
"""

from __future__ import annotations

PAPERQA_FAKE_AGENT_TOOL_SEQUENCE = (
    "propose_search_queries",
    "gather_evidence",
    "generate_answer",
    "complete",
)
