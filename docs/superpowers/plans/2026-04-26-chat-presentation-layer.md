# Chat Presentation Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the separate evidence inspector with a single chat-first UI that renders PaperQA-style grounded answers, patent citations, reactions, compounds, and source evidence in one complete conversation area.

**Architecture:** Keep retrieval, chunking, and synthesis as the backend truth, but add a UI presentation layer that converts the response into a structured chat payload before it reaches the browser. The frontend should render one transcript area with inline citations, expandable reaction/compound cards, and compact source references, while the old right-side evidence inspector is removed.

**Tech Stack:** FastAPI, SQLAlchemy, SQLite, vanilla JS, CSS, PaperQA-vendored prompts/utilities, existing patent OCR/indexing pipeline.

---

### Task 1: Define a server-side chat presentation model

**Files:**
- Create: `app/chat/presentation.py`
- Modify: `app/chat/service.py`
- Test: `tests/test_chat_presentation.py`

- [ ] **Step 1: Write the failing test**

```python
from app.chat.presentation import build_chat_presentation
from app.chat.retrieval import EvidenceCandidate
from app.chat.synthesis import ChatSynthesisResult


def test_build_chat_presentation_includes_answer_citations_and_cards():
    synthesis = ChatSynthesisResult(
        answer="The patent describes a CO2 hydrogenation process. (E12)",
        confidence="high",
        insufficient_evidence=False,
        model="gpt-5.4-mini",
        follow_up_suggestions=["Check claim 1"],
    )
    evidence = [
        EvidenceCandidate(
            chunk_id=12,
            document_id="doc",
            page_number=6,
            section="Detailed Description",
            block_type="page_text",
            text="Formula 2: CO2 + H2 -> CO + H2O.",
            bbox=None,
            confidence=0.9,
            source="chunker",
            score=0.92,
        )
    ]

    presentation = build_chat_presentation(
        question="What are the reactions?",
        synthesis=synthesis,
        evidence=evidence,
        routes=["chemistry"],
    )

    assert presentation["answer"]["text"] == synthesis.answer
    assert presentation["answer"]["citations"] == ["E12"]
    assert presentation["answer"]["mode"] == "chemistry"
    assert presentation["reactions"]
    assert presentation["evidence"]
    assert presentation["inspector"] is None
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest -q tests/test_chat_presentation.py -v`
Expected: fail because `build_chat_presentation` does not exist yet.

- [ ] **Step 3: Write the minimal implementation**

```python
import re
from dataclasses import dataclass


_CITATION_RE = re.compile(r"\(E(\d+)\)")


@dataclass(frozen=True)
class ChatPresentation:
    answer: dict
    reactions: list[dict]
    compounds: list[dict]
    evidence: list[dict]
    inspector: None = None


def build_chat_presentation(*, question, synthesis, evidence, routes):
    return {
        "answer": {
            "text": synthesis.answer,
            "citations": [f"E{n}" for n in _CITATION_RE.findall(synthesis.answer)],
            "mode": "chemistry" if "chemistry" in routes else "general",
        },
        "reactions": [],
        "compounds": [],
        "evidence": [item.to_public_dict() for item in evidence],
        "inspector": None,
    }
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest -q tests/test_chat_presentation.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/chat/presentation.py app/chat/service.py tests/test_chat_presentation.py
git commit -m "feat: add chat presentation model"
```

### Task 2: Make synthesis output paperqa-like but UI-friendly

**Files:**
- Modify: `app/chat/synthesis.py`
- Modify: `app/vendor/paperqa/prompts.py`
- Test: `tests/test_chat_presentation.py`

- [ ] **Step 1: Write the failing test**

```python
def test_general_answers_do_not_force_patent_headings():
    synthesis = ChatSynthesisResult(
        answer="The patent supports a sensor-equipped widget. (E2)",
        confidence="high",
        insufficient_evidence=False,
        model="gpt-5.4-mini",
        follow_up_suggestions=[],
    )
    presentation = build_chat_presentation(
        question="What does claim 1 say?",
        synthesis=synthesis,
        evidence=[],
        routes=["claims"],
    )

    assert "### Main reactions" not in presentation["answer"]["text"]
    assert "### Conditions" not in presentation["answer"]["text"]
    assert presentation["answer"]["citations"] == ["E2"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest -q tests/test_chat_presentation.py::test_general_answers_do_not_force_patent_headings -v`
Expected: fail because current synthesis still adds patent-specific sectioning.

- [ ] **Step 3: Write the minimal implementation**

```python
from app.vendor.paperqa.prompts import patent_system_prompt


def _build_messages(...):
    system_content = patent_system_prompt + (
        "\n\nReturn concise grounded prose with inline citations."
        "\n- Do not force section headings unless the evidence explicitly supports them."
        "\n- Prefer one short answer paragraph and compact bullet evidence when needed."
        "\n- Keep reaction equations only when the evidence explicitly shows them."
    )
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest -q tests/test_chat_presentation.py::test_general_answers_do_not_force_patent_headings -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/chat/synthesis.py app/vendor/paperqa/prompts.py tests/test_chat_presentation.py
git commit -m "feat: simplify chat answer formatting"
```

### Task 3: Render reactions and compounds inside the chat transcript

**Files:**
- Modify: `app/static/app.js`
- Modify: `app/static/styles.css`
- Test: `tests/test_chat_presentation.py`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path


def test_frontend_shell_and_renderer_remove_the_inspector_panel():
    html = Path("app/static/index.html").read_text()
    js = Path("app/static/app.js").read_text()

    assert "inspector-panel" not in html
    assert "evidence-list" not in html
    assert "renderLatestEvidence" not in js
    assert "renderChatPresentation" in js
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest -q tests/test_chat_presentation.py::test_frontend_shell_and_renderer_remove_the_inspector_panel -v`
Expected: fail because the current frontend still contains the inspector panel and legacy evidence rendering.

- [ ] **Step 3: Write the minimal implementation**

```javascript
renderChatPresentation(messageEl, presentation) {
    const body = messageEl.querySelector('.message-body');
    const answer = marked.parse(this.formatAssistantMarkdown(presentation.answer.text));
    body.innerHTML = `
        <div class="msg-content">${answer}</div>
        <div class="presentation-sources">
            ${this.renderSourceCards(presentation)}
        </div>
    `;
    this.decorateRenderedMarkdown(body.querySelector('.msg-content'));
}

renderSourceCards(presentation) {
    const reactions = (presentation.reactions || []).map((reaction) => `
        <article class="reaction-card">
            <div class="reaction-card-title">${this.escapeHtml(reaction.label || 'Reaction')}</div>
            <pre class="reaction-block">${this.escapeHtml(reaction.equation || '')}</pre>
            <div class="reaction-citation">${this.escapeHtml(reaction.citation || '')}</div>
        </article>
    `).join('');
    const compounds = (presentation.compounds || []).map((compound) => `
        <span class="compound-chip">${this.escapeHtml(compound.name || 'Compound')}</span>
    `).join('');
    return `${reactions}${compounds}`;
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest -q tests/test_chat_presentation.py::test_frontend_shell_and_renderer_remove_the_inspector_panel -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/static/app.js app/static/styles.css tests/test_chat_presentation.py
git commit -m "feat: render patent chemistry cards in chat"
```

### Task 4: Remove the separate evidence inspector from the UI

**Files:**
- Modify: `app/static/index.html`
- Modify: `app/static/app.js`
- Modify: `app/static/styles.css`
- Test: `tests/test_chat_presentation.py`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path


def test_chat_layout_omits_evidence_inspector():
    html = Path("app/static/index.html").read_text()
    assert "Evidence Inspector" not in html
    assert "evidence-list" not in html
    assert "inspector-panel" not in html
    assert "messages-container" in html
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest -q tests/test_chat_presentation.py::test_chat_layout_omits_evidence_inspector -v`
Expected: fail because the current HTML still includes the inspector panel.

- [ ] **Step 3: Write the minimal implementation**

```html
<!-- Remove the right-side inspector entirely.
     Expand the chat column to full width.
     Keep a compact in-chat sources area instead of a separate panel. -->
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest -q tests/test_chat_presentation.py::test_chat_layout_omits_evidence_inspector -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/static/index.html app/static/app.js app/static/styles.css tests/test_chat_presentation.py
git commit -m "feat: remove separate evidence inspector"
```

### Task 5: Wire the API to serve the new chat presentation payload

**Files:**
- Modify: `app/api/chat.py`
- Modify: `app/chat/service.py`
- Modify: `app/db/models.py`
- Test: `tests/test_chat_api.py`

- [ ] **Step 1: Write the failing test**

```python
def test_chat_message_returns_presentation_payload(client):
    response = client.post(
        "/chat/sessions/chat_1/messages",
        json={"message": "What are the main reactions?", "max_evidence": 5},
    )
    body = response.json()

    assert body["presentation"]["answer"]["text"]
    assert body["presentation"]["answer"]["citations"]
    assert body["presentation"]["inspector"] is None
    assert "reactions" in body["presentation"]
    assert "compounds" in body["presentation"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest -q tests/test_chat_api.py::test_chat_message_returns_presentation_payload -v`
Expected: fail because the endpoint returns the legacy shape only.

- [ ] **Step 3: Write the minimal implementation**

```python
from sqlalchemy import Text


# app/db/models.py
class ChatResponse(Base):
    ...
    presentation_json: Mapped[str] = mapped_column(Text, default="{}")


# app/chat/service.py
presentation = build_chat_presentation(
    question=message,
    synthesis=synthesis,
    evidence=evidence,
    routes=routes,
)
response = ChatResponse(
    ...,
    presentation_json=json.dumps(presentation),
)


# app/chat/service.py read paths
def _loads_json_dict(value: str | None) -> dict[str, object]:
    try:
        parsed = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


presentation = _loads_json_dict(response.presentation_json)
return ChatAnswer(..., presentation=presentation)
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest -q tests/test_chat_api.py::test_chat_message_returns_presentation_payload -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/api/chat.py app/chat/service.py app/db/models.py tests/test_chat_api.py
git commit -m "feat: return chat presentation payload"
```

### Task 6: Verify the complete chat flow end to end

**Files:**
- Test: `tests/test_chat_api.py`
- Test: `tests/test_chat_presentation.py`

- [ ] **Step 1: Add an end-to-end chat rendering regression**

```python
def test_chat_stream_renders_complete_conversation_without_inspector(client):
    response = client.post("/chat/sessions/chat_1/stream", json={"message": "Show the reaction list", "max_evidence": 5})
    assert response.status_code == 200
    assert "Evidence Inspector" not in response.text
```

- [ ] **Step 2: Run the end-to-end test**

Run: `pytest -q tests/test_chat_api.py tests/test_chat_presentation.py -v`
Expected: PASS.

- [ ] **Step 3: Final smoke check**

Run:

```bash
python -m compileall app
pytest -q tests/test_chat_api.py tests/test_chat_presentation.py
```

Expected: all touched tests pass, compileall succeeds.

- [ ] **Step 4: Commit**

```bash
git add app tests docs/superpowers/plans/2026-04-26-chat-presentation-layer.md
git commit -m "feat: unify patent chemistry chat presentation"
```

### Task 7: Self-review the plan before execution

**Files:**
- Review: `docs/superpowers/plans/2026-04-26-chat-presentation-layer.md`

- [ ] **Step 1: Check scope coverage**

Confirm the plan covers:
```text
PaperQA-style answer formatting
Patent chemistry reaction display
Compound display
In-chat citations and evidence references
Removal of the separate evidence inspector
UI-only scope
```

- [ ] **Step 2: Check for placeholders**

Search the plan for:
placeholder markers, undefined helper names, or vague instructions.

- [ ] **Step 3: Check type and naming consistency**

Confirm these names are used consistently across the plan:
```text
build_chat_presentation
renderChatPresentation
presentation
answer
reactions
compounds
evidence
inspector
```

- [ ] **Step 4: Ask the user to review the plan**

Present the saved plan path and wait for approval before implementation.
