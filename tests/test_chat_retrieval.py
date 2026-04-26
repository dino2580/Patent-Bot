from __future__ import annotations

from app.chat.retrieval import EvidenceCandidate, HybridEvidenceRetriever, route_question


def test_route_question_splits_patent_question_into_relevant_pipelines() -> None:
    routes = route_question("Compare claim 1 with FIG. 3 and explain sensor 102")

    assert routes == ["claims", "drawings", "reference_numerals", "comparison"]


def test_hybrid_retriever_prioritizes_claim_exact_matches() -> None:
    retriever = HybridEvidenceRetriever()
    candidates = [
        EvidenceCandidate(
            chunk_id=1,
            document_id="doc",
            page_number=1,
            section="abstract",
            block_type="paragraph",
            text="A widget has a sensor.",
            bbox=[0.0, 0.0, 1.0, 1.0],
            confidence=0.9,
            source="docling",
        ),
        EvidenceCandidate(
            chunk_id=2,
            document_id="doc",
            page_number=4,
            section="claims",
            block_type="claim",
            text="1. A widget comprising a housing and a sensor.",
            bbox=None,
            confidence=0.91,
            source="ocrmypdf",
        ),
    ]

    ranked = retriever.rank("What does claim 1 say about the sensor?", candidates)

    assert ranked[0].chunk_id == 2
    assert ranked[0].score > ranked[1].score
