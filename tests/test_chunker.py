from __future__ import annotations

from app.ingestion.chunker import PatentChunker


def test_chunker_infers_section_from_heading_text_and_preserves_order() -> None:
    chunker = PatentChunker(min_chars=1)
    chunks = chunker.chunk_document(
        [
            {
                "text": (
                    "Claims\n"
                    "1. A widget comprising a sensor.\n"
                    "2. The widget of claim 1 wherein the sensor is optical.\n"
                ),
                "page_number": 3,
                "section": None,
                "block_type": "text",
            },
            {
                "text": (
                    "Detailed Description\n"
                    "The sensor is mounted on the housing and improves signal quality.\n"
                ),
                "page_number": 4,
                "section": None,
                "block_type": "text",
            },
        ]
    )

    assert [chunk.section for chunk in chunks] == [
        "Claims",
        "Claims",
        "Detailed Description",
    ]
    assert [chunk.claim_number for chunk in chunks[:2]] == [1, 2]
    assert [chunk.page_number for chunk in chunks] == [3, 3, 4]
    assert "sensor" in chunks[0].text.lower()

