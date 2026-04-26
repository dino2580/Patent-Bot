from __future__ import annotations

from app.patents.parser import PatentParser


def test_patent_parser_extracts_sections_claim_dependencies_and_reference_numerals() -> None:
    parser = PatentParser()
    result = parser.parse(
        {
            1: """
            ABSTRACT
            A widget includes a sensor 102.

            SUMMARY
            The widget reduces latency.

            BRIEF DESCRIPTION OF THE DRAWINGS
            FIG. 1 illustrates a widget 100 having sensor 102.

            CLAIMS
            1. A widget comprising: a housing; and a sensor.
            2. The widget of claim 1, wherein the sensor is optical.
            """,
        }
    )

    assert {section["type"] for section in result.sections} >= {
        "abstract",
        "summary",
        "brief_description_of_drawings",
        "claims",
    }
    assert result.claims[0]["number"] == 1
    assert result.claims[1]["depends_on"] == [1]
    assert {"figure": "FIG. 1", "page_number": 1} in result.figures
    assert {"number": "102", "page_number": 1, "text": "sensor"} in result.reference_numerals
