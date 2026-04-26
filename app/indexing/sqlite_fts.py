from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from app.ingestion.services import CanonicalBlock


class SqliteFtsIndexer:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def index_document(self, document_id: str, blocks: list[CanonicalBlock]) -> int:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("DELETE FROM evidence_fts WHERE document_id = ?", (document_id,))
            rows = [
                (
                    document_id,
                    block.page_number,
                    block.section,
                    block.block_type,
                    block.text,
                    json.dumps(block.bbox) if block.bbox is not None else None,
                    block.confidence,
                    block.source,
                )
                for block in blocks
                if block.text.strip()
            ]
            connection.executemany(
                """
                INSERT INTO evidence_fts (
                    document_id,
                    page_number,
                    section,
                    block_type,
                    text,
                    bbox_json,
                    confidence,
                    source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return len(rows)

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT
                    document_id,
                    page_number,
                    section,
                    block_type,
                    text,
                    bbox_json,
                    confidence,
                    source
                FROM evidence_fts
                WHERE evidence_fts MATCH ?
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()
        return [
            {
                "document_id": row["document_id"],
                "page_number": row["page_number"],
                "section": row["section"],
                "block_type": row["block_type"],
                "text": row["text"],
                "bbox": json.loads(row["bbox_json"]) if row["bbox_json"] else None,
                "confidence": row["confidence"],
                "source": row["source"],
            }
            for row in rows
        ]

    def _init_schema(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
                    document_id UNINDEXED,
                    page_number UNINDEXED,
                    section UNINDEXED,
                    block_type UNINDEXED,
                    text,
                    bbox_json UNINDEXED,
                    confidence UNINDEXED,
                    source UNINDEXED
                )
                """
            )
