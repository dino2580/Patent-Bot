from __future__ import annotations

import shutil
import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StoredDocument:
    path: Path
    sha256: str


class DocumentStore:
    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir

    @staticmethod
    def sha256(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def new_document_id(self) -> str:
        return f"doc_{uuid.uuid4().hex}"

    def document_dir(self, document_id: str) -> Path:
        return self.storage_dir / "documents" / document_id

    def artifact_dir(self, document_id: str) -> Path:
        return self.document_dir(document_id) / "artifacts"

    def save_original(self, document_id: str, filename: str, content: bytes) -> StoredDocument:
        document_dir = self.document_dir(document_id)
        document_dir.mkdir(parents=True, exist_ok=False)
        safe_name = _safe_filename(filename)
        original_path = document_dir / "original.pdf"
        original_path.write_bytes(content)
        (document_dir / "filename.txt").write_text(safe_name, encoding="utf-8")
        self.artifact_dir(document_id).mkdir(parents=True, exist_ok=True)
        return StoredDocument(path=original_path, sha256=self.sha256(content))

    def delete_document(self, document_id: str) -> None:
        document_dir = self.document_dir(document_id)
        if document_dir.exists():
            shutil.rmtree(document_dir)


def _safe_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("._")
    return cleaned or "document.pdf"
