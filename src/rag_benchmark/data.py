from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from .types import Document, QAExample


def load_documents_jsonl(path: str | Path) -> list[Document]:
    path = Path(path)
    docs: list[Document] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            docs.append(
                Document(
                    doc_id=str(row.get("doc_id", i)),
                    text=row["text"],
                    metadata=row.get("metadata", {}),
                )
            )
    return docs


def load_qa_jsonl(path: str | Path) -> list[QAExample]:
    path = Path(path)
    rows: list[QAExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                QAExample(
                    question=row["question"],
                    answer=row["answer"],
                    metadata=row.get("metadata", {}),
                )
            )
    return rows


def load_qa_jsonl_bytes(raw: bytes) -> list[QAExample]:
    rows: list[QAExample] = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(
            QAExample(
                question=row["question"],
                answer=row["answer"],
                metadata=row.get("metadata", {}),
            )
        )
    return rows


def load_documents_from_uploads(files: list[tuple[str, bytes]]) -> list[Document]:
    """Build in-memory documents from uploaded TXT/PDF files."""
    docs: list[Document] = []
    for i, (filename, raw) in enumerate(files):
        lower = filename.lower()
        if lower.endswith(".txt"):
            text = raw.decode("utf-8")
            if text.strip():
                docs.append(
                    Document(
                        doc_id=f"upload_{i}",
                        text=text,
                        metadata={"source_file": filename, "file_type": "txt"},
                    )
                )
        elif lower.endswith(".pdf"):
            reader = PdfReader(BytesIO(raw))
            for page_idx, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if not text:
                    continue
                docs.append(
                    Document(
                        doc_id=f"upload_{i}_page_{page_idx + 1}",
                        text=text,
                        metadata={
                            "source_file": filename,
                            "file_type": "pdf",
                            "page": page_idx + 1,
                        },
                    )
                )
        else:
            raise ValueError(f"Unsupported file type for '{filename}'. Use .txt or .pdf")
    return docs


def chunk_documents(
    documents: list[Document], chunk_size_words: int = 120, overlap_words: int = 30
) -> list[Document]:
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be > 0")
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be < chunk_size_words")

    chunked: list[Document] = []
    step = chunk_size_words - overlap_words
    for doc in documents:
        words = doc.text.split()
        if len(words) <= chunk_size_words:
            chunked.append(doc)
            continue
        for start in range(0, len(words), step):
            end = start + chunk_size_words
            text = " ".join(words[start:end]).strip()
            if not text:
                continue
            chunked.append(
                Document(
                    doc_id=f"{doc.doc_id}_chunk_{start}",
                    text=text,
                    metadata={**doc.metadata, "parent_doc_id": doc.doc_id},
                )
            )
            if end >= len(words):
                break
    return chunked
