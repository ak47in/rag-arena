from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QAExample:
    question: str
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedChunk:
    doc_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RAGResult:
    question: str
    predicted_answer: str
    contexts: list[RetrievedChunk]
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    cost_usd: float
    pipeline_name: str

