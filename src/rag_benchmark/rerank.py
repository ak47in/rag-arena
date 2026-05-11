from __future__ import annotations

import re
from collections import Counter

from .types import RetrievedChunk

TOKEN_RE = re.compile(r"\b\w+\b")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class OverlapReranker:
    """Rerank by token overlap score between query and retrieved chunk text."""

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int = 5
    ) -> list[RetrievedChunk]:
        q_counts = Counter(_tokenize(query))
        scored: list[RetrievedChunk] = []
        for c in candidates:
            d_counts = Counter(_tokenize(c.text))
            overlap = sum((q_counts & d_counts).values())
            length_penalty = max(len(d_counts), 1) ** 0.5
            score = c.score + overlap / length_penalty
            scored.append(
                RetrievedChunk(
                    doc_id=c.doc_id,
                    text=c.text,
                    score=score,
                    metadata=c.metadata,
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]

