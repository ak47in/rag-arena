from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from ..types import Document, RetrievedChunk

TOKEN_RE = re.compile(r"\b\w+\b")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class LexicalRetriever:
    """Simple BM25-style lexical retriever with no external dependencies."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.doc_freq: dict[str, int] = defaultdict(int)
        self.term_freqs: list[Counter[str]] = []
        self.doc_len: list[int] = []
        self.avg_doc_len: float = 0.0
        self._build()

    def _build(self) -> None:
        lengths = []
        for doc in self.documents:
            tokens = _tokenize(doc.text)
            tf = Counter(tokens)
            self.doc_tokens.append(tokens)
            self.term_freqs.append(tf)
            doc_unique = set(tokens)
            for t in doc_unique:
                self.doc_freq[t] += 1
            lengths.append(len(tokens))
        self.doc_len = lengths
        self.avg_doc_len = sum(lengths) / max(len(lengths), 1)

    def _idf(self, term: str) -> float:
        n_docs = len(self.documents)
        df = self.doc_freq.get(term, 0)
        return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        q_tokens = _tokenize(query)
        scores: list[tuple[int, float]] = []

        for idx, tf in enumerate(self.term_freqs):
            score = 0.0
            dlen = self.doc_len[idx]
            norm = self.k1 * (1 - self.b + self.b * dlen / max(self.avg_doc_len, 1e-9))
            for term in q_tokens:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf(term)
                score += idf * (f * (self.k1 + 1)) / (f + norm)
            scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        out: list[RetrievedChunk] = []
        for idx, score in scores[:top_k]:
            doc = self.documents[idx]
            out.append(
                RetrievedChunk(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    score=float(score),
                    metadata=doc.metadata,
                )
            )
        return out

