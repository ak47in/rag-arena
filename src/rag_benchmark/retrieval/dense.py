from __future__ import annotations

import numpy as np

from ..types import Document, RetrievedChunk

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore[assignment]


class DenseRetriever:
    """Dense retriever using SentenceTransformers embeddings + cosine similarity."""

    def __init__(
        self, documents: list[Document], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        if SentenceTransformer is None:
            raise RuntimeError(
                "sentence-transformers is not installed or failed to import. "
                "Install dependencies from requirements.txt."
            )
        self.documents = documents
        self.model = SentenceTransformer(model_name)
        self.doc_embeddings = self.model.encode(
            [d.text for d in documents], normalize_embeddings=True
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = np.dot(self.doc_embeddings, q)
        top_idx = np.argsort(-sims)[:top_k]
        out: list[RetrievedChunk] = []
        for idx in top_idx:
            doc = self.documents[int(idx)]
            out.append(
                RetrievedChunk(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    score=float(sims[int(idx)]),
                    metadata=doc.metadata,
                )
            )
        return out

