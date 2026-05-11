from __future__ import annotations

from ..types import RetrievedChunk


class HybridRetriever:
    """Weighted fusion between lexical and dense retrieval results."""

    def __init__(self, lexical_retriever, dense_retriever=None, alpha: float = 0.5):
        self.lexical_retriever = lexical_retriever
        self.dense_retriever = dense_retriever
        self.alpha = alpha

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        lexical = self.lexical_retriever.retrieve(query, top_k=top_k * 2)
        if self.dense_retriever is None:
            return lexical[:top_k]

        dense = self.dense_retriever.retrieve(query, top_k=top_k * 2)
        score_map: dict[str, RetrievedChunk] = {}

        def _norm(items: list[RetrievedChunk]) -> dict[str, float]:
            if not items:
                return {}
            vals = [x.score for x in items]
            min_v, max_v = min(vals), max(vals)
            if max_v == min_v:
                return {x.doc_id: 1.0 for x in items}
            return {x.doc_id: (x.score - min_v) / (max_v - min_v) for x in items}

        l_norm = _norm(lexical)
        d_norm = _norm(dense)

        for item in lexical:
            score_map[item.doc_id] = RetrievedChunk(
                doc_id=item.doc_id,
                text=item.text,
                score=self.alpha * l_norm.get(item.doc_id, 0.0),
                metadata=item.metadata,
            )
        for item in dense:
            if item.doc_id not in score_map:
                score_map[item.doc_id] = RetrievedChunk(
                    doc_id=item.doc_id,
                    text=item.text,
                    score=(1 - self.alpha) * d_norm.get(item.doc_id, 0.0),
                    metadata=item.metadata,
                )
            else:
                score_map[item.doc_id].score += (1 - self.alpha) * d_norm.get(
                    item.doc_id, 0.0
                )

        merged = sorted(score_map.values(), key=lambda x: x.score, reverse=True)
        return merged[:top_k]

