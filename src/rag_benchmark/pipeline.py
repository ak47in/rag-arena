from __future__ import annotations

import re
from time import perf_counter

from .generation import Generator
from .types import RAGResult, RetrievedChunk


def _extract_keywords(text: str, top_n: int = 4) -> str:
    tokens = re.findall(r"\b\w+\b", text.lower())
    filtered = [t for t in tokens if len(t) > 4]
    return " ".join(filtered[:top_n])


class BaselineRAGPipeline:
    def __init__(self, retriever, generator: Generator, top_k: int = 4):
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k

    def run(self, question: str) -> RAGResult:
        t0 = perf_counter()
        t_retrieval_start = perf_counter()
        contexts = self.retriever.retrieve(question, top_k=self.top_k)
        t_retrieval_end = perf_counter()

        t_generation_start = perf_counter()
        answer, cost = self.generator.generate(question, contexts)
        t_generation_end = perf_counter()
        t1 = perf_counter()

        return RAGResult(
            question=question,
            predicted_answer=answer,
            contexts=contexts,
            retrieval_time_ms=(t_retrieval_end - t_retrieval_start) * 1000,
            generation_time_ms=(t_generation_end - t_generation_start) * 1000,
            total_time_ms=(t1 - t0) * 1000,
            cost_usd=cost,
            pipeline_name="baseline_rag",
        )


class AdvancedRAGPipeline:
    def __init__(
        self,
        retriever,
        generator: Generator,
        rewriter=None,
        reranker=None,
        top_k: int = 4,
        multi_hop: bool = True,
    ):
        self.retriever = retriever
        self.generator = generator
        self.rewriter = rewriter
        self.reranker = reranker
        self.top_k = top_k
        self.multi_hop = multi_hop

    def _retrieve_once(self, query: str) -> list[RetrievedChunk]:
        candidates = self.retriever.retrieve(query, top_k=self.top_k * 2)
        if self.reranker is not None:
            candidates = self.reranker.rerank(query, candidates, top_k=self.top_k)
        else:
            candidates = candidates[: self.top_k]
        return candidates

    def run(self, question: str) -> RAGResult:
        t0 = perf_counter()
        query = self.rewriter.rewrite(question) if self.rewriter else question

        t_retrieval_start = perf_counter()
        first_hop = self._retrieve_once(query)
        contexts = first_hop

        if self.multi_hop and first_hop:
            expansion = _extract_keywords(first_hop[0].text)
            hop2_query = f"{query} {expansion}".strip()
            second_hop = self._retrieve_once(hop2_query)
            merged = {c.doc_id: c for c in contexts}
            for item in second_hop:
                if item.doc_id in merged:
                    merged[item.doc_id].score = max(merged[item.doc_id].score, item.score)
                else:
                    merged[item.doc_id] = item
            contexts = sorted(merged.values(), key=lambda x: x.score, reverse=True)[
                : self.top_k
            ]
        t_retrieval_end = perf_counter()

        t_generation_start = perf_counter()
        answer, cost = self.generator.generate(question, contexts)
        t_generation_end = perf_counter()
        t1 = perf_counter()

        return RAGResult(
            question=question,
            predicted_answer=answer,
            contexts=contexts,
            retrieval_time_ms=(t_retrieval_end - t_retrieval_start) * 1000,
            generation_time_ms=(t_generation_end - t_generation_start) * 1000,
            total_time_ms=(t1 - t0) * 1000,
            cost_usd=cost,
            pipeline_name="advanced_rag",
        )

