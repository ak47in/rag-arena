from __future__ import annotations

from .generation import ExtractiveGenerator, OpenAIGenerator
from .pipeline import AdvancedRAGPipeline, BaselineRAGPipeline
from .query_rewrite import HeuristicQueryRewriter
from .rerank import OverlapReranker
from .retrieval import DenseRetriever, HybridRetriever, LexicalRetriever
from .types import Document


def build_pipeline(mode: str, documents: list[Document], cfg: dict):
    retrieval_cfg = cfg.get("retrieval", {})
    generation_cfg = cfg.get("generation", {})
    top_k = int(cfg.get("top_k", 4))

    lexical = LexicalRetriever(
        documents=documents,
        k1=float(retrieval_cfg.get("k1", 1.5)),
        b=float(retrieval_cfg.get("b", 0.75)),
    )

    dense = None
    if retrieval_cfg.get("use_dense", False):
        dense = DenseRetriever(
            documents=documents,
            model_name=retrieval_cfg.get(
                "dense_model", "sentence-transformers/all-MiniLM-L6-v2"
            ),
        )

    if generation_cfg.get("provider", "extractive") == "openai":
        generator = OpenAIGenerator(
            model=generation_cfg.get("model", "gpt-4.1-mini"),
            input_cost_per_1k=float(generation_cfg.get("input_cost_per_1k", 0.0003)),
            output_cost_per_1k=float(generation_cfg.get("output_cost_per_1k", 0.0012)),
        )
    else:
        generator = ExtractiveGenerator()

    if mode == "baseline":
        return BaselineRAGPipeline(retriever=lexical, generator=generator, top_k=top_k)

    if mode == "advanced":
        retriever = HybridRetriever(
            lexical_retriever=lexical,
            dense_retriever=dense,
            alpha=float(retrieval_cfg.get("hybrid_alpha", 0.5)),
        )
        return AdvancedRAGPipeline(
            retriever=retriever,
            generator=generator,
            rewriter=HeuristicQueryRewriter() if cfg.get("use_query_rewrite", True) else None,
            reranker=OverlapReranker() if cfg.get("use_reranker", True) else None,
            top_k=top_k,
            multi_hop=bool(cfg.get("multi_hop", True)),
        )

    raise ValueError(f"Unsupported mode: {mode}")

