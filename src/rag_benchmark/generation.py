from __future__ import annotations

import os
import re
from typing import Protocol

from .types import RetrievedChunk

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]

TOKEN_RE = re.compile(r"\b\w+\b")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Generator(Protocol):
    def generate(self, question: str, contexts: list[RetrievedChunk]) -> tuple[str, float]:
        """Returns (answer, estimated_cost_usd)."""


class ExtractiveGenerator:
    """Cheap baseline generator: returns the most query-relevant sentence."""

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> tuple[str, float]:
        if not contexts:
            return "I could not find enough context to answer this question.", 0.0

        q_tokens = set(_tokenize(question))
        best_sentence = ""
        best_score = -1
        for ctx in contexts:
            sentences = re.split(r"(?<=[.!?])\s+", ctx.text.strip())
            for sent in sentences:
                if not sent:
                    continue
                score = len(q_tokens.intersection(_tokenize(sent)))
                if score > best_score:
                    best_score = score
                    best_sentence = sent

        if not best_sentence:
            best_sentence = contexts[0].text[:300]
        return best_sentence.strip(), 0.0


class OpenAIGenerator:
    """API-based generator using OpenAI Responses API."""

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        input_cost_per_1k: float = 0.0003,
        output_cost_per_1k: float = 0.0012,
    ):
        if OpenAI is None:
            raise RuntimeError("openai package is not installed.")
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set.")
        self.client = OpenAI()
        self.model = model
        self.input_cost_per_1k = input_cost_per_1k
        self.output_cost_per_1k = output_cost_per_1k

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> tuple[str, float]:
        context = "\n\n".join([f"[{i+1}] {c.text}" for i, c in enumerate(contexts)])
        prompt = (
            "Answer the question only using the provided context. "
            "If the context is insufficient, say so clearly.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        response = self.client.responses.create(
            model=self.model,
            input=prompt,
            temperature=0.0,
        )
        answer = response.output_text.strip()
        usage = getattr(response, "usage", None)
        if usage is None:
            return answer, 0.0
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        estimated_cost = (
            input_tokens / 1000 * self.input_cost_per_1k
            + output_tokens / 1000 * self.output_cost_per_1k
        )
        return answer, float(estimated_cost)

