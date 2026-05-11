from __future__ import annotations

import os
import re
from typing import Protocol

from .types import RetrievedChunk

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]

try:
    from google import genai
except Exception:  # pragma: no cover
    genai = None  # type: ignore[assignment]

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
        api_key: str | None = None,
        base_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        input_cost_per_1k: float = 0.0003,
        output_cost_per_1k: float = 0.0012,
    ):
        if OpenAI is None:
            raise RuntimeError("openai package is not installed.")
        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        self.client = OpenAI(
            api_key=resolved_key,
            base_url=base_url,
            default_headers=default_headers,
        )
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


class OpenRouterGenerator(OpenAIGenerator):
    """OpenRouter generator using OpenAI-compatible API surface."""

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        api_key: str | None = None,
        app_name: str = "rag-benchmark-app",
        app_url: str = "http://localhost:8501",
        input_cost_per_1k: float = 0.0,
        output_cost_per_1k: float = 0.0,
    ):
        resolved_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not resolved_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        headers = {"HTTP-Referer": app_url, "X-Title": app_name}
        super().__init__(
            model=model,
            api_key=resolved_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers=headers,
            input_cost_per_1k=input_cost_per_1k,
            output_cost_per_1k=output_cost_per_1k,
        )


class GeminiGenerator:
    """Gemini generator using Google GenAI SDK."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        input_cost_per_1k: float = 0.0,
        output_cost_per_1k: float = 0.0,
    ):
        if genai is None:
            raise RuntimeError("google-genai package is not installed.")
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is not set.")
        self.client = genai.Client(api_key=resolved_key)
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
        response = self.client.models.generate_content(model=self.model, contents=prompt)
        answer = (getattr(response, "text", "") or "").strip()
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return answer, 0.0
        input_tokens = getattr(usage, "prompt_token_count", 0) or 0
        output_tokens = getattr(usage, "candidates_token_count", 0) or 0
        estimated_cost = (
            input_tokens / 1000 * self.input_cost_per_1k
            + output_tokens / 1000 * self.output_cost_per_1k
        )
        return answer, float(estimated_cost)


def build_generator_from_config(generation_cfg: dict):
    provider = str(generation_cfg.get("provider", "extractive")).lower().strip()
    model = generation_cfg.get("model", "gpt-4.1-mini")
    input_cost_per_1k = float(generation_cfg.get("input_cost_per_1k", 0.0))
    output_cost_per_1k = float(generation_cfg.get("output_cost_per_1k", 0.0))
    api_key = generation_cfg.get("api_key")

    if provider == "openai":
        return OpenAIGenerator(
            model=model,
            api_key=api_key,
            input_cost_per_1k=input_cost_per_1k,
            output_cost_per_1k=output_cost_per_1k,
        )
    if provider == "gemini":
        return GeminiGenerator(
            model=model,
            api_key=api_key,
            input_cost_per_1k=input_cost_per_1k,
            output_cost_per_1k=output_cost_per_1k,
        )
    if provider == "openrouter":
        return OpenRouterGenerator(
            model=model,
            api_key=api_key,
            app_name=str(generation_cfg.get("app_name", "rag-benchmark-app")),
            app_url=str(generation_cfg.get("app_url", "http://localhost:8501")),
            input_cost_per_1k=input_cost_per_1k,
            output_cost_per_1k=output_cost_per_1k,
        )
    return ExtractiveGenerator()
