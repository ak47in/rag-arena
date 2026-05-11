from __future__ import annotations

import re


class HeuristicQueryRewriter:
    """Lightweight query rewriting without external model calls."""

    _expansions = {
        "rag": "retrieval augmented generation",
        "llm": "large language model",
        "qa": "question answering",
    }

    def rewrite(self, query: str) -> str:
        clean = re.sub(r"\s+", " ", query.strip())
        tokens = clean.split()
        expanded: list[str] = []
        for token in tokens:
            t = token.lower()
            expanded.append(token)
            if t in self._expansions:
                expanded.append(self._expansions[t])
        return " ".join(expanded)

