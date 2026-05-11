from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from .types import QAExample


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def exact_match(prediction: str, reference: str) -> float:
    return float(_normalize(prediction) == _normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    p_tokens = _normalize(prediction).split()
    r_tokens = _normalize(reference).split()
    if not p_tokens and not r_tokens:
        return 1.0
    if not p_tokens or not r_tokens:
        return 0.0
    common = Counter(p_tokens) & Counter(r_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_tokens)
    recall = num_same / len(r_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_pipeline(pipeline, qa_rows: list[QAExample]) -> tuple[dict, list[dict]]:
    per_example: list[dict] = []
    for row in qa_rows:
        result = pipeline.run(row.question)
        em = exact_match(result.predicted_answer, row.answer)
        f1 = token_f1(result.predicted_answer, row.answer)
        per_example.append(
            {
                "question": row.question,
                "reference_answer": row.answer,
                "predicted_answer": result.predicted_answer,
                "exact_match": em,
                "token_f1": f1,
                "retrieval_time_ms": result.retrieval_time_ms,
                "generation_time_ms": result.generation_time_ms,
                "total_time_ms": result.total_time_ms,
                "cost_usd": result.cost_usd,
                "pipeline_name": result.pipeline_name,
                "contexts": [asdict(c) for c in result.contexts],
            }
        )

    summary = {
        "n_samples": len(per_example),
        "avg_exact_match": mean([r["exact_match"] for r in per_example]) if per_example else 0.0,
        "avg_token_f1": mean([r["token_f1"] for r in per_example]) if per_example else 0.0,
        "avg_retrieval_time_ms": mean([r["retrieval_time_ms"] for r in per_example])
        if per_example
        else 0.0,
        "avg_generation_time_ms": mean([r["generation_time_ms"] for r in per_example])
        if per_example
        else 0.0,
        "avg_total_time_ms": mean([r["total_time_ms"] for r in per_example]) if per_example else 0.0,
        "total_cost_usd": sum([r["cost_usd"] for r in per_example]) if per_example else 0.0,
        "pipeline_name": per_example[0]["pipeline_name"] if per_example else "",
    }
    return summary, per_example


def evaluate_two_pipelines(
    baseline_pipeline, advanced_pipeline, qa_rows: list[QAExample]
) -> tuple[dict, list[dict]]:
    baseline_summary, baseline_rows = evaluate_pipeline(baseline_pipeline, qa_rows)
    advanced_summary, advanced_rows = evaluate_pipeline(advanced_pipeline, qa_rows)

    paired_rows: list[dict] = []
    for b_row, a_row in zip(baseline_rows, advanced_rows):
        paired_rows.append(
            {
                "question": b_row["question"],
                "reference_answer": b_row["reference_answer"],
                "baseline": b_row,
                "advanced": a_row,
            }
        )

    compare_summary = {
        "baseline": baseline_summary,
        "advanced": advanced_summary,
        "delta": {
            "avg_exact_match": advanced_summary["avg_exact_match"]
            - baseline_summary["avg_exact_match"],
            "avg_token_f1": advanced_summary["avg_token_f1"]
            - baseline_summary["avg_token_f1"],
            "avg_total_time_ms": advanced_summary["avg_total_time_ms"]
            - baseline_summary["avg_total_time_ms"],
            "total_cost_usd": advanced_summary["total_cost_usd"]
            - baseline_summary["total_cost_usd"],
        },
    }
    return compare_summary, paired_rows


def save_results(summary: dict, rows: list[dict], output_dir: str | Path, prefix: str) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / f"{prefix}_summary.json"
    rows_path = output_dir / f"{prefix}_per_example.jsonl"

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_compare_results(
    summary: dict, paired_rows: list[dict], output_dir: str | Path, prefix: str
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / f"{prefix}_compare_summary.json"
    rows_path = output_dir / f"{prefix}_compare_per_example.jsonl"

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as f:
        for row in paired_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
