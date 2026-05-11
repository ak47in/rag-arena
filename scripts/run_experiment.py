from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from rag_benchmark.data import chunk_documents, load_documents_jsonl, load_qa_jsonl
from rag_benchmark.evaluation import (
    evaluate_pipeline,
    evaluate_two_pipelines,
    save_compare_results,
    save_results,
)
from rag_benchmark.factory import build_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG benchmark experiment")
    parser.add_argument("--mode", choices=["baseline", "advanced", "compare"], required=True)
    parser.add_argument("--config", type=str, help="Path to YAML config file for single-mode run")
    parser.add_argument(
        "--baseline-config",
        type=str,
        default="configs/baseline.yaml",
        help="Path to baseline YAML config file",
    )
    parser.add_argument(
        "--advanced-config",
        type=str,
        default="configs/advanced.yaml",
        help="Path to advanced YAML config file",
    )
    parser.add_argument(
        "--corpus", type=str, default="data/sample/corpus.jsonl", help="Corpus JSONL path"
    )
    parser.add_argument("--qa", type=str, default="data/sample/qa.jsonl", help="QA JSONL path")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qa_rows = load_qa_jsonl(PROJECT_ROOT / args.qa)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.mode in {"baseline", "advanced"}:
        if not args.config:
            raise ValueError("--config is required for baseline/advanced modes.")
        config_path = PROJECT_ROOT / args.config
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

        docs = load_documents_jsonl(PROJECT_ROOT / args.corpus)
        if cfg.get("chunking", {}).get("enabled", False):
            docs = chunk_documents(
                docs,
                chunk_size_words=int(cfg.get("chunking", {}).get("chunk_size_words", 120)),
                overlap_words=int(cfg.get("chunking", {}).get("overlap_words", 30)),
            )

        pipeline = build_pipeline(args.mode, docs, cfg)
        summary, rows = evaluate_pipeline(pipeline, qa_rows)

        prefix = f"{args.mode}_{stamp}"
        save_results(summary, rows, PROJECT_ROOT / args.output_dir, prefix=prefix)

        print("Experiment complete.")
        for k, v in summary.items():
            print(f"{k}: {v}")
        return

    baseline_cfg = yaml.safe_load(
        (PROJECT_ROOT / args.baseline_config).read_text(encoding="utf-8")
    ) or {}
    advanced_cfg = yaml.safe_load(
        (PROJECT_ROOT / args.advanced_config).read_text(encoding="utf-8")
    ) or {}

    docs = load_documents_jsonl(PROJECT_ROOT / args.corpus)
    chunk_cfg = baseline_cfg.get("chunking", {})
    if chunk_cfg.get("enabled", False):
        docs = chunk_documents(
            docs,
            chunk_size_words=int(chunk_cfg.get("chunk_size_words", 120)),
            overlap_words=int(chunk_cfg.get("overlap_words", 30)),
        )

    baseline_pipeline = build_pipeline("baseline", docs, baseline_cfg)
    advanced_pipeline = build_pipeline("advanced", docs, advanced_cfg)
    summary, paired_rows = evaluate_two_pipelines(baseline_pipeline, advanced_pipeline, qa_rows)

    prefix = f"compare_{stamp}"
    save_compare_results(summary, paired_rows, PROJECT_ROOT / args.output_dir, prefix=prefix)

    print("Compare experiment complete.")
    print("Baseline summary:")
    for k, v in summary["baseline"].items():
        print(f"  {k}: {v}")
    print("Advanced summary:")
    for k, v in summary["advanced"].items():
        print(f"  {k}: {v}")
    print("Delta (advanced - baseline):")
    for k, v in summary["delta"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
