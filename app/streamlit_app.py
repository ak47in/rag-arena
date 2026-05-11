from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from rag_benchmark.data import chunk_documents, load_documents_from_uploads, load_qa_jsonl_bytes
from rag_benchmark.evaluation import evaluate_two_pipelines, exact_match, token_f1
from rag_benchmark.factory import build_pipeline

st.set_page_config(page_title="RAG Arena", page_icon="📚", layout="wide")

st.markdown(
    """
    <style>
    .main-title {font-size: 2.2rem; font-weight: 700; margin-bottom: 0.2rem;}
    .sub-title {color: #475569; margin-bottom: 1rem;}
    .winner-box {padding: 0.7rem 1rem; border-radius: 0.7rem; background: #e2f5e9; color: #14532d; font-weight: 600;}
    .hint-box {padding: 0.7rem 1rem; border-radius: 0.7rem; background: #f8fafc; border: 1px solid #e2e8f0; color: #0f172a;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">RAG Arena: Upload, Ask, Benchmark</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Compare Baseline vs Advanced RAG on your own documents with scoring and benchmark analytics.</div>',
    unsafe_allow_html=True,
)


@st.cache_resource
def load_configs():
    baseline_cfg = yaml.safe_load((PROJECT_ROOT / "configs/baseline.yaml").read_text("utf-8"))
    advanced_cfg = yaml.safe_load((PROJECT_ROOT / "configs/advanced.yaml").read_text("utf-8"))
    return baseline_cfg or {}, advanced_cfg or {}


def build_pipelines_from_uploads(uploaded_files):
    baseline_cfg, advanced_cfg = load_configs()
    file_payloads = [(f.name, f.getvalue()) for f in uploaded_files]
    docs = load_documents_from_uploads(file_payloads)

    chunk_cfg = baseline_cfg.get("chunking", {})
    if chunk_cfg.get("enabled", False):
        docs = chunk_documents(
            docs,
            chunk_size_words=int(chunk_cfg.get("chunk_size_words", 120)),
            overlap_words=int(chunk_cfg.get("overlap_words", 30)),
        )
    baseline_pipeline = build_pipeline("baseline", docs, baseline_cfg)
    advanced_pipeline = build_pipeline("advanced", docs, advanced_cfg)
    return baseline_pipeline, advanced_pipeline, docs


def pick_winner(b_f1: float, a_f1: float, b_latency_ms: float, a_latency_ms: float) -> str:
    if a_f1 > b_f1:
        return "Advanced RAG"
    if b_f1 > a_f1:
        return "Baseline RAG"
    if a_latency_ms < b_latency_ms:
        return "Advanced RAG (latency tie-break)"
    if b_latency_ms < a_latency_ms:
        return "Baseline RAG (latency tie-break)"
    return "Tie"


def pipeline_card(title: str, result, em: float, f1: float, top_contexts_to_show: int) -> None:
    st.subheader(title)
    st.markdown("**Answer**")
    st.write(result.predicted_answer)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Exact Match", f"{em:.3f}")
    m2.metric("Token F1", f"{f1:.3f}")
    m3.metric("Total Latency (ms)", f"{result.total_time_ms:.2f}")
    m4.metric("Cost (USD)", f"{result.cost_usd:.6f}")

    m5, m6 = st.columns(2)
    m5.metric("Retrieval (ms)", f"{result.retrieval_time_ms:.2f}")
    m6.metric("Generation (ms)", f"{result.generation_time_ms:.2f}")

    with st.expander("Top Retrieved Contexts", expanded=False):
        for i, ctx in enumerate(result.contexts[:top_contexts_to_show], start=1):
            st.markdown(f"{i}. **{ctx.doc_id}** (score: {ctx.score:.4f})")
            st.caption(ctx.text[:450] + ("..." if len(ctx.text) > 450 else ""))


def render_interactive_comparison_graph(
    b_em: float, a_em: float, b_f1: float, a_f1: float, b_total_ms: float, a_total_ms: float
) -> None:
    graph_df = pd.DataFrame(
        [
            {"Metric": "Exact Match", "Baseline": b_em, "Advanced": a_em},
            {"Metric": "Token F1", "Baseline": b_f1, "Advanced": a_f1},
            {"Metric": "Total Latency (ms)", "Baseline": b_total_ms, "Advanced": a_total_ms},
        ]
    )
    st.markdown("### Comparison Graph")
    st.bar_chart(graph_df.set_index("Metric"))


def render_benchmark_comparison_graphs(table_df: pd.DataFrame) -> None:
    st.markdown("### Benchmark Comparison Graphs")
    acc_df = table_df[["question", "baseline_f1", "advanced_f1"]].set_index("question")
    lat_df = table_df[["question", "baseline_total_ms", "advanced_total_ms"]].set_index("question")

    g1, g2 = st.columns(2)
    with g1:
        st.caption("Per-question Token F1")
        st.line_chart(acc_df)
    with g2:
        st.caption("Per-question Total Latency (ms)")
        st.line_chart(lat_df)


top_contexts_to_show = 4
show_reference_first = True

st.markdown(
    '<div class="hint-box">Tip: Upload focused documents for better retrieval precision.</div>',
    unsafe_allow_html=True,
)

uploaded_docs = st.file_uploader(
    "Upload source documents (.txt, .pdf)",
    type=["txt", "pdf"],
    accept_multiple_files=True,
)

if not uploaded_docs:
    st.info("Upload at least one TXT or PDF document to start.")
    st.stop()

left, right = st.columns([2, 1])
with left:
    st.success(f"{len(uploaded_docs)} file(s) uploaded.")
with right:
    st.caption("Supported: TXT, PDF")

with st.expander("Uploaded file list", expanded=False):
    for f in uploaded_docs:
        st.write(f"- {f.name} ({round(f.size / 1024, 2)} KB)")

try:
    with st.spinner("Indexing uploaded documents..."):
        baseline_pipeline, advanced_pipeline, indexed_docs = build_pipelines_from_uploads(uploaded_docs)
    st.success(f"Indexed {len(indexed_docs)} document chunks for retrieval.")
except Exception as exc:
    st.error(f"Failed to build pipelines from uploads: {exc}")
    st.stop()

interactive_tab, benchmark_tab = st.tabs(["Interactive Compare", "Dataset Benchmark"])

with interactive_tab:
    st.subheader("Ask a Question")
    q_col, r_col = st.columns([2, 1])
    with q_col:
        question = st.text_input("Question", "What is the main benefit of hybrid retrieval?")
    with r_col:
        st.markdown("Use a reference answer for scoring.")

    reference_answer = st.text_area(
        "Correct answer (ground truth for EM/F1)",
        placeholder="Enter expected answer...",
    )

    run_interactive = st.button("Run Interactive Comparison", type="primary", use_container_width=True)
    if run_interactive:
        if not question.strip():
            st.warning("Please enter a question.")
            st.stop()

        with st.spinner("Running baseline and advanced pipelines..."):
            b = baseline_pipeline.run(question)
            a = advanced_pipeline.run(question)

        has_ref = bool(reference_answer.strip())
        b_em = exact_match(b.predicted_answer, reference_answer) if has_ref else 0.0
        b_f1 = token_f1(b.predicted_answer, reference_answer) if has_ref else 0.0
        a_em = exact_match(a.predicted_answer, reference_answer) if has_ref else 0.0
        a_f1 = token_f1(a.predicted_answer, reference_answer) if has_ref else 0.0

        winner = pick_winner(
            b_f1=b_f1,
            a_f1=a_f1,
            b_latency_ms=b.total_time_ms,
            a_latency_ms=a.total_time_ms,
        )

        st.markdown(f'<div class="winner-box">Winner: {winner}</div>', unsafe_allow_html=True)
        if has_ref and show_reference_first:
            st.markdown("### Correct Answer")
            st.write(reference_answer)
        elif not has_ref:
            st.caption("No reference answer provided. EM/F1 are 0.0 by default.")

        c1, c2 = st.columns(2)
        with c1:
            pipeline_card("Baseline RAG", b, b_em, b_f1, top_contexts_to_show)
        with c2:
            pipeline_card("Advanced RAG", a, a_em, a_f1, top_contexts_to_show)

        render_interactive_comparison_graph(
            b_em=b_em,
            a_em=a_em,
            b_f1=b_f1,
            a_f1=a_f1,
            b_total_ms=b.total_time_ms,
            a_total_ms=a.total_time_ms,
        )

        st.session_state["last_interactive"] = {
            "question": question,
            "winner": winner,
            "baseline_answer": b.predicted_answer,
            "advanced_answer": a.predicted_answer,
        }

    if st.session_state.get("last_interactive"):
        with st.expander("Last comparison snapshot", expanded=False):
            st.json(st.session_state["last_interactive"])

with benchmark_tab:
    st.subheader("Benchmark from QA JSONL")
    st.caption("Upload JSONL rows like: {'question':'...','answer':'...'}")
    qa_file = st.file_uploader("Upload QA dataset (.jsonl)", type=["jsonl"], key="qa_upload")

    run_benchmark = st.button("Run Benchmark", use_container_width=True)
    if run_benchmark:
        if qa_file is None:
            st.warning("Please upload a QA JSONL file first.")
            st.stop()

        try:
            qa_rows = load_qa_jsonl_bytes(qa_file.getvalue())
        except Exception as exc:
            st.error(f"Failed to parse QA JSONL: {exc}")
            st.stop()

        with st.spinner("Running benchmark for baseline and advanced pipelines..."):
            summary, paired_rows = evaluate_two_pipelines(baseline_pipeline, advanced_pipeline, qa_rows)

        b = summary["baseline"]
        a = summary["advanced"]
        d = summary["delta"]

        lead_1, lead_2, lead_3 = st.columns(3)
        lead_1.metric("Δ Token F1 (A-B)", f'{d["avg_token_f1"]:.4f}')
        lead_2.metric("Δ Exact Match (A-B)", f'{d["avg_exact_match"]:.4f}')
        lead_3.metric("Δ Total Latency ms (A-B)", f'{d["avg_total_time_ms"]:.3f}')

        s1, s2 = st.columns(2)
        with s1:
            st.markdown("### Baseline Summary")
            st.json(b)
        with s2:
            st.markdown("### Advanced Summary")
            st.json(a)

        summary_chart_df = pd.DataFrame(
            [
                {"Pipeline": "Baseline", "avg_token_f1": b["avg_token_f1"], "avg_exact_match": b["avg_exact_match"]},
                {"Pipeline": "Advanced", "avg_token_f1": a["avg_token_f1"], "avg_exact_match": a["avg_exact_match"]},
            ]
        ).set_index("Pipeline")
        st.markdown("### Accuracy Overview")
        st.bar_chart(summary_chart_df)

        rows = [
            {
                "question": row["question"],
                "reference_answer": row["reference_answer"],
                "baseline_answer": row["baseline"]["predicted_answer"],
                "advanced_answer": row["advanced"]["predicted_answer"],
                "baseline_f1": row["baseline"]["token_f1"],
                "advanced_f1": row["advanced"]["token_f1"],
                "baseline_total_ms": row["baseline"]["total_time_ms"],
                "advanced_total_ms": row["advanced"]["total_time_ms"],
            }
            for row in paired_rows
        ]
        table_df = pd.DataFrame(rows)
        st.markdown("### Per-Question Comparison")
        st.dataframe(table_df, use_container_width=True)
        render_benchmark_comparison_graphs(table_df)

        summary_json = json.dumps(summary, indent=2)
        paired_jsonl = "\n".join([json.dumps(r, ensure_ascii=False) for r in paired_rows])
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                label="Download compare summary JSON",
                data=summary_json,
                file_name="compare_summary.json",
                mime="application/json",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                label="Download compare per-example JSONL",
                data=paired_jsonl,
                file_name="compare_per_example.jsonl",
                mime="application/x-ndjson",
                use_container_width=True,
            )
