# Comparative Study of RAG and Advanced RAG

This project compares baseline RAG and advanced RAG techniques on:

- Accuracy (Exact Match, token F1)
- Latency (retrieval, generation, total)
- Cost (estimated USD)

It now includes an upload-based Streamlit app and CLI benchmark modes.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Streamlit App

```bash
python -m streamlit run app/streamlit_app.py
```

### App Features

- Upload source documents: `.txt` and `.pdf`
- Model settings panel:
  - Providers: `openai`, `gemini`, `openrouter`, `extractive`
  - Compare modes: `same_model` (fair) or `separate_model` (flex)
  - API key input in UI with environment fallback
  - Optional input/output token pricing for cost estimation
- Interactive compare:
  - Ask a question
  - Enter a correct/reference answer
  - See baseline vs advanced answers, EM/F1, latency, cost, contexts, and winner
- Dataset benchmark:
  - Upload QA JSONL
  - Run both pipelines over same uploaded corpus
  - View aggregate metrics and per-question comparison
  - Download `compare_summary.json` and `compare_per_example.jsonl`

### QA JSONL Format

Each line should be a JSON object:

```json
{"question":"What is RAG?","answer":"RAG combines retrieval and generation."}
```

### API Key Precedence

- UI key input is used first (session only).
- If UI key is empty, app falls back to environment variables:
  - OpenAI: `OPENAI_API_KEY`
  - Gemini: `GEMINI_API_KEY` or `GOOGLE_API_KEY`
  - OpenRouter: `OPENROUTER_API_KEY`

### Recommended Model IDs

- OpenAI: `gpt-4.1-mini`
- Gemini: `gemini-2.5-flash`
- OpenRouter: `openai/gpt-4o-mini`

## CLI Benchmark

### Single Pipeline Mode (existing)

```bash
python scripts/run_experiment.py --mode baseline --config configs/baseline.yaml
python scripts/run_experiment.py --mode advanced --config configs/advanced.yaml
```

### Compare Mode (new)

```bash
python scripts/run_experiment.py --mode compare --baseline-config configs/baseline.yaml --advanced-config configs/advanced.yaml --corpus data/sample/corpus.jsonl --qa data/sample/qa.jsonl
```

Outputs are written to `outputs/`.

## Project Structure

```text
app/
configs/
data/
scripts/
src/rag_benchmark/
requirements.txt
```
