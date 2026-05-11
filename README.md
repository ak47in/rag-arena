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
