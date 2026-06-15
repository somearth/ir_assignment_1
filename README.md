# Information Retrieval Assignment 1

This submission implements an end-to-end Information Retrieval system in Streamlit.

## Files

- `app.py` - Streamlit front end.
- `ir_engine.py` - preprocessing, indexing, retrieval, tree search, and tolerant retrieval logic.
- `data/sample_documents.csv` - sample document collection used for experiments.
- `tests/test_ir_engine.py` - local tests for core retrieval features.
- `run_experiments.py` - reproducible experiment runner.
- `reports/REPORT.md` - implementation explanation, experimental results, and inferences.
- `reports/experiment_results.json` - generated experiment evidence.

## Install

```bash
uv sync
```

## Run Tests

```bash
uv run pytest
```

## Run Application

```bash
uv run streamlit run app.py
```

The app opens in the browser. Upload a `.txt` or `.csv` collection, or use the built-in sample dataset. The complete workflow is available from the Streamlit UI: document viewing, preprocessing, index construction, phrase query comparison, dictionary tree comparison, tolerant retrieval, and inference.

## Generate Experiment Evidence

```bash
uv run python run_experiments.py
```

## Dataset Format

For CSV upload, use either:

- columns named `doc_id` and `text`, or
- any CSV where the first text-like column contains documents.

For TXT upload, separate documents with a blank line. If there are no blank lines, each line is treated as one document.
