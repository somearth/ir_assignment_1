# Information Retrieval Assignment 1 Report

## Objective

The submitted system is an end-to-end Streamlit Information Retrieval application. It allows the user to upload a document collection, view documents, choose preprocessing options, build indexes, run ranked search, compare phrase-query indexes, compare dictionary search structures, and test tolerant retrieval.

## Dataset

The included dataset is `data/sample_documents.csv`. It contains 11 short documents about information retrieval concepts such as inverted indexes, phrase queries, stemming, lemmatization, B-trees, wildcard search, edit distance, and ranking. Document `D11` is intentionally included to demonstrate a biword-index false positive for phrase search.

The application also accepts user-provided `.csv` and `.txt` files from the Streamlit sidebar.

## Implementation Summary

- `app.py` implements the Streamlit front end.
- `ir_engine.py` implements tokenization, preprocessing, inverted indexing, TF-IDF search, biword index, positional index, binary search tree, B-tree, wildcard matching, k-gram matching, and edit-distance correction.
- `run_experiments.py` generates reproducible experiment output in `reports/experiment_results.json`.
- `tests/test_ir_engine.py` verifies the core retrieval functions.

## A. Streamlit Workflow

The whole workflow is executable through Streamlit:

1. Upload a CSV/TXT dataset or use the included sample dataset.
2. View uploaded documents and a sample inverted index.
3. Choose preprocessing options from the sidebar.
4. Run ranked search queries.
5. Compare biword and positional phrase query results.
6. Compare dictionary lookup using Binary Search Tree and B-Tree.
7. Run tolerant retrieval for spelling mistakes and wildcard queries.
8. View inferences in the final tab.

## B. Text Preprocessing

The preprocessing tab displays the effect of:

- Tokenization
- Lowercasing
- Stop word removal
- Hyphen handling
- Stemming
- Lemmatization

The system builds an inverted index after preprocessing. The index maps each term to a posting list of document IDs and term frequencies.

### Stemming vs Lemmatization

The application compares stemming and lemmatization using average query-document token overlap over multiple experiment queries. On the included IR dataset, lemmatization is generally preferred because it preserves readable dictionary forms such as `query`, `index`, and `meaning`, while stemming can produce truncated forms such as `retriev`.

Inference: lemmatization is more suitable for this dataset because the collection is conceptual and technical; preserving semantic meaning is more useful than aggressive suffix removal.

## C. Phrase Query Processing

Two phrase query methods are implemented:

- Biword index: stores adjacent token pairs such as `phrase query` and `query processing`.
- Positional index: stores exact token positions for every term in every document.

For the phrase `phrase query processing`, the generated experiment output is:

| Method | Result |
|---|---|
| Biword index | `D3`, `D11` |
| Positional index | `D3` |
| Biword false positive | `D11` |

`D11` contains the biwords `phrase query` and `query processing`, but the complete phrase `phrase query processing` does not occur contiguously. Positional indexes are more accurate because they verify that each term appears at exactly the next position.

Inference: positional index is more accurate for phrase queries. Biword index is simpler and fast for two-word phrases, but positional index is safer for arbitrary phrase length.

## D. Dictionary Search Using BST and B-Tree

The dictionary is the sorted set of terms from the inverted index. The system inserts these terms into:

- Binary Search Tree
- B-Tree

For each query term, the app reports:

- Whether the term was found
- Lookup time in milliseconds
- Number of comparisons
- Retrieval time for posting list access
- Posting documents

Inference: B-trees usually scale better because each node stores multiple keys, reducing tree height. A plain BST can become unbalanced depending on insertion order.

## E. Tolerant Retrieval

The tolerant retrieval tab handles imperfect queries through:

- Wildcard matching with `*` and `?`
- Edit distance correction
- K-gram similarity

Example:

- `retrievel` suggests `retrieval` or `retriev`
- `indx` suggests `index`
- `semant*` matches terms such as `semantic`
- `q?ery` matches `query`

Inference: the model is tolerant enough for common spelling mistakes and simple wildcard queries. It is limited by the vocabulary present in the collection.

## G. Inference and Discussion

Which preprocessing technique improved retrieval quality?

Lowercasing, stop word removal, and hyphen handling improved retrieval quality by reducing vocabulary mismatch and removing low-information words.

Was stemming or lemmatization better?

Lemmatization was better for this dataset because the documents contain technical terms where preserving the dictionary form is useful. Stemming is useful for broad recall, but it sometimes creates less interpretable terms.

Which phrase query index was more accurate?

The positional index was more accurate because it checks exact token positions. The biword index is useful but can give false positives for longer phrase queries.

Which tree structure was faster?

The B-tree is expected to be faster and more stable as the dictionary grows because it has lower height. The app reports measured lookup times and comparisons for the current run.

How tolerant was the retrieval model?

The tolerant retrieval model handled wildcard queries and common misspellings through edit distance and k-gram similarity. It can recover terms such as `index`, `query`, and `retrieval` from imperfect input.

Limitations:

- The dataset is small.
- Lemmatization is rule-based rather than using a full linguistic library.
- Ranking uses TF-IDF rather than BM25 or neural semantic retrieval.
- Evaluation uses token overlap rather than manually judged relevance labels.

Improvements:

- Add BM25 ranking.
- Add spaCy or WordNet lemmatization.
- Add persistent index storage.
- Evaluate on a larger benchmark collection with relevance judgments.
- Add phrase proximity ranking and query expansion.

## Experimental Results

The experiment runner generated `reports/experiment_results.json` with the following summary:

| Experiment | Result |
|---|---|
| Dataset size | 11 documents |
| Dictionary size | 85 terms |
| Phrase query `phrase query processing` | Biword: `D3`, `D11`; Positional: `D3`; False positive: `D11` |
| Tolerant query `retrievel indx semant* q?ery` | `retrieval/retrieve`, `index`, `semantic`, `query` |
| Tree comparison | B-tree used fewer comparisons than BST for most tested terms |
| Normalization comparison | Lemmatization had the higher overall token-overlap score across the default experiment queries |

## Running and Testing

Install:

```bash
uv sync
```

Run tests:

```bash
uv run pytest
```

Run the app:

```bash
uv run streamlit run app.py
```

Generate experiment evidence:

```bash
uv run python run_experiments.py
```

Screenshots for final submission should be captured from the running Streamlit app in the virtual lab environment.
