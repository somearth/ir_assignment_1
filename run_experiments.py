from __future__ import annotations

import json
from pathlib import Path

from ir_engine import (
    InvertedIndex,
    PreprocessOptions,
    compare_normalization,
    compare_trees,
    default_experiment_queries,
    load_sample_documents,
    tolerant_terms,
)


def main() -> None:
    documents = load_sample_documents()
    index = InvertedIndex(documents, PreprocessOptions())
    queries = default_experiment_queries()

    payload = {
        "dataset_size": len(documents),
        "dictionary_size": len(index.dictionary),
        "normalization_comparison": compare_normalization(documents, queries),
        "phrase_queries": {
            phrase: {
                "biword_docs": sorted(index.phrase_search_biword(phrase)),
                "positional_docs": sorted(index.phrase_search_positional(phrase)),
                "false_positives": sorted(index.phrase_search_biword(phrase) - index.phrase_search_positional(phrase)),
            }
            for phrase in ["phrase query processing", "query processing accurate"]
        },
        "tree_comparison": compare_trees(index, queries),
        "tolerant_retrieval": tolerant_terms("retrievel indx semant* q?ery", index.dictionary),
    }

    out = Path("reports/experiment_results.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
