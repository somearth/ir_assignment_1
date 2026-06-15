from ir_engine import (
    InvertedIndex,
    PreprocessOptions,
    compare_trees,
    edit_distance,
    load_sample_documents,
    tolerant_terms,
)


def test_search_returns_relevant_document():
    docs = load_sample_documents()
    index = InvertedIndex(docs, PreprocessOptions())
    results = index.search("positional phrase query")
    assert results
    assert results[0].doc_id == "D3"


def test_positional_phrase_is_more_precise_than_biword_for_long_phrase():
    docs = load_sample_documents()
    index = InvertedIndex(docs, PreprocessOptions())
    phrase = "phrase query processing"
    assert "D3" in index.phrase_search_positional(phrase)
    assert index.phrase_search_positional(phrase).issubset(index.phrase_search_biword(phrase))


def test_tolerant_retrieval_suggests_dictionary_terms():
    docs = load_sample_documents()
    index = InvertedIndex(docs, PreprocessOptions())
    suggestions = tolerant_terms("retrievel indx", index.dictionary)
    assert "retrieval" in suggestions["retrievel"] or "retriev" in suggestions["retrievel"]
    assert "index" in suggestions["indx"]


def test_edit_distance():
    assert edit_distance("index", "indx") == 1
    assert edit_distance("query", "queries") <= 3


def test_tree_comparison_rows_are_generated():
    docs = load_sample_documents()
    index = InvertedIndex(docs, PreprocessOptions())
    rows = compare_trees(index, ["information retrieval"])
    assert rows
    assert {"bst_lookup_ms", "btree_lookup_ms", "posting_docs"}.issubset(rows[0])
