from __future__ import annotations

import pandas as pd
import streamlit as st

from ir_engine import (
    InvertedIndex,
    PreprocessOptions,
    compare_normalization,
    compare_trees,
    default_experiment_queries,
    load_sample_documents,
    parse_uploaded_text,
    preprocess,
    preprocessing_steps,
    tolerant_terms,
)


st.set_page_config(page_title="IR Assignment 1", layout="wide")


@st.cache_data
def sample_docs():
    return load_sample_documents()


def get_documents():
    uploaded = st.sidebar.file_uploader("Upload document collection", type=["txt", "csv"])
    if uploaded is not None:
        documents = parse_uploaded_text(uploaded.name, uploaded.getvalue())
        source = uploaded.name
    else:
        documents = sample_docs()
        source = "data/sample_documents.csv"
    return documents, source


def options_panel() -> PreprocessOptions:
    st.sidebar.header("Preprocessing")
    lowercase = st.sidebar.checkbox("Lowercasing", value=True)
    remove_stopwords = st.sidebar.checkbox("Stop word removal", value=True)
    handle_hyphens = st.sidebar.checkbox("Hyphen handling", value=True)
    normalization = st.sidebar.radio("Normalization", ["lemma", "stem", "none"], horizontal=True)
    return PreprocessOptions(
        lowercase=lowercase,
        remove_stopwords=remove_stopwords,
        handle_hyphens=handle_hyphens,
        normalization=normalization,
    )


documents, source_name = get_documents()
options = options_panel()
index = InvertedIndex(documents, options)

st.title("Information Retrieval System")
st.caption(f"Dataset: {source_name} | Documents: {len(documents)} | Dictionary terms: {len(index.dictionary)}")

if not documents:
    st.error("No valid documents found. Upload a TXT or CSV file containing document text.")
    st.stop()

tabs = st.tabs(
    [
        "Documents",
        "Preprocessing",
        "Search",
        "Phrase Query",
        "Dictionary Trees",
        "Tolerant Retrieval",
        "Inferences",
    ]
)

with tabs[0]:
    st.subheader("Uploaded Documents")
    st.dataframe(pd.DataFrame([{"doc_id": d.doc_id, "text": d.text} for d in documents]), use_container_width=True)
    st.subheader("Inverted Index Sample")
    rows = [
        {"term": term, "document_frequency": len(postings), "postings": dict(postings)}
        for term, postings in list(index.index.items())[:50]
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tabs[1]:
    st.subheader("Effect of Preprocessing")
    doc_choices = {f"{doc.doc_id}: {doc.text[:70]}": doc for doc in documents}
    selected_doc = st.selectbox("Select document", list(doc_choices))
    steps = preprocessing_steps(doc_choices[selected_doc].text)
    st.dataframe(pd.DataFrame([{"step": name, "tokens": ", ".join(tokens)} for name, tokens in steps]), use_container_width=True)

    st.subheader("Stemming vs Lemmatization")
    query_text = st.text_area("Experiment queries", "\n".join(default_experiment_queries()), height=120)
    norm_queries = [line.strip() for line in query_text.splitlines() if line.strip()]
    comparison = compare_normalization(documents, norm_queries)
    st.dataframe(pd.DataFrame(comparison), use_container_width=True)
    stem_score = sum(r["avg_jaccard_quality"] for r in comparison if r["normalization"] == "stem")
    lemma_score = sum(r["avg_jaccard_quality"] for r in comparison if r["normalization"] == "lemma")
    preferred = "lemmatization" if lemma_score >= stem_score else "stemming"
    st.info(
        f"Inference: {preferred} is more suitable for this collection because it produced the higher average query-document token overlap in this experiment."
    )

with tabs[2]:
    st.subheader("Ranked Query Search")
    query = st.text_input("Search query", "information retrieval indexing")
    top_k = st.slider("Top k", 1, 10, 5)
    results = index.search(query, top_k=top_k)
    st.dataframe(
        pd.DataFrame([{"rank": i + 1, "doc_id": r.doc_id, "score": round(r.score, 4), "text": r.snippet} for i, r in enumerate(results)]),
        use_container_width=True,
    )

with tabs[3]:
    st.subheader("Phrase Query Processing")
    phrase = st.text_input("Phrase query", "phrase query processing")
    biword_docs = index.phrase_search_biword(phrase)
    positional_docs = index.phrase_search_positional(phrase)

    col1, col2 = st.columns(2)
    phrase_tokens = preprocess(phrase, options)
    with col1:
        st.markdown("**Biword index representation**")
        biword_rows = []
        for pair in zip(phrase_tokens, phrase_tokens[1:]):
            biword_rows.append({"biword": " ".join(pair), "matching_docs": ", ".join(sorted(index.biword.get(pair, set())))})
        st.dataframe(pd.DataFrame(biword_rows), use_container_width=True)
        st.metric("Biword matches", len(biword_docs))
        st.write(", ".join(sorted(biword_docs)) or "No documents")
    with col2:
        st.markdown("**Positional index representation**")
        pos_rows = []
        for term in phrase_tokens:
            postings = index.positions.get(term, {})
            pos_rows.append({"term": term, "positions": dict(postings)})
        st.dataframe(pd.DataFrame(pos_rows), use_container_width=True)
        st.metric("Positional matches", len(positional_docs))
        st.write(", ".join(sorted(positional_docs)) or "No documents")

    false_positive_docs = sorted(biword_docs - positional_docs)
    st.warning(
        "Biword indexes can produce false positives for longer phrases because matching every adjacent pair does not always prove that all pairs occur in one continuous sequence."
    )
    st.success(
        f"Positional index result: {', '.join(sorted(positional_docs)) or 'No documents'}. False positives from biword for this query: {', '.join(false_positive_docs) or 'None'}."
    )

with tabs[4]:
    st.subheader("Dictionary Search: Binary Search Tree vs B-Tree")
    tree_queries = st.text_area("Tree experiment queries", "\n".join(default_experiment_queries()), height=120, key="tree_queries")
    tree_rows = compare_trees(index, [line.strip() for line in tree_queries.splitlines() if line.strip()])
    st.dataframe(pd.DataFrame(tree_rows), use_container_width=True)
    if tree_rows:
        avg_bst = sum(row["bst_lookup_ms"] for row in tree_rows) / len(tree_rows)
        avg_btree = sum(row["btree_lookup_ms"] for row in tree_rows) / len(tree_rows)
        faster = "B-tree" if avg_btree <= avg_bst else "BST"
        st.info(f"Inference: {faster} was faster on average in this run. B-trees usually need fewer levels because each node stores multiple sorted keys.")

with tabs[5]:
    st.subheader("Tolerant Retrieval")
    tolerant_query = st.text_input("Imperfect query, wildcard, or spelling mistake", "retrievel indx")
    suggestions = tolerant_terms(tolerant_query, index.dictionary)
    st.dataframe(pd.DataFrame([{"input": k, "suggestions": ", ".join(v)} for k, v in suggestions.items()]), use_container_width=True)

    expanded_terms = " ".join(v[0] for v in suggestions.values() if v)
    st.markdown("**Search after correction/expansion**")
    st.caption(expanded_terms or "No correction found")
    corrected_results = index.search(expanded_terms, top_k=5) if expanded_terms else []
    st.dataframe(
        pd.DataFrame([{"rank": i + 1, "doc_id": r.doc_id, "score": round(r.score, 4), "text": r.snippet} for i, r in enumerate(corrected_results)]),
        use_container_width=True,
    )

with tabs[6]:
    st.subheader("Inference and Discussion")
    st.markdown(
        """
- Lowercasing, stop word removal, and hyphen handling reduce vocabulary mismatch and make the inverted index smaller.
- Lemmatization is preferred for this dataset when its average query-document overlap is equal to or higher than stemming, because it preserves dictionary-like meanings.
- Positional indexes are more accurate for phrase queries because they verify exact token positions.
- B-trees are expected to scale better than plain BSTs because each node stores multiple keys and the tree stays shallower.
- Tolerant retrieval handles spelling mistakes with edit distance and k-gram similarity, and handles wildcard queries with pattern matching.
- Limitations: the current system is designed for small to medium text collections, uses simple built-in normalization rules, and does not include a trained semantic ranker.
- Improvements: add BM25, WordNet or spaCy lemmatization, persistent indexes, larger benchmark datasets, and richer relevance judgments.
"""
    )
