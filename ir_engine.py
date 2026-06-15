from __future__ import annotations

import csv
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Iterable


DEFAULT_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "because",
    "but",
    "by",
    "can",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "may",
    "more",
    "of",
    "on",
    "or",
    "such",
    "than",
    "that",
    "the",
    "to",
    "use",
    "using",
    "with",
}


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass
class PreprocessOptions:
    lowercase: bool = True
    remove_stopwords: bool = True
    handle_hyphens: bool = True
    normalization: str = "lemma"  # none, stem, lemma


@dataclass
class SearchResult:
    doc_id: str
    score: float
    snippet: str


TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?")


def load_sample_documents(path: str | Path = "data/sample_documents.csv") -> list[Document]:
    with open(path, newline="", encoding="utf-8") as f:
        return [Document(row["doc_id"], row["text"]) for row in csv.DictReader(f)]


def parse_uploaded_text(name: str, content: bytes) -> list[Document]:
    text = content.decode("utf-8", errors="replace")
    if name.lower().endswith(".csv"):
        reader = csv.DictReader(StringIO(text))
        rows = list(reader)
        if not rows:
            return []
        headers = reader.fieldnames or []
        id_col = "doc_id" if "doc_id" in headers else None
        text_col = "text" if "text" in headers else None
        if text_col is None:
            text_col = next((h for h in headers if h and h != id_col), headers[0])
        return [
            Document(str(row.get(id_col) or f"D{i + 1}"), str(row.get(text_col, "")))
            for i, row in enumerate(rows)
            if str(row.get(text_col, "")).strip()
        ]

    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) <= 1:
        blocks = [line.strip() for line in text.splitlines() if line.strip()]
    return [Document(f"D{i + 1}", block) for i, block in enumerate(blocks)]


def tokenize(text: str, handle_hyphens: bool = True) -> list[str]:
    if handle_hyphens:
        text = text.replace("-", " ")
    return TOKEN_RE.findall(text)


def stem_token(token: str) -> str:
    irregular = {
        "indices": "index",
        "indexes": "index",
        "retrieval": "retriev",
        "queries": "queri",
        "systems": "system",
    }
    if token in irregular:
        return irregular[token]
    for suffix in ("ization", "ational", "fulness", "iveness", "ing", "edly", "ed", "ies", "s"):
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            if suffix == "ies":
                return token[: -len(suffix)] + "i"
            return token[: -len(suffix)]
    return token


def lemmatize_token(token: str) -> str:
    irregular = {
        "indices": "index",
        "indexes": "index",
        "queries": "query",
        "children": "child",
        "better": "good",
        "worse": "bad",
    }
    if token in irregular:
        return irregular[token]
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        base = token[:-3]
        if len(base) > 2 and base[-1] == base[-2] and not base.endswith("ss"):
            base = base[:-1]
        return base
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token


def preprocess(text: str, options: PreprocessOptions) -> list[str]:
    raw = tokenize(text.lower() if options.lowercase else text, options.handle_hyphens)
    tokens = [t.lower() if options.lowercase else t for t in raw]
    if options.remove_stopwords:
        tokens = [t for t in tokens if t not in DEFAULT_STOP_WORDS]
    if options.normalization == "stem":
        tokens = [stem_token(t) for t in tokens]
    elif options.normalization == "lemma":
        tokens = [lemmatize_token(t) for t in tokens]
    return tokens


def preprocessing_steps(text: str) -> list[tuple[str, list[str]]]:
    step1 = tokenize(text, handle_hyphens=False)
    step2 = [t.lower() for t in step1]
    step3 = [t for t in step2 if t not in DEFAULT_STOP_WORDS]
    step4 = tokenize(text.lower(), handle_hyphens=True)
    step4 = [t for t in step4 if t not in DEFAULT_STOP_WORDS]
    return [
        ("Tokenization", step1),
        ("Lowercasing", step2),
        ("Stop word removal", step3),
        ("Hyphen handling", step4),
        ("Stemming", [stem_token(t) for t in step4]),
        ("Lemmatization", [lemmatize_token(t) for t in step4]),
    ]


class InvertedIndex:
    def __init__(self, documents: list[Document], options: PreprocessOptions):
        self.documents = {doc.doc_id: doc for doc in documents}
        self.options = options
        self.doc_tokens = {doc.doc_id: preprocess(doc.text, options) for doc in documents}
        self.index: dict[str, dict[str, int]] = defaultdict(dict)
        self.positions: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        self.biword: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._build()

    def _build(self) -> None:
        for doc_id, tokens in self.doc_tokens.items():
            counts = Counter(tokens)
            for term, freq in counts.items():
                self.index[term][doc_id] = freq
            for pos, term in enumerate(tokens):
                self.positions[term][doc_id].append(pos)
            for pair in zip(tokens, tokens[1:]):
                self.biword[pair].add(doc_id)

    @property
    def dictionary(self) -> list[str]:
        return sorted(self.index)

    def idf(self, term: str) -> float:
        n_docs = max(len(self.documents), 1)
        df = len(self.index.get(term, {}))
        return math.log((n_docs + 1) / (df + 1)) + 1

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        q_tokens = preprocess(query, self.options)
        if not q_tokens:
            return []
        q_counts = Counter(q_tokens)
        scores: dict[str, float] = defaultdict(float)
        for term, qtf in q_counts.items():
            idf = self.idf(term)
            for doc_id, dtf in self.index.get(term, {}).items():
                scores[doc_id] += (1 + math.log(dtf)) * (1 + math.log(qtf)) * idf * idf
        return [
            SearchResult(doc_id, score, self.documents[doc_id].text)
            for doc_id, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        ]

    def phrase_search_biword(self, phrase: str) -> set[str]:
        tokens = preprocess(phrase, self.options)
        if len(tokens) < 2:
            return set(self.index.get(tokens[0], {})) if tokens else set()
        postings = [self.biword.get(pair, set()) for pair in zip(tokens, tokens[1:])]
        return set.intersection(*map(set, postings)) if postings else set()

    def phrase_search_positional(self, phrase: str) -> set[str]:
        tokens = preprocess(phrase, self.options)
        if not tokens:
            return set()
        candidate_docs = set(self.positions.get(tokens[0], {}))
        for token in tokens[1:]:
            candidate_docs &= set(self.positions.get(token, {}))
        matches: set[str] = set()
        for doc_id in candidate_docs:
            starts = self.positions[tokens[0]][doc_id]
            for start in starts:
                if all((start + offset) in self.positions[tokens[offset]][doc_id] for offset in range(1, len(tokens))):
                    matches.add(doc_id)
                    break
        return matches


class BSTNode:
    def __init__(self, key: str):
        self.key = key
        self.left: BSTNode | None = None
        self.right: BSTNode | None = None


class BinarySearchTree:
    def __init__(self, terms: Iterable[str]):
        self.root: BSTNode | None = None
        for term in terms:
            self.insert(term)

    def insert(self, key: str) -> None:
        if self.root is None:
            self.root = BSTNode(key)
            return
        node = self.root
        while True:
            if key == node.key:
                return
            if key < node.key:
                if node.left is None:
                    node.left = BSTNode(key)
                    return
                node = node.left
            else:
                if node.right is None:
                    node.right = BSTNode(key)
                    return
                node = node.right

    def search(self, key: str) -> tuple[bool, int]:
        comparisons = 0
        node = self.root
        while node is not None:
            comparisons += 1
            if key == node.key:
                return True, comparisons
            node = node.left if key < node.key else node.right
        return False, comparisons


class BTreeNode:
    def __init__(self, leaf: bool = True):
        self.leaf = leaf
        self.keys: list[str] = []
        self.children: list[BTreeNode] = []


class BTree:
    def __init__(self, terms: Iterable[str], min_degree: int = 3):
        self.t = min_degree
        self.root = BTreeNode()
        for term in terms:
            self.insert(term)

    def search(self, key: str, node: BTreeNode | None = None) -> tuple[bool, int]:
        if node is None:
            node = self.root
        comparisons = 0
        i = 0
        while i < len(node.keys) and key > node.keys[i]:
            comparisons += 1
            i += 1
        if i < len(node.keys):
            comparisons += 1
            if key == node.keys[i]:
                return True, comparisons
        if node.leaf:
            return False, comparisons
        found, child_comparisons = self.search(key, node.children[i])
        return found, comparisons + child_comparisons

    def insert(self, key: str) -> None:
        if self.search(key)[0]:
            return
        root = self.root
        if len(root.keys) == (2 * self.t) - 1:
            new_root = BTreeNode(leaf=False)
            new_root.children.append(root)
            self._split_child(new_root, 0)
            self.root = new_root
            self._insert_non_full(new_root, key)
        else:
            self._insert_non_full(root, key)

    def _split_child(self, parent: BTreeNode, index: int) -> None:
        t = self.t
        full = parent.children[index]
        sibling = BTreeNode(leaf=full.leaf)
        parent.keys.insert(index, full.keys[t - 1])
        parent.children.insert(index + 1, sibling)
        sibling.keys = full.keys[t:]
        full.keys = full.keys[: t - 1]
        if not full.leaf:
            sibling.children = full.children[t:]
            full.children = full.children[:t]

    def _insert_non_full(self, node: BTreeNode, key: str) -> None:
        i = len(node.keys) - 1
        if node.leaf:
            node.keys.append("")
            while i >= 0 and key < node.keys[i]:
                node.keys[i + 1] = node.keys[i]
                i -= 1
            node.keys[i + 1] = key
            return
        while i >= 0 and key < node.keys[i]:
            i -= 1
        i += 1
        if len(node.children[i].keys) == (2 * self.t) - 1:
            self._split_child(node, i)
            if key > node.keys[i]:
                i += 1
        self._insert_non_full(node.children[i], key)


def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, start=1):
            old = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j - 1], dp[j])
            prev = old
    return dp[-1]


def wildcard_to_regex(pattern: str) -> re.Pattern[str]:
    escaped = re.escape(pattern).replace(r"\*", ".*").replace(r"\?", ".")
    return re.compile(f"^{escaped}$")


def kgrams(term: str, k: int = 3) -> set[str]:
    padded = f"${term}$"
    if len(padded) < k:
        return {padded}
    return {padded[i : i + k] for i in range(len(padded) - k + 1)}


def tolerant_terms(query: str, dictionary: list[str], max_distance: int = 2) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    for raw in query.lower().split():
        term = raw.strip()
        if not term:
            continue
        if "*" in term or "?" in term:
            regex = wildcard_to_regex(term)
            output[term] = [candidate for candidate in dictionary if regex.match(candidate)]
            continue
        if term in dictionary:
            output[term] = [term]
            continue
        term_grams = kgrams(term)
        scored = []
        for candidate in dictionary:
            cand_grams = kgrams(candidate)
            jaccard = len(term_grams & cand_grams) / max(len(term_grams | cand_grams), 1)
            distance = edit_distance(term, candidate)
            if distance <= max_distance or jaccard >= 0.25:
                scored.append((distance, -jaccard, candidate))
        output[term] = [candidate for _, _, candidate in sorted(scored)[:5]]
    return output


def compare_normalization(documents: list[Document], queries: list[str]) -> list[dict[str, float | str]]:
    rows = []
    for query in queries:
        relevant_terms = set(preprocess(query, PreprocessOptions(normalization="lemma")))
        for mode in ("stem", "lemma"):
            index = InvertedIndex(documents, PreprocessOptions(normalization=mode))
            results = index.search(query, top_k=5)
            score = 0.0
            if results:
                overlaps = []
                for result in results:
                    doc_terms = set(index.doc_tokens[result.doc_id])
                    overlaps.append(len(relevant_terms & doc_terms) / max(len(relevant_terms | doc_terms), 1))
                score = sum(overlaps) / len(overlaps)
            rows.append({"query": query, "normalization": mode, "avg_jaccard_quality": round(score, 4), "top_docs": ", ".join(r.doc_id for r in results)})
    return rows


def compare_trees(index: InvertedIndex, queries: list[str]) -> list[dict[str, float | int | str | bool]]:
    terms = index.dictionary
    bst = BinarySearchTree(terms)
    btree = BTree(terms, min_degree=4)
    rows = []
    for query in queries:
        for raw in preprocess(query, index.options):
            start = time.perf_counter()
            bst_found, bst_comparisons = bst.search(raw)
            bst_lookup_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            btree_found, btree_comparisons = btree.search(raw)
            btree_lookup_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            postings = index.index.get(raw, {})
            retrieval_ms = (time.perf_counter() - start) * 1000
            rows.append(
                {
                    "term": raw,
                    "bst_found": bst_found,
                    "bst_comparisons": bst_comparisons,
                    "bst_lookup_ms": round(bst_lookup_ms, 5),
                    "btree_found": btree_found,
                    "btree_comparisons": btree_comparisons,
                    "btree_lookup_ms": round(btree_lookup_ms, 5),
                    "retrieval_ms": round(retrieval_ms, 5),
                    "posting_docs": ", ".join(postings),
                }
            )
    return rows


def default_experiment_queries() -> list[str]:
    return [
        "information retrieval",
        "phrase query processing",
        "wildcard correction",
        "binary tree index",
        "semantic meaning",
    ]
