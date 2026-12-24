"""Shared corpus loader and retrieval implementations for Week 13 Embeddings Lab.

Implements three retrieval methods over an identical document corpus:
1. Sentence Transformers (dense semantic bi-encoder embeddings + cosine similarity)
2. TF-IDF (sparse lexical vectorization + cosine similarity)
3. Okapi BM25 (probabilistic lexical ranking with length normalization)
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# Keep Hugging Face / tokenizer output clean and single-process safe on macOS.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Document:
    """Represents a single course-material document in the retrieval corpus."""

    doc_id: str
    title: str
    module: str
    text: str
    path: Path

    def snippet(self, max_chars: int = 160) -> str:
        """Return a single-line content preview excluding metadata headers."""
        body_lines = [
            line.strip()
            for line in self.text.splitlines()
            if line.strip()
            and not line.startswith("Title:")
            and not line.startswith("Course Module:")
        ]
        joined = " ".join(body_lines)
        if len(joined) <= max_chars:
            return joined
        return joined[: max_chars - 3].rstrip() + "..."


@dataclass(frozen=True)
class SearchResult:
    """A single ranked retrieval result."""

    rank: int
    doc_id: str
    title: str
    score: float
    snippet: str


class Retriever(Protocol):
    """Common interface implemented by all three retrieval methods."""

    name: str
    index_time_ms: float

    def search(self, query: str, top_k: int = 5) -> tuple[list[SearchResult], float]:
        """Return top-k SearchResult items and query latency in milliseconds."""
        ...


def tokenize_lexical(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer removing standard English stopwords."""
    tokens = TOKEN_PATTERN.findall(text.lower())
    return [tok for tok in tokens if tok not in ENGLISH_STOP_WORDS]


def load_corpus(corpus_dir: Path | str) -> list[Document]:
    """Load all course-material .txt files from corpus_dir in deterministic order."""
    corpus_path = Path(corpus_dir)
    files = sorted(corpus_path.glob("doc_*.txt"))
    if not files:
        raise FileNotFoundError(f"No doc_*.txt files found in {corpus_path}")

    documents: list[Document] = []
    for file_path in files:
        raw_text = file_path.read_text(encoding="utf-8").strip()
        title = file_path.stem
        module = "General"
        for line in raw_text.splitlines():
            if line.startswith("Title:"):
                title = line.removeprefix("Title:").strip()
            elif line.startswith("Course Module:"):
                module = line.removeprefix("Course Module:").strip()
        documents.append(
            Document(
                doc_id=file_path.name,
                title=title,
                module=module,
                text=raw_text,
                path=file_path,
            )
        )
    return documents


def _format_results(
    documents: list[Document],
    scores: np.ndarray,
    top_k: int,
) -> list[SearchResult]:
    """Sort scores descending and wrap top-k entries as SearchResult objects."""
    k = min(top_k, len(documents))
    ranked_indices = np.argsort(-scores, kind="mergesort")[:k]
    return [
        SearchResult(
            rank=rank,
            doc_id=documents[idx].doc_id,
            title=documents[idx].title,
            score=float(scores[idx]),
            snippet=documents[idx].snippet(),
        )
        for rank, idx in enumerate(ranked_indices, start=1)
    ]


class SentenceTransformerRetriever:
    """Dense semantic retrieval using a lightweight local Sentence Transformer."""

    def __init__(
        self,
        documents: list[Document],
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "cpu",
    ) -> None:
        self.name = "Sentence Transformers"
        self.model_name = model_name
        self.documents = documents

        t0 = time.perf_counter()
        self.model = SentenceTransformer(model_name, device=device)
        texts = [doc.text for doc in documents]
        self.doc_embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.index_time_ms = (time.perf_counter() - t0) * 1000.0

    def search(self, query: str, top_k: int = 5) -> tuple[list[SearchResult], float]:
        t0 = time.perf_counter()
        query_emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        # Embeddings are L2-normalized, so dot product equals cosine similarity.
        scores = self.doc_embeddings @ query_emb
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return _format_results(self.documents, scores, top_k), latency_ms


class TfidfRetriever:
    """Sparse lexical retrieval using TF-IDF (unigrams + bigrams) and cosine similarity."""

    def __init__(self, documents: list[Document]) -> None:
        self.name = "TF-IDF"
        self.documents = documents

        t0 = time.perf_counter()
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.doc_matrix = self.vectorizer.fit_transform([doc.text for doc in documents])
        self.index_time_ms = (time.perf_counter() - t0) * 1000.0

    def search(self, query: str, top_k: int = 5) -> tuple[list[SearchResult], float]:
        t0 = time.perf_counter()
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).ravel()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return _format_results(self.documents, scores, top_k), latency_ms


class Bm25Retriever:
    """Probabilistic lexical retrieval using Okapi BM25."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.name = "BM25"
        self.documents = documents

        t0 = time.perf_counter()
        tokenized_docs = [tokenize_lexical(doc.text) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs, k1=k1, b=b)
        self.index_time_ms = (time.perf_counter() - t0) * 1000.0

    def search(self, query: str, top_k: int = 5) -> tuple[list[SearchResult], float]:
        t0 = time.perf_counter()
        query_tokens = tokenize_lexical(query)
        scores = np.asarray(self.bm25.get_scores(query_tokens), dtype=float)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return _format_results(self.documents, scores, top_k), latency_ms


def build_all_retrievers(
    documents: list[Document],
    model_name: str = DEFAULT_MODEL_NAME,
) -> list[Retriever]:
    """Instantiate all three retrievers over the exact same document list."""
    return [
        SentenceTransformerRetriever(documents, model_name=model_name),
        TfidfRetriever(documents),
        Bm25Retriever(documents),
    ]
