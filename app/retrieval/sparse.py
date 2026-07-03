from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.schemas import DocumentChunk, RetrievedChunk


@dataclass
class SparseIndex:
    chunks: list[DocumentChunk]
    tokenized_corpus: list[list[str]]
    bm25: BM25Okapi


class SparseRetriever:
    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self._index: SparseIndex | None = None

    @property
    def index(self) -> SparseIndex:
        if self._index is None:
            self._index = load_sparse_index(self.index_path)
        return self._index

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        tokens = tokenize(query)
        scores = self.index.bm25.get_scores(tokens)
        query_terms = set(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (float(scores[i]), _overlap_count(query_terms, self.index.tokenized_corpus[i])),
            reverse=True,
        )[:top_k]

        results: list[RetrievedChunk] = []
        for index in ranked_indices:
            score = float(scores[index])
            chunk = self.index.chunks[index]
            results.append(
                RetrievedChunk(
                    **chunk.model_dump(),
                    score=score,
                    retriever="sparse",
                )
            )
        return results


def build_sparse_index(chunks: list[DocumentChunk], index_path: Path) -> int:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tokenized_corpus = [tokenize(chunk.text) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    sparse_index = SparseIndex(chunks=chunks, tokenized_corpus=tokenized_corpus, bm25=bm25)
    with index_path.open("wb") as file:
        pickle.dump(sparse_index, file)
    return len(chunks)


def load_sparse_index(index_path: Path) -> SparseIndex:
    if not index_path.exists():
        raise FileNotFoundError(f"Sparse index not found: {index_path}. Run `python -m scripts.build_sparse_index` first.")
    with index_path.open("rb") as file:
        index = pickle.load(file)
    if not isinstance(index, SparseIndex):
        raise TypeError(f"Unexpected sparse index payload in {index_path}")
    return index


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-_.]*", text.lower())


def _overlap_count(query_terms: set[str], document_terms: list[str]) -> int:
    return len(query_terms.intersection(document_terms))
