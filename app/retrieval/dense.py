from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_DEFAULT_MODEL_CACHE_DIR = Path(__file__).resolve().parents[2] / "storage" / "model_cache"


def _set_model_cache_env(model_cache_dir: Path, override: bool = False) -> None:
    hf_home = model_cache_dir / "huggingface"
    xdg_cache = model_cache_dir / "xdg"
    values = {
        "HF_HOME": str(hf_home),
        "HF_HUB_CACHE": str(hf_home / "hub"),
        "HF_XET_CACHE": str(hf_home / "xet"),
        "XDG_CACHE_HOME": str(xdg_cache),
        "HF_HUB_DISABLE_XET": "1",
    }
    for key, value in values.items():
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)


_set_model_cache_env(_DEFAULT_MODEL_CACHE_DIR)

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from app.schemas import DocumentChunk, RetrievedChunk


COLLECTION_NAME = "rbi_nbfc_chunks"


class DenseRetriever:
    def __init__(self, chroma_dir: Path, embedding_model: str, model_cache_dir: Path | None = None) -> None:
        self.chroma_dir = chroma_dir
        self.embedding_model_name = embedding_model
        self.model_cache_dir = model_cache_dir
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._model: SentenceTransformer | None = None
        self._collection: Collection | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            if self.model_cache_dir:
                _prepare_model_cache_env(self.model_cache_dir)
            self._model = SentenceTransformer(
                self.embedding_model_name,
                cache_folder=str(self.model_cache_dir) if self.model_cache_dir else None,
            )
        return self._model

    @property
    def collection(self) -> Collection:
        if self._collection is None:
            self._collection = self._client.get_collection(COLLECTION_NAME)
        return self._collection

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        embedding = self.model.encode([query], normalize_embeddings=True)[0].tolist()
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return _query_results_to_chunks(results)


def build_dense_index(
    chunks: list[DocumentChunk],
    chroma_dir: Path,
    embedding_model: str,
    model_cache_dir: Path | None = None,
    batch_size: int = 64,
) -> int:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    if model_cache_dir:
        _prepare_model_cache_env(model_cache_dir)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    model = SentenceTransformer(embedding_model, cache_folder=str(model_cache_dir) if model_cache_dir else None)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk.text for chunk in batch]
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            documents=texts,
            metadatas=[_metadata_for_chroma(chunk) for chunk in batch],
            embeddings=embeddings,
        )

    return len(chunks)


def _metadata_for_chroma(chunk: DocumentChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "source_document": chunk.source_document,
        "page_number": chunk.page_number,
        "section": chunk.section or "",
        "end_page": int(chunk.metadata.get("end_page") or chunk.page_number),
        "word_count": int(chunk.metadata.get("word_count") or 0),
    }


def _query_results_to_chunks(results: dict[str, Any]) -> list[RetrievedChunk]:
    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved: list[RetrievedChunk] = []
    for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
        score = 1.0 - float(distance)
        retrieved.append(
            RetrievedChunk(
                chunk_id=str(chunk_id),
                text=text,
                source_document=str(metadata.get("source_document", "")),
                page_number=int(metadata.get("page_number", 0)),
                section=str(metadata.get("section") or "") or None,
                metadata={
                    "end_page": int(metadata.get("end_page") or metadata.get("page_number") or 0),
                    "word_count": int(metadata.get("word_count") or 0),
                },
                score=score,
                retriever="dense",
            )
        )
    return retrieved


def _prepare_model_cache_env(model_cache_dir: Path) -> None:
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    hf_home = model_cache_dir / "huggingface"
    xdg_cache = model_cache_dir / "xdg"
    hf_home.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    _set_model_cache_env(model_cache_dir, override=True)
