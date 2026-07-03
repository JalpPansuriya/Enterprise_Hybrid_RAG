from __future__ import annotations

from pathlib import Path

from sentence_transformers import CrossEncoder

from app.retrieval.dense import _prepare_model_cache_env

from app.schemas import RetrievedChunk


class CrossEncoderReranker:
    def __init__(self, model_name: str, model_cache_dir: str | None = None) -> None:
        self.model_name = model_name
        self.model_cache_dir = model_cache_dir
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            if self.model_cache_dir:
                _prepare_model_cache_env(Path(self.model_cache_dir))
            self._model = CrossEncoder(self.model_name, cache_folder=self.model_cache_dir)
        return self._model

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 6) -> list[RetrievedChunk]:
        if not candidates:
            return []
        pairs = [(query, candidate.text) for candidate in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda item: float(item[1]), reverse=True)[:top_k]
        return [
            RetrievedChunk(
                **chunk.model_dump(exclude={"score", "retriever"}),
                score=float(score),
                retriever="reranker",
            )
            for chunk, score in ranked
        ]
