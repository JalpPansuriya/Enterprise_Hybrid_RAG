from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass

from app.config import Settings
from app.generation.gemini_client import GeminiTextClient
from app.generation.prompts import build_answer_prompt
from app.generation.source_sentences import build_source_sentences
from app.generation.verifier import CitationVerifier
from app.query_router import route_query
from app.retrieval.dense import DenseRetriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.sparse import SparseRetriever
from app.schemas import Citation, QueryResponse, SourceSentence


MAX_GENERATION_CHUNKS = 5
MAX_SOURCE_SENTENCES = 30
SOURCE_MARKER_RE = re.compile(r"\[((?:S\d+\s*,?\s*)+)\]")
SOURCE_ID_RE = re.compile(r"S\d+")


@dataclass
class RagPipeline:
    settings: Settings

    def __post_init__(self) -> None:
        self.dense = DenseRetriever(
            chroma_dir=self.settings.resolve_path(self.settings.chroma_dir),
            embedding_model=self.settings.embedding_model,
            model_cache_dir=self.settings.resolve_path(self.settings.model_cache_dir),
        )
        self.sparse = SparseRetriever(index_path=self.settings.resolve_path(self.settings.sparse_index_path))
        model_cache_dir = self.settings.resolve_path(self.settings.model_cache_dir)
        model_cache_dir.mkdir(parents=True, exist_ok=True)
        self.reranker = CrossEncoderReranker(self.settings.reranker_model, model_cache_dir=str(model_cache_dir))

    async def answer(self, question: str, top_k: int = MAX_GENERATION_CHUNKS) -> QueryResponse:
        if not question.strip():
            raise ValueError("Question must not be empty.")
        total_start = time.perf_counter()
        routed = route_query(question)
        if routed is not None:
            return QueryResponse(
                answer=routed.answer,
                citations=[],
                verification=None,
                latency_ms={
                    "routed_small_talk": 1.0,
                    "total": _elapsed_ms(total_start),
                },
            )
        if not self.settings.llm_api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY is required for generation and citation verification.")

        timings: dict[str, float] = {}

        retrieval_start = time.perf_counter()
        dense_task = asyncio.to_thread(self.dense.retrieve, question, 20)
        sparse_task = asyncio.to_thread(self.sparse.retrieve, question, 20)
        dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task)
        timings["retrieval"] = _elapsed_ms(retrieval_start)
        timings["dense_results"] = float(len(dense_results))
        timings["sparse_results"] = float(len(sparse_results))

        fusion_start = time.perf_counter()
        fused = reciprocal_rank_fusion([dense_results, sparse_results], k=self.settings.rrf_k, top_k=30)
        timings["fusion"] = _elapsed_ms(fusion_start)
        if not fused:
            raise LookupError("No relevant chunks were retrieved for this question.")

        rerank_start = time.perf_counter()
        reranked = await asyncio.to_thread(self.reranker.rerank, question, fused, top_k)
        timings["reranking"] = _elapsed_ms(rerank_start)
        if not reranked:
            reranked = fused[:top_k]

        sentence_start = time.perf_counter()
        sentence_sources = build_source_sentences(
            reranked,
            max_chunks=min(top_k, MAX_GENERATION_CHUNKS),
            max_sentences=MAX_SOURCE_SENTENCES,
        )
        timings["sentence_sources"] = _elapsed_ms(sentence_start)
        timings["source_sentences"] = float(len(sentence_sources))
        if not sentence_sources:
            raise LookupError("No sentence-level source context was available for this question.")

        client = GeminiTextClient(api_key=self.settings.llm_api_key, model=self.settings.gemini_model)

        generation_start = time.perf_counter()
        prompt = build_answer_prompt(question, sentence_sources)
        answer = await asyncio.to_thread(client.complete, prompt, 0.0, 1400)
        timings["generation"] = _elapsed_ms(generation_start)

        verification_start = time.perf_counter()
        verification = await asyncio.to_thread(CitationVerifier(client).verify, answer, sentence_sources)
        timings["verification"] = _elapsed_ms(verification_start)
        timings["total"] = _elapsed_ms(total_start)

        return QueryResponse(
            answer=answer,
            citations=_citations_from_sources(sentence_sources, answer),
            verification=verification,
            latency_ms=timings,
        )


def _citations_from_sources(sources: list[SourceSentence], answer: str) -> list[Citation]:
    cited_ids = set()
    for citation_block in SOURCE_MARKER_RE.findall(answer):
        cited_ids.update(SOURCE_ID_RE.findall(citation_block))
    citations: list[Citation] = []
    for source in sources:
        if source.source_id not in cited_ids:
            continue
        citations.append(
            Citation(
                source_id=source.source_id,
                chunk_id=source.chunk_id,
                source_document=source.source_document,
                page_number=source.page_number,
                section=source.section,
                excerpt=_excerpt(source.text),
            )
        )
    return citations


def _excerpt(text: str, max_chars: int = 500) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
