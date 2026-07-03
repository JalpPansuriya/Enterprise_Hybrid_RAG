from app.retrieval.fusion import reciprocal_rank_fusion
from app.schemas import RetrievedChunk


def test_rrf_boosts_chunks_seen_by_multiple_retrievers() -> None:
    dense = [_chunk("a", 0.9, "dense"), _chunk("b", 0.8, "dense")]
    sparse = [_chunk("b", 12.0, "sparse"), _chunk("c", 8.0, "sparse")]

    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_k=3)

    assert [chunk.chunk_id for chunk in fused] == ["b", "a", "c"]
    assert fused[0].retriever == "fusion"


def _chunk(chunk_id: str, score: float, retriever: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=f"text {chunk_id}",
        source_document="doc.pdf",
        page_number=1,
        section=None,
        metadata={},
        score=score,
        retriever=retriever,
    )
