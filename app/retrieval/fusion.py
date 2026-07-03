from app.schemas import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = 60,
    top_k: int = 30,
) -> list[RetrievedChunk]:
    scores: dict[str, float] = {}
    best_chunk: dict[str, RetrievedChunk] = {}

    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk.chunk_id not in best_chunk or chunk.score > best_chunk[chunk.chunk_id].score:
                best_chunk[chunk.chunk_id] = chunk

    ranked_ids = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)[:top_k]
    fused: list[RetrievedChunk] = []
    for chunk_id in ranked_ids:
        chunk = best_chunk[chunk_id]
        fused.append(
            RetrievedChunk(
                **chunk.model_dump(exclude={"score", "retriever"}),
                score=scores[chunk_id],
                retriever="fusion",
            )
        )
    return fused
