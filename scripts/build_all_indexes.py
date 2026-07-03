from app.config import get_settings
from app.retrieval.chunk_store import load_chunks
from app.retrieval.dense import build_dense_index
from app.retrieval.sparse import build_sparse_index


def main() -> None:
    settings = get_settings()
    chunks = load_chunks(settings.resolve_path(settings.chunks_path))

    dense_count = build_dense_index(
        chunks=chunks,
        chroma_dir=settings.resolve_path(settings.chroma_dir),
        embedding_model=settings.embedding_model,
        model_cache_dir=settings.resolve_path(settings.model_cache_dir),
    )
    print(f"Dense index complete: {dense_count} chunks")

    sparse_count = build_sparse_index(
        chunks=chunks,
        index_path=settings.resolve_path(settings.sparse_index_path),
    )
    print(f"Sparse index complete: {sparse_count} chunks")


if __name__ == "__main__":
    main()
