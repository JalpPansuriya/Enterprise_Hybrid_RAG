import argparse
from pathlib import Path

from app.config import get_settings
from app.retrieval.chunk_store import load_chunks
from app.retrieval.dense import build_dense_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the ChromaDB dense vector index.")
    parser.add_argument("--chunks", type=Path, default=None, help="Path to chunks JSONL.")
    parser.add_argument("--chroma-dir", type=Path, default=None, help="Chroma persistence directory.")
    parser.add_argument("--embedding-model", default=None, help="SentenceTransformers embedding model.")
    parser.add_argument("--model-cache-dir", type=Path, default=None, help="Local model cache directory.")
    args = parser.parse_args()

    settings = get_settings()
    chunks_path = settings.resolve_path(args.chunks or settings.chunks_path)
    chroma_dir = settings.resolve_path(args.chroma_dir or settings.chroma_dir)
    embedding_model = args.embedding_model or settings.embedding_model
    model_cache_dir = settings.resolve_path(args.model_cache_dir or settings.model_cache_dir)

    chunks = load_chunks(chunks_path)
    count = build_dense_index(
        chunks=chunks,
        chroma_dir=chroma_dir,
        embedding_model=embedding_model,
        model_cache_dir=model_cache_dir,
    )
    print(f"Indexed {count} chunks into ChromaDB at {chroma_dir}")


if __name__ == "__main__":
    main()
