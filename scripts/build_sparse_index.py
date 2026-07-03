import argparse
from pathlib import Path

from app.config import get_settings
from app.retrieval.chunk_store import load_chunks
from app.retrieval.sparse import build_sparse_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the BM25 sparse index.")
    parser.add_argument("--chunks", type=Path, default=None, help="Path to chunks JSONL.")
    parser.add_argument("--index", type=Path, default=None, help="BM25 pickle output path.")
    args = parser.parse_args()

    settings = get_settings()
    chunks_path = settings.resolve_path(args.chunks or settings.chunks_path)
    index_path = settings.resolve_path(args.index or settings.sparse_index_path)

    chunks = load_chunks(chunks_path)
    count = build_sparse_index(chunks=chunks, index_path=index_path)
    print(f"Indexed {count} chunks into BM25 at {index_path}")


if __name__ == "__main__":
    main()
