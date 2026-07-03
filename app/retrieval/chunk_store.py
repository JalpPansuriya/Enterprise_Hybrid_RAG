import json
from pathlib import Path

from app.schemas import DocumentChunk


def load_chunks(chunks_path: Path) -> list[DocumentChunk]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}. Run `python -m scripts.ingest` first.")

    chunks: list[DocumentChunk] = []
    with chunks_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                chunks.append(DocumentChunk.model_validate(json.loads(stripped)))
            except Exception as exc:
                raise ValueError(f"Invalid chunk JSON on line {line_number} in {chunks_path}") from exc

    if not chunks:
        raise ValueError(f"No chunks loaded from {chunks_path}")
    return chunks


def chunks_by_id(chunks: list[DocumentChunk]) -> dict[str, DocumentChunk]:
    return {chunk.chunk_id: chunk for chunk in chunks}
