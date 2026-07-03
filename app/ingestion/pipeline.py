import json
from pathlib import Path
from typing import Optional

from app.ingestion.chunker import ChunkingOptions, chunk_pdf_pages
from app.ingestion.pdf_loader import extract_pdf_pages
from app.schemas import DocumentChunk


def ingest_pdfs(
    pdf_paths: list[Path],
    output_path: Path,
    sample_path: Path,
    options: Optional[ChunkingOptions] = None,
) -> list[DocumentChunk]:
    all_chunks: list[DocumentChunk] = []
    for pdf_path in pdf_paths:
        pages = extract_pdf_pages(pdf_path)
        all_chunks.extend(chunk_pdf_pages(pages, options=options))

    _write_chunks_jsonl(all_chunks, output_path)
    _write_sample_report(all_chunks, sample_path)
    return all_chunks


def _write_chunks_jsonl(chunks: list[DocumentChunk], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")


def _write_sample_report(chunks: list[DocumentChunk], sample_path: Path, sample_size: int = 20) -> None:
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    selected = _sample_chunks(chunks, sample_size)
    with sample_path.open("w", encoding="utf-8") as file:
        file.write("# Chunk Quality Samples\n\n")
        file.write(f"Total chunks: {len(chunks)}\n\n")
        for chunk in selected:
            file.write(f"## {chunk.chunk_id}\n\n")
            file.write(f"- Source: `{chunk.source_document}`\n")
            file.write(f"- Page: {chunk.page_number}")
            end_page = chunk.metadata.get("end_page")
            if end_page and end_page != chunk.page_number:
                file.write(f"-{end_page}")
            file.write("\n")
            file.write(f"- Section: {chunk.section or 'Unknown'}\n")
            file.write(f"- Words: {chunk.metadata.get('word_count', 'Unknown')}\n\n")
            preview = chunk.text[:1800]
            if len(chunk.text) > len(preview):
                preview += "..."
            file.write(preview)
            file.write("\n\n---\n\n")


def _sample_chunks(chunks: list[DocumentChunk], sample_size: int) -> list[DocumentChunk]:
    if len(chunks) <= sample_size:
        return chunks
    step = max(len(chunks) // sample_size, 1)
    sampled = chunks[::step][:sample_size]
    if chunks[-1] not in sampled:
        sampled[-1] = chunks[-1]
    return sampled
