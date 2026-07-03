import argparse
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings
from app.ingestion.chunker import ChunkingOptions
from app.ingestion.pipeline import ingest_pdfs


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse source PDFs into chunk JSONL.")
    parser.add_argument("pdfs", nargs="*", type=Path, help="PDF paths to ingest. Defaults to PDFs in project root.")
    parser.add_argument("--output", type=Path, default=None, help="Chunk JSONL output path.")
    parser.add_argument("--samples", type=Path, default=None, help="Markdown sample report path.")
    parser.add_argument("--target-words", type=int, default=450, help="Target words per chunk.")
    parser.add_argument("--max-words", type=int, default=650, help="Maximum words per chunk.")
    parser.add_argument("--min-words", type=int, default=80, help="Minimum preferred words before flushing a chunk.")
    args = parser.parse_args()

    settings = get_settings()
    pdf_paths = [_resolve_path(path) for path in args.pdfs] if args.pdfs else sorted(PROJECT_ROOT.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit("No PDF files found. Pass PDFs explicitly or place them in the project root.")

    output_path = settings.resolve_path(args.output or settings.chunks_path)
    sample_path = settings.resolve_path(args.samples or settings.chunk_samples_path)
    chunks = ingest_pdfs(
        pdf_paths=pdf_paths,
        output_path=output_path,
        sample_path=sample_path,
        options=ChunkingOptions(
            target_words=args.target_words,
            max_words=args.max_words,
            min_words=args.min_words,
        ),
    )

    print(f"Ingested {len(pdf_paths)} PDF(s).")
    print(f"Created {len(chunks)} chunks.")
    print(f"Chunks: {output_path}")
    print(f"Samples: {sample_path}")


def _resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


if __name__ == "__main__":
    main()
