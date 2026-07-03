import re
from dataclasses import dataclass
from typing import Optional

from app.ingestion.pdf_loader import PageText
from app.schemas import DocumentChunk


@dataclass(frozen=True)
class ChunkingOptions:
    target_words: int = 450
    max_words: int = 650
    min_words: int = 80


def chunk_pdf_pages(pages: list[PageText], options: Optional[ChunkingOptions] = None) -> list[DocumentChunk]:
    if not pages:
        return []

    options = options or ChunkingOptions()
    source_path = pages[0].source_path
    source_document = source_path.name
    source_slug = _slugify(source_path.stem)
    active_section: Optional[str] = None
    chunks: list[DocumentChunk] = []
    pending_parts: list[str] = []
    pending_start_page: Optional[int] = None
    pending_end_page: Optional[int] = None
    pending_section: Optional[str] = None

    def flush() -> None:
        nonlocal pending_parts, pending_start_page, pending_end_page, pending_section
        if not pending_parts or pending_start_page is None:
            return
        text = "\n\n".join(pending_parts).strip()
        if not text:
            return
        chunk_number = len(chunks) + 1
        word_count = _count_words(text)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source_slug}_p{pending_start_page}_c{chunk_number:04d}",
                text=text,
                source_document=source_document,
                page_number=pending_start_page,
                section=pending_section,
                metadata={
                    "end_page": pending_end_page or pending_start_page,
                    "word_count": word_count,
                },
            )
        )
        pending_parts = []
        pending_start_page = None
        pending_end_page = None
        pending_section = None

    for page in pages:
        blocks = _page_blocks(page.text)
        for block in blocks:
            if _looks_like_heading(block):
                if pending_parts and _count_words(" ".join(pending_parts)) >= options.min_words:
                    flush()
                active_section = block[:180]
                continue

            for segment in _split_oversized_block(block, options.max_words):
                segment_words = _count_words(segment)
                pending_words = _count_words(" ".join(pending_parts))

                if pending_parts and pending_words + segment_words > options.target_words:
                    if pending_words >= options.min_words or segment_words >= options.min_words:
                        flush()

                if pending_start_page is None:
                    pending_start_page = page.page_number
                    pending_section = active_section

                pending_end_page = page.page_number
                pending_parts.append(segment)

                if _count_words(" ".join(pending_parts)) >= options.max_words:
                    flush()

    flush()
    return chunks


def _page_blocks(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines()]
    blocks: list[str] = []
    current: list[str] = []

    def flush_current() -> None:
        nonlocal current
        if current:
            blocks.append(" ".join(current).strip())
            current = []

    for line in lines:
        if not line:
            flush_current()
            continue
        if _looks_like_heading(line):
            flush_current()
            blocks.append(line)
            continue
        current.append(line)

    flush_current()
    return [block for block in blocks if block]


def _split_oversized_block(text: str, max_words: int) -> list[str]:
    if _count_words(text) <= max_words:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    segments: list[str] = []
    current: list[str] = []

    for sentence in sentences:
        if not sentence:
            continue
        if current and _count_words(" ".join(current + [sentence])) > max_words:
            segments.append(" ".join(current).strip())
            current = []
        current.append(sentence)

    if current:
        segments.append(" ".join(current).strip())

    return segments or [text]


def _looks_like_heading(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    word_count = _count_words(stripped)
    if word_count > 18:
        return False
    lowered = stripped.lower()
    heading_prefixes = (
        "chapter",
        "annex",
        "annexure",
        "appendix",
        "part ",
        "notification",
        "master direction",
    )
    if lowered.startswith(heading_prefixes):
        return True
    if re.match(r"^\d+(\.\d+)*[.)]?\s+[A-Z]", stripped) and word_count <= 10:
        return True
    letters = [char for char in stripped if char.isalpha()]
    if letters and sum(1 for char in letters if char.isupper()) / len(letters) > 0.75:
        return True
    return False


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.lower()).strip("_")
    return slug[:80] or "document"
