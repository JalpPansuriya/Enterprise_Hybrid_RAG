from dataclasses import dataclass
from pathlib import Path

import fitz


@dataclass(frozen=True)
class PageText:
    source_path: Path
    page_number: int
    text: str


def extract_pdf_pages(pdf_path: Path) -> list[PageText]:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[PageText] = []
    with fitz.open(pdf_path) as document:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            text = page.get_text("text", sort=True)
            cleaned = _clean_page_text(text)
            if cleaned:
                pages.append(
                    PageText(
                        source_path=pdf_path,
                        page_number=page_index + 1,
                        text=cleaned,
                    )
                )
    return pages


def _clean_page_text(text: str) -> str:
    lines = []
    for line in text.replace("\x0c", "\n").splitlines():
        stripped = " ".join(line.strip().split())
        if not stripped:
            continue
        if _looks_like_page_marker(stripped):
            continue
        lines.append(stripped)
    return "\n".join(lines).strip()


def _looks_like_page_marker(text: str) -> bool:
    compact = text.replace(" ", "")
    return compact.startswith("-") and compact.endswith("-") and compact.strip("-").isdigit()
