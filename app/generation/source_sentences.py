from __future__ import annotations

import re

from app.schemas import RetrievedChunk, SourceSentence


def build_source_sentences(
    chunks: list[RetrievedChunk],
    max_chunks: int = 5,
    max_sentences: int = 30,
    min_chars: int = 25,
) -> list[SourceSentence]:
    sources: list[SourceSentence] = []
    for chunk in chunks[:max_chunks]:
        for sentence_index, sentence in enumerate(split_sentences(chunk.text), start=1):
            if len(sentence) < min_chars:
                continue
            sources.append(
                SourceSentence(
                    source_id=f"S{len(sources) + 1}",
                    chunk_id=chunk.chunk_id,
                    text=sentence,
                    source_document=chunk.source_document,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    sentence_index=sentence_index,
                    metadata=dict(chunk.metadata),
                )
            )
            if len(sources) >= max_sentences:
                return sources
    return sources


def split_sentences(text: str) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []

    parts = re.split(r"(?<=[.!?])\s+(?=(?:[A-Z0-9(]))", normalized)
    sentences: list[str] = []
    for part in parts:
        stripped = part.strip()
        if not stripped:
            continue
        sentences.extend(_split_long_semicolon_sentence(stripped))
    return [sentence.strip(" ;") for sentence in sentences if sentence.strip(" ;")]


def _split_long_semicolon_sentence(sentence: str, max_chars: int = 700) -> list[str]:
    if len(sentence) <= max_chars or ";" not in sentence:
        return [sentence]

    pieces = [piece.strip() for piece in sentence.split(";") if piece.strip()]
    if len(pieces) <= 1:
        return [sentence]
    return [piece if piece.endswith(('.', '!', '?')) else f"{piece}." for piece in pieces]
