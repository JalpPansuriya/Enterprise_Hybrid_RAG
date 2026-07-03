from app.generation.source_sentences import build_source_sentences, split_sentences
from app.schemas import RetrievedChunk


def test_split_sentences_splits_basic_regulatory_text() -> None:
    text = "NBFCs have four layers. The Top Layer is ideally expected to be empty."

    assert split_sentences(text) == [
        "NBFCs have four layers.",
        "The Top Layer is ideally expected to be empty.",
    ]


def test_build_source_sentences_preserves_chunk_metadata_and_caps_sources() -> None:
    chunks = [
        _chunk(
            "c1",
            "NBFCs have four layers. The Top Layer is ideally expected to be empty. Short.",
        ),
        _chunk("c2", "Overseas investment shall not exceed 100 percent of NOF."),
    ]

    sources = build_source_sentences(chunks, max_chunks=2, max_sentences=2, min_chars=20)

    assert [source.source_id for source in sources] == ["S1", "S2"]
    assert sources[0].chunk_id == "c1"
    assert sources[0].source_document == "doc.pdf"
    assert sources[0].page_number == 12
    assert sources[0].section == "Section 1"
    assert sources[0].metadata["end_page"] == 13
    assert sources[1].text == "The Top Layer is ideally expected to be empty."


def _chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source_document="doc.pdf",
        page_number=12,
        section="Section 1",
        metadata={"end_page": 13},
        score=1.0,
        retriever="reranker",
    )
