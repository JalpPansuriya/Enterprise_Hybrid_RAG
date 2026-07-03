from pathlib import Path

from app.retrieval.sparse import SparseRetriever, build_sparse_index, tokenize
from app.schemas import DocumentChunk


def test_tokenize_keeps_regulatory_terms() -> None:
    assert tokenize("NBFC-MFI exposure under 45-IA") == ["nbfc-mfi", "exposure", "under", "45-ia"]


def test_sparse_retriever_returns_expected_shape(tmp_path: Path) -> None:
    chunks = [
        DocumentChunk(chunk_id="1", text="capital adequacy and CRAR for NBFC", source_document="a.pdf", page_number=1),
        DocumentChunk(chunk_id="2", text="outsourcing risk management", source_document="a.pdf", page_number=2),
    ]
    index_path = tmp_path / "bm25.pkl"
    build_sparse_index(chunks, index_path)

    results = SparseRetriever(index_path).retrieve("outsourcing risk", top_k=1)

    assert len(results) == 1
    assert results[0].chunk_id == "2"
    assert results[0].retriever == "sparse"
