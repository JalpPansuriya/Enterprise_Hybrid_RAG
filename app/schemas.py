from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    text: str
    source_document: str
    page_number: int
    section: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(DocumentChunk):
    score: float
    retriever: Literal["dense", "sparse", "fusion", "reranker"]


class SourceSentence(BaseModel):
    source_id: str
    chunk_id: str
    text: str
    source_document: str
    page_number: int
    section: Optional[str] = None
    sentence_index: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    source_id: str
    chunk_id: str
    source_document: str
    page_number: int
    section: Optional[str] = None
    excerpt: str


class ClaimVerification(BaseModel):
    claim: str
    source_id: str
    supported: bool
    reason: Optional[str] = None


class VerificationResult(BaseModel):
    integrity_score: float
    claims: list[ClaimVerification] = Field(default_factory=list)


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    verification: Optional[VerificationResult] = None
    latency_ms: dict[str, float] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
