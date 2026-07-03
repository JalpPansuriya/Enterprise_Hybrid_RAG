from functools import lru_cache
from pathlib import Path
from typing import Optional
import os

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash", alias="GEMINI_MODEL")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RERANKER_MODEL",
    )
    model_cache_dir: Path = Field(default=Path("storage/model_cache"), alias="MODEL_CACHE_DIR")
    chunks_path: Path = Field(default=Path("data/processed/chunks.jsonl"), alias="CHUNKS_PATH")
    chunk_samples_path: Path = Field(
        default=Path("data/samples/chunk_samples.md"),
        alias="CHUNK_SAMPLES_PATH",
    )
    chroma_dir: Path = Field(default=Path("storage/chroma"), alias="CHROMA_DIR")
    sparse_index_path: Path = Field(default=Path("storage/sparse/bm25.pkl"), alias="SPARSE_INDEX_PATH")
    rrf_k: int = Field(default=60, alias="RRF_K")

    def resolve_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path

    @property
    def llm_api_key(self) -> Optional[str]:
        return self.gemini_api_key or os.getenv("GOOGLE_API_KEY")


@lru_cache
def get_settings() -> Settings:
    return Settings()
