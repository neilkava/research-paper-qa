"""Central configuration, read from environment variables / .env."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Postgres / pgvector ---
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    db_pool_min: int = 1
    db_pool_max: int = 8

    # --- Document storage (raw PDFs) ---
    # If s3_bucket is set, PDFs go to s3://{s3_bucket}/{s3_prefix}{arxiv_id}.pdf,
    # otherwise to local_storage_dir.
    s3_bucket: str | None = None
    s3_prefix: str = "papers/"
    aws_region: str = "us-east-1"
    local_storage_dir: str = "./data/pdfs"

    # --- Models ---
    # "hash" backends are deterministic offline stand-ins used in tests.
    embedding_backend: Literal["sentence-transformers", "hash"] = "sentence-transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    # bge models expect this prefix on queries (not on passages)
    query_instruction: str = "Represent this sentence for searching relevant passages: "

    reranker_backend: Literal["cross-encoder", "none", "lexical"] = "cross-encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    llm_provider: Literal["anthropic", "openai", "fake"] = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.0
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None

    # --- Chunking ---
    chunk_words: int = 220
    chunk_overlap_words: int = 40

    # --- Retrieval ---
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    candidates_per_retriever: int = 50  # top-N from each of BM25 and dense
    rrf_k: int = 60
    rerank_candidates: int = 30  # how many fused results go to the cross-encoder
    final_top_k: int = 5  # contexts handed to the LLM

    # --- API ---
    admin_api_key: str | None = None  # required for POST /ingest when set
    cors_origins: str = "*"


@lru_cache
def get_settings() -> Settings:
    return Settings()
