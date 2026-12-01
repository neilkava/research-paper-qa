"""Postgres connection pool and schema management."""

from __future__ import annotations

from importlib import resources

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from .config import Settings, get_settings

_pool: ConnectionPool | None = None


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)


def init_schema(settings: Settings | None = None) -> None:
    """Create the extension, tables and indexes (idempotent)."""
    s = settings or get_settings()
    sql = resources.files("arxiv_rag").joinpath("schema.sql").read_text()
    sql = sql.replace("{dim}", str(s.embedding_dim))
    with psycopg.connect(s.database_url, autocommit=True) as conn:
        conn.execute(sql)


def get_pool(settings: Settings | None = None) -> ConnectionPool:
    global _pool
    if _pool is None:
        s = settings or get_settings()
        init_schema(s)  # vector type must exist before register_vector
        _pool = ConnectionPool(
            s.database_url,
            min_size=s.db_pool_min,
            max_size=s.db_pool_max,
            configure=_configure,
            open=True,
        )
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def refresh_bm25_stats(conn: psycopg.Connection) -> None:
    conn.execute(
        """
        INSERT INTO bm25_stats (id, n_docs, avg_len)
        SELECT 1, count(*), COALESCE(avg(n_terms), 0) FROM chunks
        ON CONFLICT (id) DO UPDATE SET n_docs = EXCLUDED.n_docs, avg_len = EXCLUDED.avg_len
        """
    )
