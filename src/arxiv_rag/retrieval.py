"""Hybrid retrieval: Okapi BM25 (in SQL) + pgvector dense search, RRF fusion, cross-encoder rerank."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from psycopg_pool import ConnectionPool

from .config import Settings, get_settings
from .db import get_pool
from .models import Embedder, Reranker, get_embedder, get_reranker

Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk_id: int
    arxiv_id: str
    title: str
    content: str
    page_start: int
    page_end: int
    section: str | None
    url: str | None
    chunk_index: int
    score: float  # final score for the mode used
    scores: dict[str, float] = field(default_factory=dict)  # per-stage scores / ranks


# BM25 with Lucene-style smoothed IDF:  idf = ln(1 + (N - df + 0.5) / (df + 0.5))
# score(d, q) = Σ_t∈q idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))
BM25_SQL = """
WITH q AS (
    SELECT DISTINCT lexeme AS term FROM unnest(to_tsvector('english', %(query)s))
),
s AS (
    SELECT n_docs, GREATEST(avg_len, 1e-9) AS avg_len FROM bm25_stats WHERE id = 1
),
idf AS (
    SELECT ct.term, ln(1 + (s.n_docs - count(*) + 0.5) / (count(*) + 0.5)) AS idf
    FROM chunk_terms ct JOIN q USING (term) CROSS JOIN s
    GROUP BY ct.term, s.n_docs
)
SELECT ct.chunk_id,
       sum(idf.idf * ct.tf * (%(k1)s + 1)
           / (ct.tf + %(k1)s * (1 - %(b)s + %(b)s * c.n_terms / s.avg_len))) AS score
FROM chunk_terms ct
JOIN idf USING (term)
JOIN chunks c ON c.id = ct.chunk_id
CROSS JOIN s
GROUP BY ct.chunk_id
ORDER BY score DESC, ct.chunk_id
LIMIT %(limit)s
"""

DENSE_SQL = """
SELECT id, 1 - (embedding <=> %(vec)s) AS score
FROM chunks
ORDER BY embedding <=> %(vec)s
LIMIT %(limit)s
"""

FETCH_SQL = """
SELECT c.id, c.arxiv_id, p.title, c.content, c.page_start, c.page_end, c.section, p.url,
       c.chunk_index
FROM chunks c JOIN papers p USING (arxiv_id)
WHERE c.id = ANY(%s)
"""


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = Σ_r 1 / (k + rank_r(d)), ranks 1-based."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class Retriever:
    def __init__(
        self,
        settings: Settings | None = None,
        pool: ConnectionPool | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        use_default_reranker: bool = True,
    ):
        self.s = settings or get_settings()
        self.pool = pool or get_pool(self.s)
        self.embedder = embedder or get_embedder(self.s)
        self.reranker = reranker if reranker is not None else (
            get_reranker(self.s) if use_default_reranker else None
        )
        self.timings: dict[str, float] = {}

    # ------------------------------------------------------------ primitives
    def bm25(self, query: str, limit: int) -> list[tuple[int, float]]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                BM25_SQL,
                {"query": query, "k1": self.s.bm25_k1, "b": self.s.bm25_b, "limit": limit},
            ).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    def dense(self, query: str, limit: int) -> list[tuple[int, float]]:
        vec = self.embedder.embed_query(query)
        with self.pool.connection() as conn:
            # ef_search must be >= LIMIT or HNSW can return fewer rows than asked for
            conn.execute(f"SET hnsw.ef_search = {max(40, int(limit) * 2)}")
            rows = conn.execute(DENSE_SQL, {"vec": vec, "limit": limit}).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    def fetch(self, ids: list[int]) -> dict[int, Hit]:
        if not ids:
            return {}
        with self.pool.connection() as conn:
            rows = conn.execute(FETCH_SQL, (ids,)).fetchall()
        return {
            r[0]: Hit(chunk_id=r[0], arxiv_id=r[1], title=r[2], content=r[3],
                      page_start=r[4], page_end=r[5], section=r[6], url=r[7],
                      chunk_index=r[8], score=0.0)
            for r in rows
        }

    # ----------------------------------------------------------------- main
    def retrieve(self, query: str, top_k: int | None = None, mode: Mode = "hybrid_rerank") -> list[Hit]:
        k = top_k or self.s.final_top_k
        n = max(self.s.candidates_per_retriever, k)
        t = {}
        stage: dict[int, dict[str, float]] = {}

        bm25 = dense = []
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            bm25 = self.bm25(query, n)
            t["bm25_ms"] = (time.perf_counter() - t0) * 1000
            for rank, (cid, sc) in enumerate(bm25, 1):
                stage.setdefault(cid, {}).update(bm25=sc, bm25_rank=rank)
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            dense = self.dense(query, n)
            t["dense_ms"] = (time.perf_counter() - t0) * 1000
            for rank, (cid, sc) in enumerate(dense, 1):
                stage.setdefault(cid, {}).update(dense=sc, dense_rank=rank)

        if mode == "bm25":
            ranked = bm25
        elif mode == "dense":
            ranked = dense
        else:
            ranked = rrf_fuse([[c for c, _ in bm25], [c for c, _ in dense]], k=self.s.rrf_k)
            for cid, sc in ranked:
                stage[cid]["rrf"] = sc

        if mode == "hybrid_rerank" and self.reranker is not None:
            cand_ids = [c for c, _ in ranked[: max(self.s.rerank_candidates, k)]]
            hits = self.fetch(cand_ids)
            cands = [hits[c] for c in cand_ids if c in hits]
            t0 = time.perf_counter()
            scores = self.reranker.score(query, [f"{h.title}. {h.content}" for h in cands])
            t["rerank_ms"] = (time.perf_counter() - t0) * 1000
            for h, sc in zip(cands, scores):
                stage[h.chunk_id]["rerank"] = sc
            ranked = sorted(zip([h.chunk_id for h in cands], scores), key=lambda x: (-x[1], x[0]))
            top = ranked[:k]
        else:
            top = ranked[:k]
            hits = self.fetch([c for c, _ in top])

        self.timings = t
        out = []
        for cid, sc in top:
            if cid in hits:
                h = hits[cid]
                h.score = float(sc)
                h.scores = stage.get(cid, {})
                out.append(h)
        return out
