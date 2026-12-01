"""Ingestion: arXiv → PDF in S3/local → paragraphs → chunks → embeddings + BM25 terms → Postgres."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from psycopg_pool import ConnectionPool

from .arxiv_client import ArxivClient, ArxivPaper
from .chunking import Chunk, chunk_paragraphs
from .config import Settings, get_settings
from .db import get_pool, refresh_bm25_stats
from .models import Embedder, get_embedder
from .pdf import extract_paragraphs
from .storage import DocumentStore, get_store

log = logging.getLogger(__name__)


def search_text(title: str, section: str | None, content: str) -> str:
    """Text used for both the embedding and the BM25 index (title/section give context)."""
    return f"{title}\n{section or ''}\n{content}".strip()


@dataclass
class IngestResult:
    arxiv_id: str
    status: str  # "ingested" | "skipped" | "failed"
    n_chunks: int = 0
    error: str | None = None


class Ingestor:
    def __init__(
        self,
        settings: Settings | None = None,
        pool: ConnectionPool | None = None,
        embedder: Embedder | None = None,
        store: DocumentStore | None = None,
        arxiv: ArxivClient | None = None,
    ):
        self.s = settings or get_settings()
        self.pool = pool or get_pool(self.s)
        self.embedder = embedder or get_embedder(self.s)
        self.store = store or get_store(self.s)
        self._arxiv = arxiv

    @property
    def arxiv(self) -> ArxivClient:
        if self._arxiv is None:
            self._arxiv = ArxivClient()
        return self._arxiv

    def exists(self, arxiv_id: str) -> bool:
        with self.pool.connection() as conn:
            return conn.execute(
                "SELECT 1 FROM papers WHERE arxiv_id = %s", (arxiv_id,)
            ).fetchone() is not None

    # ------------------------------------------------------------------ public
    def ingest_query(self, query: str, max_results: int = 50, force: bool = False) -> list[IngestResult]:
        papers = self.arxiv.search(query, max_results=max_results)
        log.info("arXiv returned %d papers for %r", len(papers), query)
        return self.ingest_papers(papers, force=force)

    def ingest_ids(self, ids: list[str], force: bool = False) -> list[IngestResult]:
        return self.ingest_papers(self.arxiv.by_ids(ids), force=force)

    def ingest_papers(self, papers: list[ArxivPaper], force: bool = False) -> list[IngestResult]:
        results = []
        for i, p in enumerate(papers, 1):
            if not force and self.exists(p.arxiv_id):
                results.append(IngestResult(p.arxiv_id, "skipped"))
                continue
            try:
                key = f"{p.arxiv_id.replace('/', '_')}.pdf"
                if self.store.exists(key) and not force:
                    pdf, uri = self.store.get(key), self.store.uri(key)
                else:
                    pdf = self.arxiv.download_pdf(p)
                    uri = self.store.put(key, pdf)
                r = self.ingest_pdf(p, pdf, pdf_uri=uri)
                log.info("[%d/%d] %s: %d chunks", i, len(papers), p.arxiv_id, r.n_chunks)
                results.append(r)
            except Exception as e:  # keep going; one bad PDF shouldn't stop a batch
                log.exception("failed to ingest %s", p.arxiv_id)
                results.append(IngestResult(p.arxiv_id, "failed", error=str(e)))
        with self.pool.connection() as conn:
            refresh_bm25_stats(conn)
        return results

    def ingest_pdf(self, paper: ArxivPaper, pdf_bytes: bytes, pdf_uri: str | None = None) -> IngestResult:
        paragraphs, n_pages = extract_paragraphs(pdf_bytes)
        if not paragraphs:
            raise ValueError("no extractable text (scanned PDF?)")
        chunks = chunk_paragraphs(paragraphs, self.s.chunk_words, self.s.chunk_overlap_words)
        self.write(paper, chunks, n_pages=n_pages, pdf_uri=pdf_uri)
        return IngestResult(paper.arxiv_id, "ingested", n_chunks=len(chunks))

    def write(
        self, paper: ArxivPaper, chunks: list[Chunk], n_pages: int | None = None,
        pdf_uri: str | None = None, refresh_stats: bool = False,
    ) -> None:
        texts = [search_text(paper.title, c.section, c.content) for c in chunks]
        vecs = self.embedder.embed_documents(texts)
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM papers WHERE arxiv_id = %s", (paper.arxiv_id,))
            conn.execute(
                """INSERT INTO papers (arxiv_id, title, authors, abstract, categories,
                                       published, url, pdf_uri, n_pages)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (paper.arxiv_id, paper.title, paper.authors, paper.abstract, paper.categories,
                 paper.published, paper.abs_url, pdf_uri, n_pages),
            )
            with conn.cursor() as cur:
                for c, text, v in zip(chunks, texts, vecs):
                    cur.execute(
                        """INSERT INTO chunks (arxiv_id, chunk_index, page_start, page_end,
                                               section, content, embedding)
                           VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                        (paper.arxiv_id, c.chunk_index, c.page_start, c.page_end,
                         c.section, c.content, v),
                    )
                    cid = cur.fetchone()[0]
                    # Inverted index rows: Postgres 'english' lexemes (stemmed, stopwords
                    # removed) with term frequency = number of positions.
                    cur.execute(
                        """INSERT INTO chunk_terms (term, chunk_id, tf)
                           SELECT lexeme, %s, cardinality(positions)
                           FROM unnest(to_tsvector('english', %s))""",
                        (cid, text),
                    )
                    cur.execute(
                        "UPDATE chunks SET n_terms = COALESCE("
                        "(SELECT sum(tf) FROM chunk_terms WHERE chunk_id = %s), 0) WHERE id = %s",
                        (cid, cid),
                    )
            if refresh_stats:
                refresh_bm25_stats(conn)
