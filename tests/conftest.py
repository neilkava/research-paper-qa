import os
from datetime import UTC, datetime

import psycopg
import pytest

from arxiv_rag.arxiv_client import ArxivPaper
from arxiv_rag.config import Settings

TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag_test")


def make_pdf(pages: list[list[str]]) -> bytes:
    """Build a small PDF; each page is a list of text blocks (headings or paragraphs)."""
    import pymupdf

    doc = pymupdf.open()
    for blocks in pages:
        page = doc.new_page()
        y = 60
        for b in blocks:
            rect = pymupdf.Rect(60, y, 540, y + 400)
            used = page.insert_textbox(rect, b, fontsize=10)
            y += 400 - used + 18  # used = leftover height
    return doc.tobytes()


CORPUS = {
    "1706.03762": (
        "Attention Is All You Need",
        [[
            "Abstract",
            "We propose the Transformer, a model architecture based solely on attention "
            "mechanisms, dispensing with recurrence and convolutions entirely.",
            "3 Model Architecture",
            "The encoder is composed of a stack of N = 6 identical layers. Multi-head attention "
            "allows the model to jointly attend to information from different representation "
            "subspaces. We use h = 8 parallel attention heads.",
        ], [
            "5 Training",
            "We used the Adam optimizer with beta1 = 0.9 and beta2 = 0.98 and varied the learning "
            "rate with a warmup of 4000 steps. Label smoothing of 0.1 was applied.",
            "References",
            "[1] Some cited paper that should never be indexed as content.",
        ]],
    ),
    "2005.11401": (
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        [[
            "1 Introduction",
            "We combine a pre-trained parametric seq2seq model with a non-parametric memory: a "
            "dense vector index of Wikipedia accessed with a neural retriever (DPR).",
            "2 Methods",
            "RAG-Sequence uses the same retrieved document to generate the complete sequence, "
            "while RAG-Token can draw a different document for each target token.",
        ]],
    ),
    "1810.04805": (
        "BERT: Pre-training of Deep Bidirectional Transformers",
        [[
            "1 Introduction",
            "BERT is pre-trained with a masked language model objective, randomly masking 15% of "
            "input tokens, together with a next sentence prediction task.",
            "4 Experiments",
            "BERT obtains new state-of-the-art results on eleven natural language processing "
            "tasks including GLUE and SQuAD.",
        ]],
    ),
}


def paper(aid: str, title: str) -> ArxivPaper:
    return ArxivPaper(aid, 1, title, f"Abstract of {title}", ["A. Author"], ["cs.LG"],
                      datetime(2020, 1, 1, tzinfo=UTC))


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    return Settings(
        database_url=TEST_DB,
        embedding_backend="hash",
        reranker_backend="lexical",
        llm_provider="fake",
        local_storage_dir=str(tmp_path_factory.mktemp("pdfs")),
        s3_bucket=None,
        chunk_words=40,
        chunk_overlap_words=8,
        candidates_per_retriever=20,
        rerank_candidates=10,
        final_top_k=3,
    )


@pytest.fixture(scope="session")
def pool(settings):
    from arxiv_rag import db

    with psycopg.connect(settings.database_url, autocommit=True) as c:
        c.execute("DROP TABLE IF EXISTS chunk_terms, chunks, papers, bm25_stats CASCADE")
    p = db.get_pool(settings)
    yield p
    db.close_pool()


@pytest.fixture(scope="session")
def ingested(settings, pool):
    from arxiv_rag.ingest import Ingestor

    ing = Ingestor(settings, pool=pool)
    for aid, (title, pages) in CORPUS.items():
        ing.ingest_pdf(paper(aid, title), make_pdf(pages), pdf_uri=f"mem://{aid}")
    with pool.connection() as conn:
        from arxiv_rag.db import refresh_bm25_stats

        refresh_bm25_stats(conn)
    return ing
