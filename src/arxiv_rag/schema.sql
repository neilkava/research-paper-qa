-- Schema for the research-paper RAG store.
-- {dim} is substituted with the embedding dimension at init time.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS papers (
    arxiv_id     TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    authors      TEXT[] NOT NULL DEFAULT '{}',
    abstract     TEXT NOT NULL DEFAULT '',
    categories   TEXT[] NOT NULL DEFAULT '{}',
    published    TIMESTAMPTZ,
    url          TEXT,
    pdf_uri      TEXT,             -- s3://bucket/key or local path of the stored PDF
    n_pages      INT,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    arxiv_id     TEXT NOT NULL REFERENCES papers(arxiv_id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    page_start   INT NOT NULL,
    page_end     INT NOT NULL,
    section      TEXT,
    content      TEXT NOT NULL,
    n_terms      INT NOT NULL DEFAULT 0,   -- BM25 document length (lexemes after stemming/stopwords)
    embedding    vector({dim}) NOT NULL,
    UNIQUE (arxiv_id, chunk_index)
);

-- Dense retrieval: HNSW over cosine distance.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Lexical retrieval: an inverted index of Postgres 'english' lexemes with term
-- frequencies, so true Okapi BM25 can be scored in SQL (ts_rank is not BM25).
CREATE TABLE IF NOT EXISTS chunk_terms (
    term      TEXT   NOT NULL,
    chunk_id  BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    tf        INT    NOT NULL,
    PRIMARY KEY (term, chunk_id)
);
CREATE INDEX IF NOT EXISTS chunk_terms_chunk_id ON chunk_terms (chunk_id);

-- Corpus statistics for BM25 (N, avgdl), refreshed after every ingest.
CREATE TABLE IF NOT EXISTS bm25_stats (
    id       INT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    n_docs   BIGINT NOT NULL,
    avg_len  DOUBLE PRECISION NOT NULL
);
