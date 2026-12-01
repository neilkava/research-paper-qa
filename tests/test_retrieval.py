import math

from arxiv_rag.qa import QAService
from arxiv_rag.retrieval import MODES, Retriever


def _reference_bm25(conn, query, k1, b):
    """Pure-Python BM25 over the same Postgres lexemes, to check the SQL implementation."""
    docs = {}
    for cid, term, tf in conn.execute("SELECT chunk_id, term, tf FROM chunk_terms"):
        docs.setdefault(cid, {})[term] = tf
    n = len(docs)
    avgdl = sum(sum(d.values()) for d in docs.values()) / n
    q = {r[0] for r in conn.execute("SELECT lexeme FROM unnest(to_tsvector('english', %s))", (query,))}
    scores = {}
    for cid, d in docs.items():
        dl = sum(d.values())
        s = 0.0
        for t in q:
            if t in d:
                df = sum(1 for x in docs.values() if t in x)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                s += idf * d[t] * (k1 + 1) / (d[t] + k1 * (1 - b + b * dl / avgdl))
        if s > 0:
            scores[cid] = s
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def test_sql_bm25_matches_reference(settings, pool, ingested):
    r = Retriever(settings, pool=pool)
    for q in ["multi-head attention heads", "masked language model tokens", "Adam warmup steps"]:
        got = r.bm25(q, 100)
        with pool.connection() as conn:
            want = _reference_bm25(conn, q, settings.bm25_k1, settings.bm25_b)
        assert [c for c, _ in got] == [c for c, _ in want]
        for (_, a), (_, b) in zip(got, want):
            assert abs(a - b) < 1e-9


def test_every_mode_finds_the_right_paper(settings, pool, ingested):
    r = Retriever(settings, pool=pool)
    cases = {
        "How many attention heads does the Transformer use?": "1706.03762",
        "What fraction of tokens does BERT mask?": "1810.04805",
        "Difference between RAG-Sequence and RAG-Token": "2005.11401",
    }
    for mode in MODES:
        for q, want in cases.items():
            hits = r.retrieve(q, top_k=3, mode=mode)
            assert hits, (mode, q)
            assert want in [h.arxiv_id for h in hits], (mode, q, [h.arxiv_id for h in hits])


def test_hybrid_rerank_records_stage_scores(settings, pool, ingested):
    r = Retriever(settings, pool=pool)
    hits = r.retrieve("Adam optimizer warmup", top_k=2, mode="hybrid_rerank")
    assert "rerank" in hits[0].scores and "rrf" in hits[0].scores
    assert hits[0].page_end == 2 and "Adam" in hits[0].content
    assert set(r.timings) >= {"bm25_ms", "dense_ms", "rerank_ms"}


def test_qa_returns_cited_answer(settings, pool, ingested):
    qa = QAService(Retriever(settings, pool=pool), settings=settings)
    a = qa.ask("How many parallel attention heads are used?")
    assert "8" in a.answer and "[" in a.answer
    cited = [s for s in a.sources if s.cited]
    assert cited and cited[0].arxiv_id == "1706.03762"
    assert len(a.contexts) == len(a.sources)


def test_reingest_is_idempotent(settings, pool, ingested):
    with pool.connection() as conn:
        before = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    from .conftest import CORPUS, make_pdf, paper

    title, pages = CORPUS["2005.11401"]
    ingested.ingest_pdf(paper("2005.11401", title), make_pdf(pages))
    with pool.connection() as conn:
        after = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        orphans = conn.execute(
            "SELECT count(*) FROM chunk_terms ct LEFT JOIN chunks c ON c.id = ct.chunk_id "
            "WHERE c.id IS NULL").fetchone()[0]
    assert before == after and orphans == 0
