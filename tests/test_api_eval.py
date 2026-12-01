import json
import math

import pytest
from fastapi.testclient import TestClient

from arxiv_rag.eval.run import citation_coverage, eval_retrieval
from arxiv_rag.retrieval import MODES, Retriever


@pytest.fixture
def client(settings, pool, ingested, monkeypatch):
    from arxiv_rag import config
    from arxiv_rag.api import main

    s = settings.model_copy(update={"admin_api_key": "secret"})
    monkeypatch.setattr(main, "get_settings", lambda: s)
    monkeypatch.setattr(config, "get_settings", lambda: s)
    monkeypatch.setattr(main, "get_pool", lambda *_: pool)
    monkeypatch.setattr(main, "close_pool", lambda: None)
    from arxiv_rag.qa import QAService

    with TestClient(main.app) as c:
        main._state["qa"] = QAService(Retriever(s, pool=pool), settings=s)
        yield c


def test_health_and_papers(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["papers"] == 3 and h["chunks"] > 3
    papers = client.get("/papers").json()
    assert {p["arxiv_id"] for p in papers} == {"1706.03762", "2005.11401", "1810.04805"}


def test_ask_endpoint(client):
    r = client.post("/ask", json={"question": "What percentage of input tokens does BERT mask?"})
    assert r.status_code == 200
    body = r.json()
    assert "15%" in body["answer"]
    assert any(s["cited"] and s["arxiv_id"] == "1810.04805" for s in body["sources"])
    assert body["sources"][0]["pdf_url"].startswith("https://arxiv.org/pdf/")


def test_search_endpoint_and_validation(client):
    r = client.post("/search", json={"query": "dense vector index of Wikipedia", "mode": "dense"})
    assert r.status_code == 200 and r.json()["hits"][0]["arxiv_id"] == "2005.11401"
    assert client.post("/ask", json={"question": "hi", "mode": "nope"}).status_code == 422


def test_ingest_requires_key(client):
    assert client.post("/ingest", json={"ids": ["1706.03762"]}).status_code == 401
    assert client.post("/ingest", json={"ids": ["1"]}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/ingest", json={}, headers={"X-API-Key": "secret"}).status_code == 422


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Research-Paper Q&amp;A" in r.text


def test_eval_retrieval_metrics(settings, pool, ingested):
    r = Retriever(settings, pool=pool)
    with pool.connection() as conn:
        aid, idx = conn.execute(
            "SELECT arxiv_id, chunk_index FROM chunks WHERE content LIKE '%%Adam optimizer%%'").fetchone()
    items = [
        {"id": "a", "question": "Which Adam beta2 value and warmup steps were used?",
         "gold_arxiv_id": aid, "gold_chunk_index": idx},
        {"id": "b", "question": "What masking objective is BERT pre-trained with?",
         "gold_arxiv_id": "1810.04805"},  # paper-level only
    ]
    res = {m.mode: m for m in eval_retrieval(items, r, MODES)}
    for m in MODES:
        assert res[m].recall["paper@5"] == 1.0
        assert res[m].recall["chunk@5"] == 1.0  # computed over the 1 chunk-labelled item
        assert 0 < res[m].mrr["chunk@10"] <= 1
    assert json.dumps(res["hybrid"].__dict__)


def test_citation_coverage():
    assert citation_coverage("The model uses eight heads [1]. It was trained with Adam [2].") == 1.0
    assert citation_coverage("The model uses eight heads [1]. Training used a large cluster.") == 0.5
    assert not math.isnan(citation_coverage(""))


def test_ragas_faithfulness_wiring():
    """Exercise our RAGAS 0.4 call path with a stub judge (no network)."""
    import asyncio

    pytest.importorskip("ragas")
    from ragas.llms.base import InstructorBaseRagasLLM
    from ragas.metrics.collections.faithfulness.util import (
        NLIStatementOutput,
        StatementGeneratorOutput,
    )

    from arxiv_rag.eval.run import _faithfulness

    class Stub(InstructorBaseRagasLLM):
        def __init__(self):
            self.prompts = []

        def generate(self, prompt, response_model):
            raise NotImplementedError

        async def agenerate(self, prompt, response_model):
            self.prompts.append(prompt)
            if response_model is StatementGeneratorOutput:
                return StatementGeneratorOutput(statements=["Uses 8 heads.", "Invented on Mars."])
            return NLIStatementOutput(statements=[
                {"statement": "Uses 8 heads.", "reason": "stated", "verdict": 1},
                {"statement": "Invented on Mars.", "reason": "absent", "verdict": 0}])

    judge = Stub()
    out = asyncio.run(_faithfulness(
        [{"id": "x", "question": "How many heads?", "answer": "It uses 8 heads [1].",
          "contexts": ["We use h = 8 heads."]}], judge))
    assert out == [0.5]
    assert "[1]" not in judge.prompts[0]  # citation markers stripped before judging
