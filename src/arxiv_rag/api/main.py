"""FastAPI service: /ask (cited answers), /search (retrieval only), /papers, /ingest, /health."""

from __future__ import annotations

import hmac
import logging
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from ..config import get_settings
from ..db import close_pool, get_pool
from ..qa import QAService
from ..retrieval import Retriever

log = logging.getLogger("arxiv_rag.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

STATIC = Path(__file__).parent / "static"
ModeT = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)
    mode: ModeT = "hybrid_rerank"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(10, ge=1, le=50)
    mode: ModeT = "hybrid_rerank"


class IngestRequest(BaseModel):
    query: str | None = Field(None, description='arXiv search syntax, e.g. cat:cs.CL AND abs:"RAG"')
    ids: list[str] | None = None
    max_results: int = Field(25, ge=1, le=500)
    force: bool = False

    @model_validator(mode="after")
    def one_of(self):
        if not (self.query or self.ids):
            raise ValueError("provide 'query' or 'ids'")
        return self


_state: dict = {}
_jobs: dict[str, dict] = {}
_ingest_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    get_pool(s)
    retriever = Retriever(s)  # loads embedder + reranker once, at startup
    _state["qa"] = QAService(retriever, settings=s)
    log.info("ready: embed=%s rerank=%s llm=%s/%s", s.embedding_model, s.reranker_model,
             s.llm_provider, s.llm_model)
    yield
    close_pool()


app = FastAPI(title="Research-Paper Q&A", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def qa() -> QAService:
    return _state["qa"]


def require_admin(x_api_key: str | None = Header(None)) -> None:
    key = get_settings().admin_api_key
    if not key:
        raise HTTPException(403, "ingestion over HTTP is disabled (set ADMIN_API_KEY)")
    if not x_api_key or not hmac.compare_digest(x_api_key, key):
        raise HTTPException(401, "invalid API key")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    with get_pool().connection() as conn:
        papers, chunks = conn.execute(
            "SELECT (SELECT count(*) FROM papers), (SELECT count(*) FROM chunks)"
        ).fetchone()
    return {"status": "ok", "papers": papers, "chunks": chunks}


@app.post("/ask")
def ask(req: AskRequest, svc: QAService = Depends(qa)):
    try:
        return svc.ask(req.question, top_k=req.top_k, mode=req.mode).to_dict()
    except Exception as e:  # surface LLM/provider errors as 502, not a bare 500
        log.exception("ask failed")
        raise HTTPException(502, f"answer generation failed: {type(e).__name__}") from e


@app.post("/search")
def search(req: SearchRequest, svc: QAService = Depends(qa)):
    hits = svc.retriever.retrieve(req.query, top_k=req.top_k, mode=req.mode)
    return {
        "query": req.query,
        "mode": req.mode,
        "timings_ms": svc.retriever.timings,
        "hits": [h.__dict__ for h in hits],
    }


@app.get("/papers")
def papers(limit: int = 100, offset: int = 0):
    with get_pool().connection() as conn:
        rows = conn.execute(
            """SELECT p.arxiv_id, p.title, p.authors, p.published, p.url, count(c.id)
               FROM papers p LEFT JOIN chunks c USING (arxiv_id)
               GROUP BY p.arxiv_id ORDER BY p.published DESC NULLS LAST
               LIMIT %s OFFSET %s""",
            (min(limit, 1000), offset),
        ).fetchall()
    return [
        {"arxiv_id": r[0], "title": r[1], "authors": r[2], "published": r[3], "url": r[4],
         "n_chunks": r[5]}
        for r in rows
    ]


def _run_ingest(job_id: str, req: IngestRequest) -> None:
    from ..ingest import Ingestor

    job = _jobs[job_id]
    with _ingest_lock:  # one ingest at a time; arXiv rate limits anyway
        job["status"] = "running"
        try:
            ing = Ingestor(get_settings(), embedder=qa().retriever.embedder)
            res = ing.ingest_ids(req.ids, req.force) if req.ids else ing.ingest_query(
                req.query, req.max_results, req.force)
            job["results"] = [r.__dict__ for r in res]
            job["status"] = "done"
        except Exception as e:
            log.exception("ingest job %s failed", job_id)
            job.update(status="failed", error=str(e))


@app.post("/ingest", status_code=202, dependencies=[Depends(require_admin)])
def ingest(req: IngestRequest, bg: BackgroundTasks):
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {"id": job_id, "status": "queued", "request": req.model_dump()}
    bg.add_task(_run_ingest, job_id, req)
    return _jobs[job_id]


@app.get("/ingest/{job_id}", dependencies=[Depends(require_admin)])
def ingest_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "unknown job")
    return _jobs[job_id]
