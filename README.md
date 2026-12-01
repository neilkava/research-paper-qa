# Research-Paper Q&A Assistant

Ask questions about arXiv machine-learning papers and get answers with inline citations
(`[1]`, `[2]` → paper, page and section). Retrieval is **hybrid BM25 + dense** over
**Postgres/pgvector**, fused with **Reciprocal Rank Fusion** and reranked with a
**cross-encoder**. Quality is measured with **recall@5** across retrieval modes and
**RAGAS faithfulness** on generated answers. It's served with **FastAPI** in **Docker**, stores
source PDFs in **S3**, and includes scripts to deploy it on **AWS EC2** with images in **ECR**.

```mermaid
flowchart LR
  subgraph Ingest
    A[arXiv API] -->|metadata + PDF| B[S3: papers/*.pdf]
    B --> C[PyMuPDF: paragraphs, pages, sections]
    C --> D[Chunker: ~220 words, 40 overlap]
    D --> E[bge-small embeddings]
    D --> F[Postgres 'english' lexemes + tf]
  end
  E --> PG[(Postgres + pgvector)]
  F --> PG
  subgraph Query
    Q[Question] --> BM[BM25 top-50, SQL]
    Q --> DN[Dense top-50, HNSW]
    BM --> R[RRF fusion]
    DN --> R
    R -->|top-30| X[Cross-encoder rerank]
    X -->|top-5| L[LLM with numbered excerpts]
    L --> O[Answer + citations]
  end
  PG --- BM
  PG --- DN
```

## How it works

| Stage | Implementation | Notes |
|---|---|---|
| Corpus | arXiv Atom API, 3 s rate limit, retries | `data/seed_ids.txt` holds ~110 core ML/NLP/IR papers, or ingest any arXiv query |
| Storage | S3 (`s3://<bucket>/papers/<id>.pdf`), local dir in dev | Re-ingesting reuses the stored PDF |
| Parsing | PyMuPDF text blocks → paragraphs with page + section heading | De-hyphenation; the References section is dropped |
| Chunking | Paragraph-aware ~220-word windows, 40-word overlap | Title and section are prepended for embedding/BM25 |
| Lexical | **Okapi BM25 computed in SQL** over an inverted index table (`chunk_terms`) | Postgres `to_tsvector('english')` does stemming and stopwords. `ts_rank` isn't BM25, so the scoring is done in SQL; a test checks it against a Python reference |
| Dense | `BAAI/bge-small-en-v1.5` (384-d), pgvector HNSW, cosine | Query instruction prefix per the bge docs |
| Fusion | RRF, k = 60 | Uses ranks only, so it doesn't depend on score scales |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` on the top 30 | Fast enough on CPU |
| Generation | Claude (default) or OpenAI. The prompt requires a `[n]` citation on every factual sentence | Out-of-range citations are removed; sources are returned with arXiv and PDF page links |

Everything sits in **one Postgres database**: no separate search engine or vector DB.

## Quickstart (local)

```bash
cp .env.example .env          # set ANTHROPIC_API_KEY
docker compose up --build -d  # db + api at http://localhost:8000
docker compose exec api arxiv-rag ingest --ids-file data/seed_ids.txt   # ~15-25 min
open http://localhost:8000
```

Or run the app from a venv and use Docker only for Postgres:

```bash
make install && source .venv/bin/activate
make db
arxiv-rag ingest --ids 1706.03762 2005.11401 2004.04906
arxiv-rag ask "How does RAG-Token differ from RAG-Sequence?"
arxiv-rag search "late interaction retrieval" --mode bm25
uvicorn arxiv_rag.api.main:app --reload
```

Ingest by topic using arXiv search syntax:

```bash
arxiv-rag ingest --query 'cat:cs.IR AND abs:"dense retrieval"' --max-results 100
```

## API

| Method | Path | Body / notes |
|---|---|---|
| `POST` | `/ask` | `{"question": "...", "top_k": 5, "mode": "hybrid_rerank"}` → `answer`, `sources[]` (id, arxiv_id, title, url, pdf_url#page, section, snippet, cited), `timings_ms` |
| `POST` | `/search` | `{"query": "...", "top_k": 10, "mode": "bm25" \| "dense" \| "hybrid" \| "hybrid_rerank"}` → ranked chunks with per-stage scores |
| `GET` | `/papers` | Indexed papers with chunk counts |
| `POST` | `/ingest` | `{"query": "..."}` or `{"ids": [...]}`. Needs the `X-API-Key: $ADMIN_API_KEY` header and runs as a background job |
| `GET` | `/ingest/{job_id}` | Job status |
| `GET` | `/health` | DB status plus paper and chunk counts |
| `GET` | `/` | Minimal web UI with clickable citations |

Interactive docs are at `/docs`.

## Evaluation

```bash
arxiv-rag eval-build -n 100       # LLM writes one question per sampled chunk → data/eval/questions.jsonl
arxiv-rag eval                    # recall@1/5/10 + MRR for all 4 modes, RAGAS faithfulness on 50 answers
arxiv-rag eval --judge-provider openai --judge-model gpt-5-mini   # judge with a different model family
```

- **Eval set.** Chunks are sampled round-robin across papers, skipping math- and table-heavy
  ones. The LLM writes a self-contained question that only that chunk answers. The gold label
  is `(arxiv_id, chunk_index)`. You can add hand-written items to the JSONL. If an item has
  only `gold_arxiv_id`, it is scored at the paper level.
- **Retrieval metrics.** The main metric is chunk-level **recall@5**: is the gold chunk in the
  top 5? The report also shows recall@1/10, MRR@10, a lenient ±1-chunk variant (neighbours
  overlap the gold chunk), paper-level recall@5, and p50/p95 latency, all for `bm25`,
  `dense`, `hybrid` and `hybrid_rerank`.
- **Faithfulness.** The pipeline answers each question in `hybrid_rerank` mode, then RAGAS 0.4
  `Faithfulness` splits each answer into atomic claims and checks each claim against the
  retrieved contexts. Citation markers are removed before judging. The report also gives
  **citation coverage**: the share of answer sentences that carry a `[n]`.
- Results are saved to `data/eval/results-<timestamp>.{md,json}`.

Caveats: synthetic questions are written while looking at the gold chunk, so they tend to
reuse its vocabulary, which favours BM25. Paraphrased or hand-written questions are a harder
test. When the judge is the same model as the generator, faithfulness can be optimistic, so
use `--judge-*` to pick a different model.

### Results

_Not filled in yet: run `make eval` after ingesting the seed corpus and paste the table from
`data/eval/results-*.md` here._

## Deploying to AWS

Prerequisites: AWS CLI v2 with credentials, and Docker with buildx. The defaults are
`us-east-1` and a Graviton **t4g.large** (arm64), which builds natively on Apple-silicon Macs.
For x86, set `INSTANCE_TYPE=t3.large PLATFORM=linux/amd64`.

```bash
export ANTHROPIC_API_KEY=sk-ant-...
./scripts/aws/push_image.sh   # build for linux/arm64, push :<git-sha> and :latest to ECR
./scripts/aws/setup.sh        # ECR, S3 bucket, SSM secrets, IAM role, SG (port 80 from your IP), EC2
# wait ~3-5 min for bootstrap, then:
./scripts/aws/remote.sh ingest --ids-file data/seed_ids.txt
./scripts/aws/remote.sh eval-build -n 100 && ./scripts/aws/remote.sh eval
./scripts/aws/deploy.sh       # later: rebuild, push, and roll the instance via SSM
./scripts/aws/teardown.sh     # remove instance, SG, IAM, SSM (add --all to also delete the S3 bucket and ECR repo)
```

What `setup.sh` creates:

- **ECR** repo with scan-on-push and a keep-last-10 lifecycle policy.
- **S3** bucket (private, SSE-S3) for `papers/*.pdf` and `deploy/docker-compose.prod.yml`.
- **SSM Parameter Store** values under `/research-paper-qa/`: LLM key, a generated Postgres
  password, and a generated admin key. No secrets live in the image or the user-data.
- **IAM** instance role limited to this bucket, this ECR repo, these parameters and this log
  group, plus SSM Session Manager. That means no SSH keys and no open port 22.
- **EC2** on Amazon Linux 2023 with IMDSv2, an encrypted 40 GB gp3 volume, and user-data that
  installs Docker and runs `docker-compose.prod.yml`: the API image from ECR plus
  `pgvector/pgvector:pg16` on the instance volume. Logs go to CloudWatch
  (`/research-paper-qa/api`).

Cost: a t4g.large is about $0.07/hr, roughly $50/month if left running. Stop the instance when
you're not using it. To move Postgres to RDS later, point `DATABASE_URL` at an RDS for
PostgreSQL 16 instance (it supports pgvector) and drop the `db` service.

Port 80 is open only to the IP you ran `setup.sh` from (`ALLOWED_CIDR`). For public use, put
it behind an ALB with ACM/HTTPS, or Caddy on the instance.

## Configuration

All settings are environment variables (see `.env.example`). The main ones:

| Variable | Default | |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `anthropic` / `claude-sonnet-5-5` | `openai` is also supported |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `BAAI/bge-small-en-v1.5` / `384` | Changing these requires a fresh DB and a re-ingest |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `RERANKER_BACKEND=none` disables reranking |
| `CANDIDATES_PER_RETRIEVER`, `RERANK_CANDIDATES`, `FINAL_TOP_K` | 50, 30, 5 | |
| `CHUNK_WORDS`, `CHUNK_OVERLAP_WORDS` | 220, 40 | Re-ingest with `--force` after changing these |
| `S3_BUCKET` | empty (local files) | |
| `ADMIN_API_KEY` | empty (`/ingest` disabled) | |

## Tests

```bash
make db && make test        # 18 tests, about 2 s
```

The tests run against real Postgres + pgvector but use offline stand-in models (hashed
embeddings, lexical reranker, extractive fake LLM), so they need no network or API key. They
cover:

- SQL BM25 against a Python reference implementation
- every retrieval mode
- RRF
- PDF parsing: sections, pages, reference cut-off
- chunk overlap
- citation parsing
- the API, including ingest auth
- eval metrics
- the RAGAS call path, using a stub judge

CI runs the suite on GitHub Actions with a pgvector service container.

## Layout

```
src/arxiv_rag/
  arxiv_client.py  arXiv API + PDF download
  pdf.py           PDF → paragraphs (page, section)
  chunking.py      overlapping paragraph-aware chunks
  ingest.py        S3/local storage → embeddings + BM25 terms → Postgres
  schema.sql       papers, chunks (vector + HNSW), chunk_terms (inverted index), bm25_stats
  retrieval.py     BM25 SQL, dense, RRF, rerank
  qa.py            prompt, citation parsing, Answer/Source
  models.py        embedder / reranker backends
  llm.py           Anthropic / OpenAI / fake
  api/             FastAPI app + static UI
  eval/            dataset generation, recall@k, RAGAS faithfulness
scripts/aws/       setup, push_image, deploy, remote, teardown, user_data
```
