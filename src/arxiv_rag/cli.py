"""Command line: arxiv-rag {init-db,ingest,ask,search,eval-build,eval}."""

from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "sentence_transformers", "urllib3", "botocore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    ap = argparse.ArgumentParser(prog="arxiv-rag")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="create pgvector extension, tables and indexes")

    p = sub.add_parser("ingest", help="fetch papers from arXiv and index them")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--query", help='arXiv query, e.g. \'cat:cs.CL AND abs:"retrieval augmented"\'')
    g.add_argument("--ids", nargs="+", help="arXiv ids, e.g. 1706.03762 2005.11401")
    g.add_argument("--ids-file", help="file with one arXiv id per line")
    p.add_argument("--max-results", type=int, default=50)
    p.add_argument("--force", action="store_true", help="re-ingest papers already indexed")

    for name in ("ask", "search"):
        p = sub.add_parser(name)
        p.add_argument("text")
        p.add_argument("--mode", default="hybrid_rerank",
                       choices=["bm25", "dense", "hybrid", "hybrid_rerank"])
        p.add_argument("--top-k", type=int, default=5)
        p.add_argument("--json", action="store_true")

    p = sub.add_parser("eval-build", help="generate a synthetic QA eval set from indexed chunks")
    p.add_argument("--out", default="data/eval/questions.jsonl")
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--seed", type=int, default=13)

    p = sub.add_parser("eval", help="recall@k for every retrieval mode + RAGAS faithfulness")
    p.add_argument("--dataset", default="data/eval/questions.jsonl")
    p.add_argument("--out-dir", default="data/eval")
    p.add_argument("--limit", type=int)
    p.add_argument("--modes", nargs="+", default=["bm25", "dense", "hybrid", "hybrid_rerank"])
    p.add_argument("--no-faithfulness", action="store_true")
    p.add_argument("--faith-limit", type=int, default=50, help="questions to answer+judge")
    p.add_argument("--judge-provider", choices=["anthropic", "openai"])
    p.add_argument("--judge-model")

    a = ap.parse_args(argv)

    if a.cmd == "init-db":
        from .db import init_schema

        init_schema()
        print("schema ready")
    elif a.cmd == "ingest":
        from .ingest import Ingestor

        ing = Ingestor()
        if a.query:
            res = ing.ingest_query(a.query, a.max_results, a.force)
        else:
            ids = a.ids or [x.strip() for x in open(a.ids_file) if x.strip() and not x.startswith("#")]
            res = ing.ingest_ids(ids, a.force)
        counts: dict[str, int] = {}
        for r in res:
            counts[r.status] = counts.get(r.status, 0) + 1
        print(json.dumps({"summary": counts, "chunks": sum(r.n_chunks for r in res),
                          "failed": [r.__dict__ for r in res if r.status == "failed"]}, indent=2))
    elif a.cmd == "ask":
        from .qa import QAService

        ans = QAService().ask(a.text, top_k=a.top_k, mode=a.mode)
        if a.json:
            print(json.dumps(ans.to_dict(), indent=2, default=str))
        else:
            print(ans.answer, "\n")
            for s in ans.sources:
                mark = "*" if s.cited else " "
                print(f"{mark}[{s.id}] {s.title} (arXiv:{s.arxiv_id}, p.{s.page_start}) {s.url}")
            print("\n" + "  ".join(f"{k}={v:.0f}" for k, v in ans.timings_ms.items()))
    elif a.cmd == "search":
        from .retrieval import Retriever

        r = Retriever()
        hits = r.retrieve(a.text, top_k=a.top_k, mode=a.mode)
        if a.json:
            print(json.dumps([h.__dict__ for h in hits], indent=2, default=str))
        else:
            for i, h in enumerate(hits, 1):
                print(f"{i}. [{h.score:.4f}] {h.title} (arXiv:{h.arxiv_id} #{h.chunk_index}, p.{h.page_start})")
                print(f"   {h.content[:200]}…")
    elif a.cmd == "eval-build":
        from .eval.dataset import build_dataset

        n = build_dataset(a.out, a.n, seed=a.seed)
        print(f"wrote {n} questions to {a.out}")
    elif a.cmd == "eval":
        from .eval.run import run

        md = run(a.dataset, a.out_dir, a.modes, a.limit, not a.no_faithfulness, a.faith_limit,
                 a.judge_provider, a.judge_model)
        print(md.read_text())
        print(f"\nsaved {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
