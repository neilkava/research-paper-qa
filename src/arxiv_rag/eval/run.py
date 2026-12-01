"""Evaluate retrieval (recall@k, MRR across modes) and generation (RAGAS faithfulness)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..config import Settings, get_settings
from ..qa import QAService
from ..retrieval import MODES, Hit, Retriever
from .dataset import load_dataset

log = logging.getLogger(__name__)
KS = (1, 5, 10)


# ------------------------------------------------------------------ retrieval
def _is_gold(h: Hit, item: dict, lenient: bool) -> bool:
    if h.arxiv_id != item["gold_arxiv_id"]:
        return False
    gi = item.get("gold_chunk_index")
    if gi is None:
        return True
    ci = h.chunk_index
    # lenient: adjacent chunks overlap with the gold chunk, so they often hold the answer too
    return ci == gi or (lenient and abs(ci - gi) <= 1)


def _first_rank(hits: list[Hit], pred) -> int | None:
    for rank, h in enumerate(hits, 1):
        if pred(h):
            return rank
    return None


@dataclass
class ModeResult:
    mode: str
    n: int
    recall: dict[str, float] = field(default_factory=dict)  # e.g. "chunk@5"
    mrr: dict[str, float] = field(default_factory=dict)
    latency_ms_p50: float = 0.0
    latency_ms_p95: float = 0.0


def eval_retrieval(items: list[dict], retriever: Retriever, modes=MODES, depth: int = 10) -> list[ModeResult]:
    results = []
    for mode in modes:
        ranks: dict[str, list[int | None]] = {"chunk": [], "chunk_lenient": [], "paper": []}
        lat = []
        for item in items:
            t0 = time.perf_counter()
            hits = retriever.retrieve(item["question"], top_k=depth, mode=mode)
            lat.append((time.perf_counter() - t0) * 1000)
            has_chunk = item.get("gold_chunk_index") is not None
            if has_chunk:
                ranks["chunk"].append(_first_rank(hits, lambda h, it=item: _is_gold(h, it, False)))
                ranks["chunk_lenient"].append(_first_rank(hits, lambda h, it=item: _is_gold(h, it, True)))
            ranks["paper"].append(_first_rank(hits, lambda h, it=item: h.arxiv_id == it["gold_arxiv_id"]))
        r = ModeResult(mode, len(items))
        for level, rs in ranks.items():
            if not rs:
                continue
            for k in KS:
                r.recall[f"{level}@{k}"] = sum(1 for x in rs if x and x <= k) / len(rs)
            r.mrr[f"{level}@{depth}"] = sum(1 / x for x in rs if x) / len(rs)
        lat.sort()
        r.latency_ms_p50 = statistics.median(lat)
        r.latency_ms_p95 = lat[min(len(lat) - 1, math.ceil(0.95 * len(lat)) - 1)]
        results.append(r)
        log.info("%-14s chunk@5=%.3f paper@5=%.3f", mode, r.recall.get("chunk@5", float("nan")),
                 r.recall["paper@5"])
    return results


# ----------------------------------------------------------------- generation
_CITE = re.compile(r"\s*\[\d+(?:,\s*\d+)*\]")


def citation_coverage(answer: str) -> float:
    """Share of answer sentences that carry at least one [n] citation."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if len(s.split()) >= 4]
    if not sents:
        return 0.0
    return sum(1 for s in sents if _CITE.search(s)) / len(sents)


def _ragas_llm(s: Settings, provider: str, model: str):
    from ragas.llms import llm_factory

    if provider == "anthropic":
        from anthropic import AsyncAnthropic

        return llm_factory(model, provider="anthropic", client=AsyncAnthropic(api_key=s.anthropic_api_key or None),
                           max_tokens=2048)
    from openai import AsyncOpenAI

    return llm_factory(model, provider="openai", client=AsyncOpenAI(api_key=s.openai_api_key or None))


async def _faithfulness(samples: list[dict], judge, concurrency: int = 4) -> list[float]:
    from ragas.metrics.collections import Faithfulness

    metric = Faithfulness(llm=judge)
    sem = asyncio.Semaphore(concurrency)

    async def one(smp: dict) -> float:
        async with sem:
            try:
                r = await metric.ascore(
                    user_input=smp["question"],
                    response=_CITE.sub("", smp["answer"]),  # citation markers aren't claims
                    retrieved_contexts=smp["contexts"],
                )
                return float(r.value)
            except Exception as e:
                log.warning("faithfulness failed for %s: %s", smp["id"], e)
                return float("nan")

    return await asyncio.gather(*(one(x) for x in samples))


def eval_generation(items: list[dict], qa: QAService, judge_provider: str, judge_model: str,
                    mode: str = "hybrid_rerank", top_k: int | None = None) -> dict:
    samples = []
    for item in items:
        a = qa.ask(item["question"], top_k=top_k, mode=mode)
        samples.append({"id": item["id"], "question": item["question"], "answer": a.answer,
                        "contexts": a.contexts, "n_cited": sum(s.cited for s in a.sources)})
        log.info("answered %s", item["id"])
    scores = asyncio.run(_faithfulness([x for x in samples if x["contexts"]],
                                       _ragas_llm(qa.s, judge_provider, judge_model)))
    it = iter(scores)
    for x in samples:
        x["faithfulness"] = next(it) if x["contexts"] else float("nan")
        x["citation_coverage"] = citation_coverage(x["answer"])
    valid = [x["faithfulness"] for x in samples if not math.isnan(x["faithfulness"])]
    return {
        "mode": mode,
        "generator": qa.llm.model,
        "judge": f"{judge_provider}/{judge_model}",
        "n": len(samples),
        "n_scored": len(valid),
        "faithfulness_mean": statistics.fmean(valid) if valid else float("nan"),
        "faithfulness_median": statistics.median(valid) if valid else float("nan"),
        "citation_coverage_mean": statistics.fmean(x["citation_coverage"] for x in samples),
        "samples": samples,
    }


# --------------------------------------------------------------------- report
def to_markdown(ret: list[ModeResult], gen: dict | None, meta: dict) -> str:
    lines = [f"# Evaluation — {meta['timestamp']}", "",
             f"- Questions: {meta['n_questions']} ({meta['dataset']})",
             f"- Corpus: {meta['papers']} papers / {meta['chunks']} chunks",
             f"- Embedder: `{meta['embedder']}` · Reranker: `{meta['reranker']}`", "",
             "## Retrieval", "",
             "| Mode | Recall@1 | **Recall@5** | Recall@10 | MRR@10 | Recall@5 (±1 chunk) | Paper Recall@5 | p50 ms | p95 ms |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in ret:
        g = r.recall.get
        lines.append(
            f"| {r.mode} | {g('chunk@1', 0):.3f} | **{g('chunk@5', 0):.3f}** | {g('chunk@10', 0):.3f} "
            f"| {r.mrr.get('chunk@10', 0):.3f} | {g('chunk_lenient@5', 0):.3f} | {g('paper@5', 0):.3f} "
            f"| {r.latency_ms_p50:.0f} | {r.latency_ms_p95:.0f} |")
    lines += ["", "Recall@k: share of questions whose gold chunk appears in the top k. "
              "'±1 chunk' also accepts the overlapping neighbour chunks.", ""]
    if gen:
        lines += ["## Generation (RAGAS)", "",
                  f"- Retrieval mode: `{gen['mode']}` · Generator: `{gen['generator']}` · Judge: `{gen['judge']}`",
                  f"- **Faithfulness: {gen['faithfulness_mean']:.3f}** (median {gen['faithfulness_median']:.3f}, "
                  f"{gen['n_scored']}/{gen['n']} scored)",
                  f"- Citation coverage (sentences with a [n] citation): {gen['citation_coverage_mean']:.3f}", ""]
    return "\n".join(lines)


def run(dataset: str, out_dir: str = "data/eval", modes=MODES, limit: int | None = None,
        faithfulness: bool = True, faith_limit: int | None = 50,
        judge_provider: str | None = None, judge_model: str | None = None) -> Path:
    s = get_settings()
    items = load_dataset(dataset)[:limit] if limit else load_dataset(dataset)
    retriever = Retriever(s)
    ret = eval_retrieval(items, retriever, modes)
    gen = None
    if faithfulness:
        qa = QAService(retriever, settings=s)
        gen = eval_generation(items[:faith_limit] if faith_limit else items, qa,
                              judge_provider or s.llm_provider, judge_model or s.llm_model)
    with retriever.pool.connection() as conn:
        papers, chunks = conn.execute(
            "SELECT (SELECT count(*) FROM papers), (SELECT count(*) FROM chunks)").fetchone()
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {"timestamp": ts, "dataset": dataset, "n_questions": len(items), "papers": papers,
            "chunks": chunks, "embedder": s.embedding_model if s.embedding_backend != "hash" else "hash",
            "reranker": s.reranker_model if s.reranker_backend == "cross-encoder" else s.reranker_backend}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"results-{ts}.json").write_text(json.dumps(
        {"meta": meta, "retrieval": [r.__dict__ for r in ret], "generation": gen}, indent=2, default=str))
    md = out / f"results-{ts}.md"
    md.write_text(to_markdown(ret, gen, meta))
    return md
