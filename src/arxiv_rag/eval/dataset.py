"""Build a retrieval eval set: LLM writes one question per sampled chunk (gold = that chunk).

Each line of the JSONL file:
  {"id", "question", "reference_answer", "gold_arxiv_id", "gold_chunk_index", "gold_text"}

Gold is stored as (arxiv_id, chunk_index), which is stable across re-ingests with the same
chunking settings; chunk ids (serial) are not. Hand-written items may omit gold_chunk_index,
in which case only paper-level recall is computed for them.
"""

from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path

from ..db import get_pool
from ..llm import LLM, get_llm

log = logging.getLogger(__name__)

QGEN_SYSTEM = """You write evaluation questions for a search engine over machine-learning \
research papers. Given one excerpt from a paper, write ONE question that:
- can be answered fully and specifically from this excerpt alone;
- asks about a concrete detail (a method, design choice, number, dataset, finding);
- names the method/model/topic explicitly so it is meaningful without seeing the excerpt \
(never say "this paper", "the authors", "the excerpt", "the proposed method");
- is phrased the way a researcher would naturally ask it, without copying long phrases.
Return only JSON: {"question": "...", "answer": "<1-2 sentence answer from the excerpt>"}.
If the excerpt has no answerable content (e.g. only equations, a table fragment, or \
boilerplate), return {"question": null, "answer": null}."""


def _usable(text: str) -> bool:
    words = text.split()
    if len(words) < 60:
        return False
    alpha = sum(c.isalpha() for c in text) / max(len(text), 1)
    return alpha > 0.6  # skip math/table-heavy chunks


def _parse_json(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def sample_chunks(n: int, seed: int = 13, max_per_paper: int = 3) -> list[dict]:
    with get_pool().connection() as conn:
        rows = conn.execute(
            """SELECT c.arxiv_id, c.chunk_index, p.title, c.section, c.content
               FROM chunks c JOIN papers p USING (arxiv_id)
               ORDER BY c.arxiv_id, c.chunk_index"""
        ).fetchall()
    rng = random.Random(seed)
    by_paper: dict[str, list] = {}
    for r in rows:
        if _usable(r[4]):
            by_paper.setdefault(r[0], []).append(r)
    papers = list(by_paper)
    rng.shuffle(papers)
    for p in papers:
        rng.shuffle(by_paper[p])
    # round-robin across papers so the set isn't dominated by long papers
    picked: list = []
    for round_ in range(max_per_paper):
        for p in papers:
            if len(picked) >= n:
                break
            if round_ < len(by_paper[p]):
                picked.append(by_paper[p][round_])
    return [
        {"arxiv_id": r[0], "chunk_index": r[1], "title": r[2], "section": r[3], "content": r[4]}
        for r in picked
    ]


def build_dataset(out_path: str, n: int = 100, llm: LLM | None = None, seed: int = 13) -> int:
    llm = llm or get_llm()
    chunks = sample_chunks(int(n * 1.3) + 5, seed=seed)  # oversample; some get rejected
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("w") as f:
        for c in chunks:
            if written >= n:
                break
            prompt = f"Paper: {c['title']}\nSection: {c['section'] or 'n/a'}\n\nExcerpt:\n{c['content']}"
            try:
                obj = _parse_json(llm.complete(QGEN_SYSTEM, prompt, max_tokens=300))
            except Exception as e:
                log.warning("qgen failed for %s#%s: %s", c["arxiv_id"], c["chunk_index"], e)
                continue
            if not obj or not obj.get("question"):
                continue
            written += 1
            f.write(json.dumps({
                "id": f"q{written:04d}",
                "question": obj["question"].strip(),
                "reference_answer": (obj.get("answer") or "").strip(),
                "gold_arxiv_id": c["arxiv_id"],
                "gold_chunk_index": c["chunk_index"],
                "gold_text": c["content"],
            }) + "\n")
            log.info("[%d/%d] %s", written, n, obj["question"][:90])
    return written


def load_dataset(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
