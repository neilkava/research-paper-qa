"""Answer generation with inline [n] citations grounded in retrieved chunks."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from .config import Settings, get_settings
from .llm import LLM, get_llm
from .retrieval import Hit, Mode, Retriever

SYSTEM_PROMPT = """You are a research assistant that answers questions about machine-learning \
papers using ONLY the numbered excerpts provided.

Rules:
- Every factual sentence must end with one or more citations in square brackets that point to \
the excerpts supporting it, e.g. "... uses multi-head attention [2]." or "[1][3]".
- Use only information stated in the excerpts. Do not use outside knowledge, even if you know \
the answer.
- If the excerpts do not contain enough information, say so plainly and explain what is missing.
- When excerpts disagree or describe different papers, say which paper says what.
- Be concise: a short paragraph or a few bullet points. Prefer the papers' own terminology \
and numbers."""

NO_ANSWER = "I couldn't find anything relevant to that question in the indexed papers."

_CITE_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        pages = f"p. {h.page_start}" if h.page_start == h.page_end else f"pp. {h.page_start}-{h.page_end}"
        sec = f", {h.section}" if h.section else ""
        blocks.append(f"[{i}] {h.title} (arXiv:{h.arxiv_id}, {pages}{sec})\n{h.content}")
    return "\n\n".join(blocks)


def build_prompt(question: str, hits: list[Hit]) -> str:
    return f"Excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}"


def parse_citations(answer: str, n_contexts: int) -> tuple[str, list[int]]:
    """Returns (answer with out-of-range citations removed, sorted list of valid 1-based ids)."""
    used: set[int] = set()

    def repl(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*[,;]\s*", m.group(1))]
        valid = [n for n in nums if 1 <= n <= n_contexts]
        used.update(valid)
        return "[" + ", ".join(map(str, valid)) + "]" if valid else ""

    cleaned = _CITE_RE.sub(repl, answer)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip(), sorted(used)


@dataclass
class Source:
    id: int  # the [n] used in the answer
    arxiv_id: str
    title: str
    url: str | None
    pdf_url: str
    page_start: int
    page_end: int
    section: str | None
    snippet: str
    score: float
    cited: bool


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source]
    contexts: list[str]  # raw retrieved texts, in [n] order (used by RAGAS)
    mode: str
    model: str
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class QAService:
    def __init__(self, retriever: Retriever | None = None, llm: LLM | None = None,
                 settings: Settings | None = None):
        self.s = settings or get_settings()
        self.retriever = retriever or Retriever(self.s)
        self.llm = llm or get_llm(self.s)

    def ask(self, question: str, top_k: int | None = None, mode: Mode = "hybrid_rerank") -> Answer:
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(question, top_k=top_k, mode=mode)
        timings = dict(self.retriever.timings)
        timings["retrieval_ms"] = (time.perf_counter() - t0) * 1000

        if not hits:
            return Answer(question, NO_ANSWER, [], [], mode, self.llm.model, timings)

        t1 = time.perf_counter()
        raw = self.llm.complete(SYSTEM_PROMPT, build_prompt(question, hits))
        timings["generation_ms"] = (time.perf_counter() - t1) * 1000
        answer, cited = parse_citations(raw, len(hits))

        sources = [
            Source(
                id=i, arxiv_id=h.arxiv_id, title=h.title, url=h.url,
                pdf_url=f"https://arxiv.org/pdf/{h.arxiv_id}#page={h.page_start}",
                page_start=h.page_start, page_end=h.page_end, section=h.section,
                snippet=h.content[:400] + ("…" if len(h.content) > 400 else ""),
                score=h.score, cited=i in cited,
            )
            for i, h in enumerate(hits, 1)
        ]
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return Answer(question, answer, sources, [h.content for h in hits], mode,
                      self.llm.model, timings)
