"""Minimal arXiv API client (Atom feed) with polite rate limiting."""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

API_URL = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
# arXiv asks for at most one request every 3 seconds.
MIN_INTERVAL_S = 3.0
USER_AGENT = "arxiv-rag/0.1 (research-paper Q&A demo)"

_ID_RE = re.compile(r"abs/(?P<id>.+?)(?:v(?P<ver>\d+))?$")


@dataclass
class ArxivPaper:
    arxiv_id: str  # version-less id, e.g. 1706.03762
    version: int
    title: str
    abstract: str
    authors: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    published: datetime | None = None

    @property
    def abs_url(self) -> str:
        return f"https://arxiv.org/abs/{self.arxiv_id}"

    @property
    def pdf_url(self) -> str:
        return f"https://arxiv.org/pdf/{self.arxiv_id}v{self.version}"


def _clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def parse_feed(xml_text: str) -> list[ArxivPaper]:
    root = ET.fromstring(xml_text)
    papers = []
    for e in root.findall("a:entry", NS):
        raw_id = _clean(e.findtext("a:id", namespaces=NS))
        m = _ID_RE.search(raw_id)
        if not m:
            continue
        published = e.findtext("a:published", namespaces=NS)
        papers.append(
            ArxivPaper(
                arxiv_id=m.group("id"),
                version=int(m.group("ver") or 1),
                title=_clean(e.findtext("a:title", namespaces=NS)),
                abstract=_clean(e.findtext("a:summary", namespaces=NS)),
                authors=[
                    _clean(a.findtext("a:name", namespaces=NS))
                    for a in e.findall("a:author", NS)
                ],
                categories=[c.get("term", "") for c in e.findall("a:category", NS)],
                published=datetime.fromisoformat(published.replace("Z", "+00:00"))
                if published
                else None,
            )
        )
    return papers


class ArxivClient:
    def __init__(self, timeout: float = 60.0):
        self.http = httpx.Client(
            timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT}
        )
        self._last = 0.0

    def _wait(self) -> None:
        dt = time.monotonic() - self._last
        if dt < MIN_INTERVAL_S:
            time.sleep(MIN_INTERVAL_S - dt)
        self._last = time.monotonic()

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=3, max=30), reraise=True)
    def _get(self, url: str, params: dict | None = None) -> httpx.Response:
        self._wait()
        r = self.http.get(url, params=params)
        r.raise_for_status()
        return r

    def search(
        self,
        query: str,
        max_results: int = 50,
        sort_by: str = "relevance",
        page_size: int = 100,
    ) -> list[ArxivPaper]:
        """query uses arXiv syntax, e.g. 'cat:cs.CL AND abs:"retrieval augmented"'."""
        out: list[ArxivPaper] = []
        start = 0
        while len(out) < max_results:
            n = min(page_size, max_results - len(out))
            r = self._get(
                API_URL,
                {
                    "search_query": query,
                    "start": start,
                    "max_results": n,
                    "sortBy": sort_by,
                    "sortOrder": "descending",
                },
            )
            batch = parse_feed(r.text)
            if not batch:
                break
            out.extend(batch)
            start += len(batch)
        return out[:max_results]

    def by_ids(self, ids: list[str]) -> list[ArxivPaper]:
        out: list[ArxivPaper] = []
        for i in range(0, len(ids), 100):
            r = self._get(
                API_URL, {"id_list": ",".join(ids[i : i + 100]), "max_results": 100}
            )
            out.extend(parse_feed(r.text))
        return out

    def download_pdf(self, paper: ArxivPaper) -> bytes:
        r = self._get(paper.pdf_url)
        if not r.content.startswith(b"%PDF"):
            raise ValueError(f"{paper.arxiv_id}: response is not a PDF")
        return r.content
