"""PDF → paragraphs with page numbers and section headings (PyMuPDF)."""

from __future__ import annotations

import re
from dataclasses import dataclass

# "3 Method", "3.2 Training Details", "A Appendix", "IV. EXPERIMENTS"
_HEADING_RE = re.compile(
    r"^(?:(?:\d{1,2}(?:\.\d{1,2}){0,2})|[A-H](?:\.\d{1,2})?|[IVX]{1,5}\.)\s+"
    r"[A-Z][A-Za-z0-9 ,:&()\-/]{2,80}$"
)
_UNNUMBERED = {
    "abstract", "introduction", "related work", "background", "method", "methods",
    "methodology", "experiments", "results", "discussion", "conclusion", "conclusions",
    "limitations", "acknowledgements", "acknowledgments", "appendix",
}
_REFERENCES = {"references", "bibliography", "reference"}


@dataclass
class Paragraph:
    text: str
    page: int  # 1-based
    section: str | None


def _clean_block(text: str) -> str:
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate across line breaks
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _strip_number(h: str) -> str:
    return re.sub(r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}|[A-H](?:\.\d{1,2})?|[IVX]{1,5}\.)\s+", "", h).strip()


def _heading(line: str, whole_block: bool = True) -> str | None:
    """whole_block: the line is the entire text block (headings usually are)."""
    s = line.strip()
    if not 3 <= len(s) <= 90:
        return None
    if s.lower() in _UNNUMBERED or s.lower() in _REFERENCES:
        return s
    if _HEADING_RE.match(s) and not s.endswith(".") and len(_strip_number(s).split()) <= 8:
        # Letter/Roman prefixes ("A Appendix", "IV. RESULTS") are only trusted on their own
        # block, otherwise a sentence like "A dense retriever ..." would look like a heading.
        if s[0].isdigit() or whole_block:
            return s
    return None


def is_references_heading(h: str) -> bool:
    return _strip_number(h).lower() in _REFERENCES or h.lower() in _REFERENCES


def extract_paragraphs(pdf_bytes: bytes, drop_references: bool = True) -> tuple[list[Paragraph], int]:
    """Returns (paragraphs, n_pages). Stops at the References section by default."""
    import pymupdf

    paragraphs: list[Paragraph] = []
    section: str | None = None
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        n_pages = doc.page_count
        for pno, page in enumerate(doc, start=1):
            # blocks: (x0, y0, x1, y1, text, block_no, block_type); type 0 = text
            for b in page.get_text("blocks", sort=True):
                if b[6] != 0:
                    continue
                # some PDFs (odd fonts) yield NUL bytes, which Postgres text cannot store
                raw = b[4].replace("\x00", "").strip()
                if not raw:
                    continue
                first_line = raw.split("\n", 1)[0]
                h = _heading(first_line, whole_block="\n" not in raw)
                if h:
                    if drop_references and is_references_heading(h):
                        return paragraphs, n_pages
                    section = h
                    raw = raw.split("\n", 1)[1] if "\n" in raw else ""
                text = _clean_block(raw)
                # skip page numbers, running headers, tiny fragments
                if len(text) < 25 or re.fullmatch(r"[\d\s]+", text):
                    continue
                paragraphs.append(Paragraph(text=text, page=pno, section=section))
    return paragraphs, n_pages
