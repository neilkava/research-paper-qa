"""Paragraph-aware sliding-window chunking that keeps page/section provenance."""

from __future__ import annotations

from dataclasses import dataclass

from .pdf import Paragraph


@dataclass
class Chunk:
    chunk_index: int
    content: str
    page_start: int
    page_end: int
    section: str | None


def chunk_paragraphs(
    paragraphs: list[Paragraph], chunk_words: int = 220, overlap_words: int = 40
) -> list[Chunk]:
    """Pack whole paragraphs into ~chunk_words windows; split oversized paragraphs.

    Each chunk starts with the last `overlap_words` words of the previous chunk so
    a fact that straddles a boundary is retrievable from either side.
    """
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be < chunk_words")

    # Flatten into (word, page, section) so boundaries can fall anywhere when needed.
    units: list[tuple[list[str], int, str | None]] = []
    for p in paragraphs:
        words = p.text.split()
        for i in range(0, len(words), chunk_words):
            units.append((words[i : i + chunk_words], p.page, p.section))

    chunks: list[Chunk] = []
    buf: list[tuple[str, int, str | None]] = []

    def flush() -> None:
        if not buf:
            return
        pages = [pg for _, pg, _ in buf]
        # section of the majority of the *new* text, falling back to the last seen
        sections = [s for _, _, s in buf if s]
        chunks.append(
            Chunk(
                chunk_index=len(chunks),
                content=" ".join(w for w, _, _ in buf),
                page_start=min(pages),
                page_end=max(pages),
                section=max(set(sections), key=sections.count) if sections else None,
            )
        )

    new_words = 0  # words in buf that are not overlap carried from the previous chunk
    for words, page, section in units:
        if new_words and new_words + len(words) > chunk_words:
            flush()
            buf = buf[-overlap_words:] if overlap_words else []
            new_words = 0
        buf.extend((w, page, section) for w in words)
        new_words += len(words)
    if new_words:
        flush()
    return chunks
