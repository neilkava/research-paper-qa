from arxiv_rag.arxiv_client import parse_feed
from arxiv_rag.chunking import chunk_paragraphs
from arxiv_rag.pdf import Paragraph, extract_paragraphs
from arxiv_rag.qa import parse_citations
from arxiv_rag.retrieval import rrf_fuse

from .conftest import CORPUS, make_pdf

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <published>2017-06-12T17:57:34Z</published>
    <title>Attention Is All
      You Need</title>
    <summary>  The dominant sequence transduction models...  </summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <category term="cs.CL"/><category term="cs.LG"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/hep-th/9901001v2</id>
    <title>Old style id</title><summary>x</summary>
  </entry>
</feed>"""


def test_parse_feed():
    a, b = parse_feed(FEED)
    assert a.arxiv_id == "1706.03762" and a.version == 7
    assert a.title == "Attention Is All You Need"
    assert a.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert a.categories == ["cs.CL", "cs.LG"]
    assert a.pdf_url == "https://arxiv.org/pdf/1706.03762v7"
    assert a.published.year == 2017
    assert b.arxiv_id == "hep-th/9901001" and b.version == 2


def test_pdf_extraction_sections_pages_and_reference_cutoff():
    title, pages = CORPUS["1706.03762"]
    paras, n_pages = extract_paragraphs(make_pdf(pages))
    assert n_pages == 2
    text = " ".join(p.text for p in paras)
    assert "Multi-head attention" in text
    assert "should never be indexed" not in text  # references dropped
    adam = next(p for p in paras if "Adam" in p.text)
    assert adam.page == 2 and adam.section == "5 Training"
    heads = next(p for p in paras if "h = 8" in p.text)
    assert heads.section == "3 Model Architecture"


def test_chunking_overlap_and_provenance():
    paras = [Paragraph(" ".join(f"w{i}" for i in range(100)), 1, "Intro"),
             Paragraph(" ".join(f"x{i}" for i in range(30)), 2, "Method")]
    chunks = chunk_paragraphs(paras, chunk_words=50, overlap_words=10)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.content.split()) <= 60 for c in chunks)
    # overlap: each chunk begins with the previous chunk's last 10 words
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.content.split()[:10] == prev.content.split()[-10:]
    assert chunks[-1].page_end == 2
    words = set(" ".join(c.content for c in chunks).split())
    assert {"w0", "w99", "x0", "x29"} <= words  # nothing lost


def test_rrf():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60)
    ids = [d for d, _ in fused]
    assert ids[0] == 1 and ids[1] == 3  # in both lists, high ranks
    assert set(ids) == {1, 2, 3, 4}
    assert abs(dict(fused)[1] - (1 / 61 + 1 / 62)) < 1e-12


def test_parse_citations_drops_invalid():
    text, used = parse_citations("A holds [1]. B holds [2, 7]. C [9] .", 3)
    assert used == [1, 2]
    assert "[9]" not in text and "[2]" in text and "C." in text
