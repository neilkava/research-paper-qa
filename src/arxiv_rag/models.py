"""Embedding and reranking models behind small interfaces.

Real backends use sentence-transformers. The "hash"/"lexical" backends are
deterministic, dependency-free stand-ins for tests and offline smoke runs.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

from .config import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------- embeddings
class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, query_instruction: str = "", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=None)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self.query_instruction = query_instruction
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=len(texts) > 256, convert_to_numpy=True,
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            self.query_instruction + text, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)


class HashEmbedder:
    """Feature-hashed bag of unigrams+bigrams, L2-normalised. Not semantic, but stable."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = _tokens(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        if n == 0:
            v[0] = 1.0
            return v
        return v / n

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


# ----------------------------------------------------------------- rerankers
class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 16, max_length: int = 512):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=max_length)
        self.batch_size = batch_size

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self.model.predict(
            [(query, p) for p in passages], batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(s) for s in np.asarray(scores).reshape(-1)]


class LexicalReranker:
    """Query-term coverage; a cheap stand-in for tests."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(_tokens(query))
        out = []
        for p in passages:
            pt = _tokens(p)
            ps = set(pt)
            out.append(len(q & ps) / (len(q) or 1) + 1e-3 * len(ps & q) / (len(pt) or 1))
        return out


@lru_cache
def _embedder(backend: str, model: str, instr: str, dim: int) -> Embedder:
    if backend == "hash":
        return HashEmbedder(dim)
    return SentenceTransformerEmbedder(model, instr)


@lru_cache
def _reranker(backend: str, model: str) -> Reranker | None:
    if backend == "none":
        return None
    if backend == "lexical":
        return LexicalReranker()
    return CrossEncoderReranker(model)


def get_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    e = _embedder(s.embedding_backend, s.embedding_model, s.query_instruction, s.embedding_dim)
    if e.dim != s.embedding_dim:
        raise ValueError(
            f"{s.embedding_model} produces {e.dim}-d vectors but EMBEDDING_DIM={s.embedding_dim}"
        )
    return e


def get_reranker(settings: Settings | None = None) -> Reranker | None:
    s = settings or get_settings()
    return _reranker(s.reranker_backend, s.reranker_model)
