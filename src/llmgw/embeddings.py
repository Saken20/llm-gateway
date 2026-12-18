"""Embedders for the semantic cache: a real model behind an upstream, or offline hashing."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import numpy.typing as npt

from llmgw.protocols import Upstream
from llmgw.types import EmbeddingRequest

_WORD = re.compile(r"\w+")


class HashedEmbedder:
    """Signed feature hashing over words + char trigrams. Needs no model, so CI and
    offline runs work; trigrams catch kk/ru word endings. Weak on real paraphrases."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashed-{dim}"

    def _add(self, v: npt.NDArray[np.float32], feat: str, weight: float) -> None:
        d = hashlib.blake2b(feat.encode(), digest_size=8).digest()
        v[int.from_bytes(d[:4], "little") % self.dim] += weight if d[4] & 1 else -weight

    def vector(self, text: str) -> npt.NDArray[np.float32]:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in _WORD.findall(text.lower()):
            self._add(v, w, 1.0)
            padded = f"<{w}>"
            for i in range(len(padded) - 2):
                self._add(v, padded[i : i + 3], 0.5)
        n = float(np.linalg.norm(v))
        return v / n if n else v

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.vector(t).tolist() for t in texts]


class UpstreamEmbedder:
    def __init__(self, upstream: Upstream, model: str) -> None:
        self._up = upstream
        self._model = model
        self.name = f"{upstream.name}/{model}"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        resp = await self._up.embeddings(EmbeddingRequest(model=self._model, input=texts))
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
