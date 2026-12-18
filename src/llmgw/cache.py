"""Response cache in Redis: exact request hash first, then semantic match on the last
user turn. Semantic entries are grouped by an exact hash of everything else (system
prompt, earlier turns, params), so a paraphrase only hits under the same context."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import numpy.typing as npt
from redis.asyncio import Redis

from llmgw.config import CacheConfig
from llmgw.logs import get_logger
from llmgw.metrics import Metrics
from llmgw.protocols import CacheHit, Embedder
from llmgw.types import ChatCompletionRequest, ChatCompletionResponse

log = get_logger(__name__)

# don't change the answer, so they don't belong in the key
_IGNORED = {"stream", "stream_options", "user"}


def fingerprint(req: ChatCompletionRequest, drop_last: bool = False) -> str:
    d = req.model_dump(mode="json", exclude_none=True, exclude=_IGNORED)
    if drop_last:
        d["messages"] = d["messages"][:-1]
    raw = json.dumps(d, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


_KK = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
_DIGITS = re.compile(r"\d+")


def semantic_guard(text: str) -> str:
    """Things a near-duplicate must share to reuse an answer: script/language and the
    exact numbers. bge-m3 is multilingual, so without this a kk question got the ru answer."""
    if any(ch in _KK for ch in text):
        lang = "kk"
    else:
        cyr = sum("а" <= ch.lower() <= "я" or ch in "ёЁ" for ch in text)
        lat = sum("a" <= ch.lower() <= "z" for ch in text)
        lang = "cyr" if cyr > lat else "lat"
    return lang + ":" + ",".join(_DIGITS.findall(text))


def _s(x: Any) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


class RedisCache:
    def __init__(
        self,
        redis: Redis,
        cfg: CacheConfig,
        embedder: Embedder | None,
        metrics: Metrics | None = None,
        clock: Callable[[], float] = time.time,
        prefix: str = "llmgw:cache",
    ) -> None:
        self._r = redis
        self._cfg = cfg
        self._emb = embedder if cfg.semantic_enabled else None
        self._metrics = metrics
        self._clock = clock
        self._prefix = prefix
        # lookup embeds the query, store needs the same vector right after
        self._memo: OrderedDict[str, npt.NDArray[np.float32]] = OrderedDict()

    # --- public -----------------------------------------------------------

    async def lookup(self, scope: str, req: ChatCompletionRequest) -> CacheHit | None:
        try:
            raw = await self._r.get(self._exact_key(scope, req))
            if raw is not None:
                return CacheHit(ChatCompletionResponse.model_validate_json(raw), "exact")
            return await self._semantic_lookup(scope, req)
        except Exception as e:  # best effort: a broken cache must not break requests
            self._failed("lookup", e)
            return None

    async def store(
        self, scope: str, req: ChatCompletionRequest, resp: ChatCompletionResponse
    ) -> None:
        try:
            data = resp.model_dump_json()
            await self._r.set(self._exact_key(scope, req), data, ex=self._cfg.exact_ttl_s)
            await self._semantic_store(scope, req, data)
        except Exception as e:
            self._failed("store", e)

    # --- internals --------------------------------------------------------

    def _failed(self, op: str, e: Exception) -> None:
        log.warning("cache %s failed", op, extra={"error": repr(e)})
        if self._metrics:
            self._metrics.dependency_errors.labels("cache", op).inc()

    def _exact_key(self, scope: str, req: ChatCompletionRequest) -> str:
        return f"{self._prefix}:{scope}:x:{fingerprint(req)}"

    def _split(self, scope: str, req: ChatCompletionRequest) -> tuple[str, str] | None:
        """(query text, group key) or None when the semantic layer doesn't apply."""
        if self._emb is None:
            return None
        last = req.messages[-1]
        query = last.text().strip()
        if last.role != "user" or not query or len(query) > self._cfg.semantic_max_chars:
            return None
        group = hashlib.sha256(
            f"{self._emb.name}|{semantic_guard(query)}|{fingerprint(req, drop_last=True)}".encode()
        ).hexdigest()[:24]
        return query, f"{self._prefix}:{scope}:s:{group}"

    async def _vector(self, text: str) -> npt.NDArray[np.float32]:
        v = self._memo.get(text)
        if v is None:
            assert self._emb is not None
            raw = (await self._emb.embed([text]))[0]
            v = np.asarray(raw, dtype=np.float32)
            n = float(np.linalg.norm(v))
            v = v / n if n else v
            self._memo[text] = v
            if len(self._memo) > 512:
                self._memo.popitem(last=False)
        else:
            self._memo.move_to_end(text)
        return v

    async def _semantic_lookup(self, scope: str, req: ChatCompletionRequest) -> CacheHit | None:
        split = self._split(scope, req)
        if split is None:
            return None
        query, base = split
        await self._prune(base)
        entries = await self._r.hgetall(f"{base}:v")
        if not entries:
            return None
        q = await self._vector(query)
        ids: list[Any] = []
        rows: list[npt.NDArray[np.float32]] = []
        for k, blob in entries.items():
            if not isinstance(blob, bytes):
                continue  # a str-decoding client would mangle the vectors
            v = np.frombuffer(blob, dtype=np.float32)
            if v.shape == q.shape:
                ids.append(k)
                rows.append(v)
        if not rows:
            return None
        # brute force is fine for max_entries_per_scope ~1k; past that use a vector index
        sims = np.stack(rows) @ q
        best = int(np.argmax(sims))
        sim = float(sims[best])
        if sim < self._cfg.semantic_threshold:
            return None
        raw = await self._r.get(f"{base}:r:{_s(ids[best])}")
        if raw is None:
            await self._drop(base, [ids[best]])
            return None
        return CacheHit(ChatCompletionResponse.model_validate_json(raw), "semantic", sim)

    async def _semantic_store(self, scope: str, req: ChatCompletionRequest, data: str) -> None:
        split = self._split(scope, req)
        if split is None:
            return
        query, base = split
        vec = await self._vector(query)
        eid = fingerprint(req)[:32]
        ttl = self._cfg.semantic_ttl_s
        async with self._r.pipeline(transaction=True) as p:
            p.hset(f"{base}:v", eid, vec.tobytes())
            p.zadd(f"{base}:t", {eid: self._clock()})
            p.set(f"{base}:r:{eid}", data, ex=ttl)
            p.expire(f"{base}:v", ttl)
            p.expire(f"{base}:t", ttl)
            await p.execute()
        over = await self._r.zcard(f"{base}:t") - self._cfg.max_entries_per_scope
        if over > 0:
            await self._drop(base, await self._r.zrange(f"{base}:t", 0, over - 1))

    async def _prune(self, base: str) -> None:
        cutoff = self._clock() - self._cfg.semantic_ttl_s
        await self._drop(base, await self._r.zrangebyscore(f"{base}:t", "-inf", cutoff))

    async def _drop(self, base: str, ids: Iterable[Any]) -> None:
        keys = [_s(i) for i in ids]
        if not keys:
            return
        async with self._r.pipeline(transaction=True) as p:
            p.zrem(f"{base}:t", *keys)
            p.hdel(f"{base}:v", *keys)
            p.delete(*(f"{base}:r:{k}" for k in keys))
            await p.execute()
