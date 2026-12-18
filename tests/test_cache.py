from collections.abc import AsyncIterator

import numpy as np
import pytest
from fakeredis import FakeServer, aioredis

from llmgw.cache import RedisCache, fingerprint, semantic_guard
from llmgw.config import CacheConfig
from llmgw.embeddings import HashedEmbedder, UpstreamEmbedder
from llmgw.metrics import Metrics
from llmgw.types import ChatCompletionRequest, ChatCompletionResponse, ChatMessage, Choice

from .conftest import FakeFactory


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


class TableEmbedder:
    """Fixed vectors so thresholds are tested exactly."""

    name = "table"

    def __init__(self) -> None:
        self.table: dict[str, list[float]] = {}
        self.calls = 0
        self.fail = False

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("embedder down")
        return [self.table.get(t, [0.0, 0.0, 1.0]) for t in texts]


def req(text: str, system: str | None = None, **kw: object) -> ChatCompletionRequest:
    msgs = [ChatMessage(role="system", content=system)] if system else []
    msgs.append(ChatMessage(role="user", content=text))
    return ChatCompletionRequest(model="auto", messages=msgs, **kw)


def resp(text: str) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        model="local-small", choices=[Choice(message=ChatMessage(role="assistant", content=text))]
    )


@pytest.fixture
async def redis() -> AsyncIterator[aioredis.FakeRedis]:
    r = aioredis.FakeRedis()
    yield r
    await r.aclose()


@pytest.fixture
def emb() -> TableEmbedder:
    e = TableEmbedder()
    e.table = {
        "how do I reset my password": [1.0, 0.0, 0.0],
        "how can I reset my password": [0.95, 0.31, 0.0],  # cos ~0.95
        "what is the weather": [0.0, 1.0, 0.0],
    }
    return e


def make(
    redis: aioredis.FakeRedis, emb: TableEmbedder, clock: Clock | None = None, **cfg: object
) -> RedisCache:
    return RedisCache(redis, CacheConfig(**cfg), emb, Metrics(), clock or Clock())


def test_fingerprint_ignores_transport_fields() -> None:
    a = req("hi")
    b = req("hi", stream=True, user="u1")
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(a) != fingerprint(req("hi", max_tokens=5))


async def test_exact_hit_and_scope_isolation(redis: aioredis.FakeRedis, emb: TableEmbedder) -> None:
    c = make(redis, emb, semantic_enabled=False)
    assert await c.lookup("product:auto:small", req("hi")) is None
    await c.store("product:auto:small", req("hi"), resp("hello"))
    hit = await c.lookup("product:auto:small", req("hi"))
    assert hit and hit.layer == "exact" and hit.response.text() == "hello"
    assert await c.lookup("risk:auto:small", req("hi")) is None
    keys = await redis.keys("llmgw:cache:product:*")
    assert 0 < await redis.ttl(keys[0]) <= 3600


async def test_semantic_hit_above_threshold(redis: aioredis.FakeRedis, emb: TableEmbedder) -> None:
    c = make(redis, emb, semantic_threshold=0.9)
    await c.store("s", req("how do I reset my password"), resp("use the link"))
    hit = await c.lookup("s", req("how can I reset my password"))
    assert hit and hit.layer == "semantic" and hit.similarity == pytest.approx(0.95, abs=0.01)
    assert await c.lookup("s", req("what is the weather")) is None


async def test_semantic_respects_threshold(redis: aioredis.FakeRedis, emb: TableEmbedder) -> None:
    c = make(redis, emb, semantic_threshold=0.97)
    await c.store("s", req("how do I reset my password"), resp("x"))
    assert await c.lookup("s", req("how can I reset my password")) is None


async def test_semantic_needs_same_context(redis: aioredis.FakeRedis, emb: TableEmbedder) -> None:
    c = make(redis, emb)
    await c.store("s", req("how do I reset my password", system="bank bot"), resp("x"))
    assert await c.lookup("s", req("how do I reset my password", system="telco bot")) is None
    assert await c.lookup("s", req("how do I reset my password", system="bank bot")) is not None


async def test_semantic_ttl_and_cap(redis: aioredis.FakeRedis, emb: TableEmbedder) -> None:
    clock = Clock()
    c = make(redis, emb, clock, semantic_ttl_s=60, max_entries_per_scope=2)
    emb.table |= {"a": [1, 0, 0], "b": [0, 1, 0], "c": [0, 0, 1]}
    for t in ("a", "b", "c"):
        clock.t += 1
        await c.store("s", req(t), resp(t))
    # cap of 2 evicted "a"; exact layer still has it, so check semantics via a twin text
    emb.table["a-twin"] = [1, 0, 0]
    assert await c.lookup("s", req("a-twin")) is None
    emb.table["c-twin"] = [0, 0, 1]
    assert await c.lookup("s", req("c-twin")) is not None
    clock.t += 61
    assert await c.lookup("s", req("c-twin")) is None


async def test_embedding_reused_between_lookup_and_store(
    redis: aioredis.FakeRedis, emb: TableEmbedder
) -> None:
    c = make(redis, emb)
    await c.store("s", req("what is the weather"), resp("sunny"))
    calls = emb.calls
    await c.lookup("s", req("how do I reset my password"))
    await c.store("s", req("how do I reset my password"), resp("x"))
    assert emb.calls == calls + 1


async def test_skips_long_and_non_user_last(redis: aioredis.FakeRedis, emb: TableEmbedder) -> None:
    c = make(redis, emb, semantic_max_chars=10)
    await c.store("s", req("a" * 50), resp("x"))
    assert emb.calls == 0


async def test_embedder_failure_is_a_miss(redis: aioredis.FakeRedis, emb: TableEmbedder) -> None:
    metrics = Metrics()
    c = RedisCache(redis, CacheConfig(), emb, metrics, Clock())
    await c.store("s", req("how do I reset my password"), resp("x"))
    emb.fail = True
    assert await c.lookup("s", req("how can I reset my password")) is None
    assert metrics.dependency_errors.labels("cache", "lookup")._value.get() == 1
    # exact layer is checked before embeddings, so it still works
    assert await c.lookup("s", req("how do I reset my password")) is not None


async def test_redis_down_is_a_miss(emb: TableEmbedder) -> None:
    server = FakeServer()
    server.connected = False
    broken = aioredis.FakeRedis(server=server)
    c = make(broken, emb)
    assert await c.lookup("s", req("hi")) is None
    await c.store("s", req("hi"), resp("x"))  # must not raise


def test_hashed_embedder() -> None:
    e = HashedEmbedder(dim=128)
    a, b, c = (
        e.vector("Как сбросить пароль?"),
        e.vector("как сбросить пароль"),
        e.vector("курс доллара сегодня"),
    )
    assert np.linalg.norm(a) == pytest.approx(1.0)
    assert float(a @ b) == pytest.approx(1.0)
    assert float(a @ c) < 0.5
    assert float(np.linalg.norm(e.vector(""))) == 0.0


async def test_upstream_embedder(make_fake: FakeFactory) -> None:
    _, up = make_fake("onprem", embedding_dim=16)
    e = UpstreamEmbedder(up, "fake-embed")
    vecs = await e.embed(["a b", "c"])
    assert e.name == "onprem/fake-embed" and len(vecs) == 2 and len(vecs[0]) == 16


def test_semantic_guard_splits_language_and_numbers() -> None:
    assert semantic_guard("Как открыть депозит?") == semantic_guard("Как закрыть вклад?")
    assert semantic_guard("Депозитті қалай ашамын?") != semantic_guard("Как открыть депозит?")
    assert semantic_guard("How do I open a deposit?") != semantic_guard("Как открыть депозит?")
    assert semantic_guard("15% of 200000") != semantic_guard("15% of 300000")


async def test_same_question_in_another_language_misses(redis: aioredis.FakeRedis) -> None:
    emb = TableEmbedder()
    emb.table |= {"Как заблокировать карту?": [1, 0, 0], "Картаны қалай бұғаттаймын?": [1, 0, 0]}
    c = make(redis, emb)
    await c.store("s", req("Как заблокировать карту?"), resp("ru answer"))
    assert await c.lookup("s", req("Картаны қалай бұғаттаймын?")) is None
