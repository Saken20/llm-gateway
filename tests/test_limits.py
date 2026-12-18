from collections.abc import AsyncIterator

import pytest
from fakeredis import aioredis

from llmgw.limits import RedisAccountant, RedisRateLimiter
from llmgw.protocols import UsageRecord


class Clock:
    def __init__(self) -> None:
        self.t = 1_766_102_400.0  # 2025-12-19 00:00 UTC

    def __call__(self) -> float:
        return self.t


@pytest.fixture
async def redis() -> AsyncIterator[aioredis.FakeRedis]:
    r = aioredis.FakeRedis()
    yield r
    await r.aclose()


async def test_token_bucket(redis: aioredis.FakeRedis) -> None:
    clock = Clock()
    rl = RedisRateLimiter(redis, clock=clock)
    got = [(await rl.acquire("team:a", rate_per_s=2, burst=3)).allowed for _ in range(4)]
    assert got == [True, True, True, False]
    res = await rl.acquire("team:a", 2, 3)
    assert not res.allowed and res.retry_after_s == pytest.approx(0.5)
    clock.t += 0.5
    assert (await rl.acquire("team:a", 2, 3)).allowed
    # other keys have their own bucket
    assert (await rl.acquire("team:b", 2, 3)).allowed


async def test_bucket_refills_to_burst_only(redis: aioredis.FakeRedis) -> None:
    clock = Clock()
    rl = RedisRateLimiter(redis, clock=clock)
    await rl.acquire("k", 1, 2)
    clock.t += 100
    res = await rl.acquire("k", 1, 2)
    assert res.allowed and res.remaining == pytest.approx(1.0)


def rec(team: str = "product", cached: bool = False, p: int = 10, c: int = 5) -> UsageRecord:
    return UsageRecord(team, "key1", "cloud-small", "cloud", p, c, 0.002, cached)


async def test_accounting(redis: aioredis.FakeRedis) -> None:
    clock = Clock()
    acc = RedisAccountant(redis, clock=clock)
    await acc.record(rec())
    await acc.record(rec(p=1, c=1))
    await acc.record(rec(cached=True))
    assert await acc.tokens_used_today("product") == 17  # cached ones are free
    u = await acc.usage_today("product")
    assert u["requests"] == 3 and u["cached_requests"] == 1
    assert u["saved_tokens"] == 15
    assert u["cost_usd"] == pytest.approx(0.004) and u["saved_usd"] == pytest.approx(0.002)
    assert await redis.hget("llmgw:usage:20251219:key:key1", "requests") == b"3"
    clock.t += 86400
    assert await acc.tokens_used_today("product") == 0
    assert acc.day() == "20251220"


def test_seconds_to_midnight() -> None:
    clock = Clock()
    clock.t += 86400 - 30
    assert RedisAccountant(aioredis.FakeRedis(), clock=clock).seconds_to_midnight() == 31
