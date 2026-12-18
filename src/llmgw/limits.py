"""Token-bucket rate limits and daily usage counters in Redis (shared by all replicas)."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from redis.asyncio import Redis

from llmgw.protocols import RateLimitResult, UsageRecord

# one round trip and atomic, so concurrent replicas can't double-spend a token.
# floats go back as strings: Redis truncates Lua numbers to integers
_BUCKET = """
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local b = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(b[1]) or burst
local ts = tonumber(b[2]) or now
tokens = math.min(burst, tokens + math.max(0, now - ts) * rate)
local allowed = 0
local retry = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry = (cost - tokens) / rate
end
redis.call('HSET', KEYS[1], 'tokens', tokens, 'ts', math.max(ts, now))
redis.call('PEXPIRE', KEYS[1], math.ceil(burst / rate * 1000) + 1000)
return {allowed, tostring(tokens), tostring(retry)}
"""


class RedisRateLimiter:
    def __init__(
        self, redis: Redis, prefix: str = "llmgw:rl", clock: Callable[[], float] = time.time
    ) -> None:
        self._script = redis.register_script(_BUCKET)
        self._prefix = prefix
        self._clock = clock

    async def acquire(
        self, key: str, rate_per_s: float, burst: int, cost: float = 1.0
    ) -> RateLimitResult:
        allowed, remaining, retry = await self._script(
            keys=[f"{self._prefix}:{key}"], args=[rate_per_s, burst, self._clock(), cost]
        )
        return RateLimitResult(bool(int(allowed)), float(remaining), float(retry))


_FIELDS = (
    "requests",
    "cached_requests",
    "prompt_tokens",
    "completion_tokens",
    "cost_usd",
    "saved_tokens",
    "saved_usd",
)


class RedisAccountant:
    """Per-day hashes per team and per API key. Days are UTC."""

    def __init__(
        self,
        redis: Redis,
        prefix: str = "llmgw:usage",
        clock: Callable[[], float] = time.time,
        keep_days: int = 8,
    ) -> None:
        self._r = redis
        self._prefix = prefix
        self._clock = clock
        self._keep_s = keep_days * 86400

    def day(self) -> str:
        return datetime.fromtimestamp(self._clock(), UTC).strftime("%Y%m%d")

    def seconds_to_midnight(self) -> int:
        now = self._clock()
        return int(86400 - now % 86400) + 1

    def _key(self, kind: str, name: str) -> str:
        return f"{self._prefix}:{self.day()}:{kind}:{name}"

    async def tokens_used_today(self, team: str) -> int:
        p, c = await self._r.hmget(self._key("team", team), ["prompt_tokens", "completion_tokens"])
        return int(p or 0) + int(c or 0)

    async def usage_today(self, team: str) -> dict[str, float]:
        raw = await self._r.hgetall(self._key("team", team))
        got = {k.decode() if isinstance(k, bytes) else k: float(v) for k, v in raw.items()}
        return {f: got.get(f, 0.0) for f in _FIELDS}

    async def record(self, rec: UsageRecord) -> None:
        """cached=True means nothing was spent: tokens/cost go to the saved_* fields."""
        async with self._r.pipeline(transaction=False) as p:
            for key in (self._key("team", rec.team), self._key("key", rec.api_key_id)):
                p.hincrby(key, "requests", 1)
                if rec.cached:
                    p.hincrby(key, "cached_requests", 1)
                    p.hincrby(key, "saved_tokens", rec.prompt_tokens + rec.completion_tokens)
                    p.hincrbyfloat(key, "saved_usd", rec.cost_usd)
                else:
                    p.hincrby(key, "prompt_tokens", rec.prompt_tokens)
                    p.hincrby(key, "completion_tokens", rec.completion_tokens)
                    p.hincrbyfloat(key, "cost_usd", rec.cost_usd)
                p.expire(key, self._keep_s)
            await p.execute()
