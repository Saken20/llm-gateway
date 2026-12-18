"""Circuit breaker per backend + retries and fallback along a route chain."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from enum import IntEnum
from typing import TypeVar

from llmgw.config import BreakerConfig, ModelConfig, RetryConfig
from llmgw.logs import get_logger
from llmgw.metrics import Metrics
from llmgw.upstream import UpstreamError, UpstreamTimeout

T = TypeVar("T")
log = get_logger(__name__)


class BreakerState(IntEnum):
    CLOSED = 0
    HALF_OPEN = 1
    OPEN = 2


class CircuitBreaker:
    """Consecutive-failure breaker. State is per process, which is fine for a
    handful of replicas: each one learns about a dead backend within a few calls."""

    def __init__(
        self,
        name: str,
        threshold: int,
        reset_timeout_s: float,
        clock: Callable[[], float] = time.monotonic,
        on_change: Callable[[str, BreakerState], None] | None = None,
    ) -> None:
        self.name = name
        self.threshold = threshold
        self.reset_timeout_s = reset_timeout_s
        self.state = BreakerState.CLOSED
        self._clock = clock
        self._on_change = on_change
        self._failures = 0
        self._opened_at = 0.0
        self._probe_at: float | None = None

    def _set(self, state: BreakerState) -> None:
        if state is not self.state:
            self.state = state
            log.warning("circuit %s", state.name.lower(), extra={"backend": self.name})
            if self._on_change:
                self._on_change(self.name, state)

    def allow(self) -> bool:
        now = self._clock()
        if self.state is BreakerState.CLOSED:
            return True
        if self.state is BreakerState.OPEN:
            if now - self._opened_at < self.reset_timeout_s:
                return False
            self._set(BreakerState.HALF_OPEN)
            self._probe_at = None
        # half-open: one probe at a time; a probe that never reported back expires
        if self._probe_at is not None and now - self._probe_at < self.reset_timeout_s:
            return False
        self._probe_at = now
        return True

    def success(self) -> None:
        self._failures = 0
        self._probe_at = None
        self._set(BreakerState.CLOSED)

    def failure(self) -> None:
        self._failures += 1
        self._probe_at = None
        if self.state is BreakerState.HALF_OPEN or self._failures >= self.threshold:
            self._opened_at = self._clock()
            self._set(BreakerState.OPEN)


class Breakers:
    def __init__(
        self,
        cfg: BreakerConfig,
        clock: Callable[[], float] = time.monotonic,
        metrics: Metrics | None = None,
    ) -> None:
        self._cfg = cfg
        self._clock = clock
        self._metrics = metrics
        self._all: dict[str, CircuitBreaker] = {}

    def _changed(self, name: str, state: BreakerState) -> None:
        if self._metrics:
            self._metrics.circuit.labels(name).set(int(state))

    def get(self, backend: str) -> CircuitBreaker:
        b = self._all.get(backend)
        if b is None:
            b = self._all[backend] = CircuitBreaker(
                backend,
                self._cfg.failure_threshold,
                self._cfg.reset_timeout_s,
                self._clock,
                self._changed,
            )
            self._changed(backend, b.state)
        return b


class AllUpstreamsFailed(Exception):
    def __init__(self, errors: list[str], last: UpstreamError | None) -> None:
        super().__init__("; ".join(errors) or "no upstream available")
        self.errors = errors
        self.last = last  # None -> nothing was even tried (circuits open)


def error_kind(e: UpstreamError) -> str:
    if isinstance(e, UpstreamTimeout):
        return "timeout"
    return f"http_{e.status}" if e.status else "transport"


class FallbackRunner:
    def __init__(
        self,
        retry: RetryConfig,
        breakers: Breakers,
        metrics: Metrics,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._retry = retry
        self.breakers = breakers
        self._metrics = metrics
        self._sleep = sleep

    async def run(
        self, chain: Sequence[ModelConfig], op: Callable[[ModelConfig], Awaitable[T]]
    ) -> tuple[T, ModelConfig, int]:
        """Returns (result, model that served, its index in the chain)."""
        errors: list[str] = []
        last: UpstreamError | None = None
        for idx, model in enumerate(chain):
            breaker = self.breakers.get(model.backend)
            for attempt in range(self._retry.max_attempts):
                if not breaker.allow():
                    errors.append(f"{model.name}: circuit open")
                    break
                if attempt:
                    self._metrics.retries.labels(model.backend).inc()
                    await self._sleep(self._retry.backoff_s * 2 ** (attempt - 1))
                t0 = time.perf_counter()
                try:
                    result = await op(model)
                except UpstreamError as e:
                    last = e
                    errors.append(f"{model.name}: {e}")
                    self._metrics.upstream_errors.labels(model.backend, error_kind(e)).inc()
                    log.warning(
                        "upstream failed",
                        extra={"model": model.name, "attempt": attempt + 1, "error": str(e)},
                    )
                    if not e.retryable:
                        # backend answered, it's the request: don't trip the breaker, don't retry
                        breaker.success()
                        break
                    breaker.failure()
                    continue
                breaker.success()
                self._metrics.upstream_latency.labels(model.backend, model.name).observe(
                    time.perf_counter() - t0
                )
                if idx:
                    self._metrics.fallbacks.labels(chain[0].name, model.name).inc()
                return result, model, idx
        raise AllUpstreamsFailed(errors, last)
