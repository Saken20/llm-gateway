from collections.abc import Awaitable, Callable

import pytest

from llmgw.config import BreakerConfig, GatewayConfig, ModelConfig, RetryConfig
from llmgw.metrics import Metrics
from llmgw.resilience import (
    AllUpstreamsFailed,
    Breakers,
    BreakerState,
    CircuitBreaker,
    FallbackRunner,
)
from llmgw.upstream import UpstreamError, UpstreamTimeout


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_breaker_cycle() -> None:
    clock = Clock()
    b = CircuitBreaker("cloud", threshold=2, reset_timeout_s=10, clock=clock)
    b.failure()
    assert b.allow() and b.state is BreakerState.CLOSED
    b.failure()
    assert b.state is BreakerState.OPEN and not b.allow()
    clock.t = 10
    assert b.allow() and b.state is BreakerState.HALF_OPEN
    assert not b.allow()  # one probe at a time
    b.failure()
    assert b.state is BreakerState.OPEN
    clock.t = 20
    assert b.allow()
    b.success()
    assert b.state is BreakerState.CLOSED and b.allow()


def test_stuck_probe_expires() -> None:
    clock = Clock()
    b = CircuitBreaker("x", threshold=1, reset_timeout_s=5, clock=clock)
    b.failure()
    clock.t = 5
    assert b.allow()  # probe granted, never reports back
    clock.t = 9
    assert not b.allow()
    clock.t = 10
    assert b.allow()


def _runner(
    gateway_config: GatewayConfig, metrics: Metrics, attempts: int = 2
) -> tuple[FallbackRunner, list[float]]:
    slept: list[float] = []

    async def sleep(s: float) -> None:
        slept.append(s)

    retry = RetryConfig(max_attempts=attempts, backoff_s=0.1)
    return FallbackRunner(
        retry, Breakers(BreakerConfig(failure_threshold=3)), metrics, sleep
    ), slept


def _chain(cfg: GatewayConfig, *names: str) -> list[ModelConfig]:
    return [m for n in names if (m := cfg.model(n))]


def _op(failures: dict[str, list[Exception]]) -> Callable[[ModelConfig], Awaitable[str]]:
    async def op(m: ModelConfig) -> str:
        errs = failures.get(m.name, [])
        if errs:
            raise errs.pop(0)
        return m.name

    return op


async def test_retry_then_success(gateway_config: GatewayConfig) -> None:
    metrics = Metrics()
    runner, slept = _runner(gateway_config, metrics)
    op = _op({"local-small": [UpstreamError("onprem", "boom", 503)]})
    res, _, idx = await runner.run(_chain(gateway_config, "local-small", "cloud-small"), op)
    assert (res, idx) == ("local-small", 0)
    assert slept == [0.1]
    assert metrics.retries.labels("onprem")._value.get() == 1


async def test_fallback_after_retries(gateway_config: GatewayConfig) -> None:
    metrics = Metrics()
    runner, _ = _runner(gateway_config, metrics)
    op = _op({"local-small": [UpstreamTimeout("onprem", "t"), UpstreamTimeout("onprem", "t")]})
    res, _, idx = await runner.run(_chain(gateway_config, "local-small", "cloud-small"), op)
    assert (res, idx) == ("cloud-small", 1)
    assert metrics.fallbacks.labels("local-small", "cloud-small")._value.get() == 1
    assert metrics.upstream_errors.labels("onprem", "timeout")._value.get() == 2


async def test_non_retryable_skips_to_next(gateway_config: GatewayConfig) -> None:
    runner, slept = _runner(gateway_config, Metrics())
    err = UpstreamError("onprem", "model not found", 404, retryable=False)
    _, model, _ = await runner.run(
        _chain(gateway_config, "local-small", "cloud-small"), _op({"local-small": [err]})
    )
    assert model.name == "cloud-small" and slept == []
    assert runner.breakers.get("onprem").state is BreakerState.CLOSED


async def test_open_circuit_is_skipped(gateway_config: GatewayConfig) -> None:
    runner, _ = _runner(gateway_config, Metrics(), attempts=1)
    for _ in range(3):
        runner.breakers.get("onprem").failure()
    calls: list[str] = []

    async def op(m: ModelConfig) -> str:
        calls.append(m.name)
        return m.name

    await runner.run(_chain(gateway_config, "local-small", "cloud-small"), op)
    assert calls == ["cloud-small"]


async def test_all_failed(gateway_config: GatewayConfig) -> None:
    runner, _ = _runner(gateway_config, Metrics(), attempts=1)
    op = _op(
        {
            "local-small": [UpstreamError("onprem", "down", 503)],
            "cloud-small": [UpstreamTimeout("cloud", "slow")],
        }
    )
    with pytest.raises(AllUpstreamsFailed) as ei:
        await runner.run(_chain(gateway_config, "local-small", "cloud-small"), op)
    assert isinstance(ei.value.last, UpstreamTimeout)
    assert len(ei.value.errors) == 2
