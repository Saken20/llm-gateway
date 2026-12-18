"""End-to-end through HTTP: gateway app -> fake on-prem + fake cloud upstreams, fakeredis."""

import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from fakeredis import FakeServer, aioredis
from fastapi import FastAPI

from llmgw.app import create_app
from llmgw.config import GatewayConfig, Settings
from llmgw.gateway import Gateway
from llmgw.metrics import Metrics
from llmgw.protocols import Upstream, UsageRecord
from llmgw.types import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatMessage,
    ChunkChoice,
    Delta,
)
from llmgw.upstream import OpenAICompatUpstream, UpstreamError
from llmgw.upstream.fake import FakeStats, FakeUpstreamConfig, create_fake_upstream

IIN = "900101300007"


@dataclass
class Env:
    client: httpx.AsyncClient
    gw: Gateway
    onprem: FastAPI
    cloud: FastAPI
    metrics: Metrics

    @staticmethod
    def stats(app: FastAPI) -> FakeStats:
        s: FakeStats = app.state.fake["stats"]
        return s

    @staticmethod
    def fake(app: FastAPI) -> FakeUpstreamConfig:
        c: FakeUpstreamConfig = app.state.fake["cfg"]
        return c

    def metric(self, name: str, **labels: str) -> float:
        return self.metrics.registry.get_sample_value(name, labels) or 0.0

    async def chat(
        self, text: str, key: str = "sk-ops", headers: Mapping[str, str] | None = None, **kw: Any
    ) -> httpx.Response:
        body = {"model": "auto", "messages": [{"role": "user", "content": text}], **kw}
        h = {"Authorization": f"Bearer {key}", **(headers or {})}
        return await self.client.post("/v1/chat/completions", json=body, headers=h)


def _fake_upstreams() -> tuple[FastAPI, FastAPI, dict[str, Upstream]]:
    onprem = create_fake_upstream(
        FakeUpstreamConfig(name="onprem", reply_words=8, embedding_dim=32)
    )
    cloud = create_fake_upstream(FakeUpstreamConfig(name="cloud", reply_words=8))
    ups: dict[str, Upstream] = {
        n: OpenAICompatUpstream(n, f"http://{n}.test/v1", transport=httpx.ASGITransport(app=a))
        for n, a in (("onprem", onprem), ("cloud", cloud))
    }
    return onprem, cloud, ups


@pytest.fixture
def cfg(config_dict: dict[str, Any]) -> GatewayConfig:
    # roomy limits for most tests; "product" keeps its tight ones
    config_dict["teams"].append(
        {"name": "ops", "api_keys": ["sk-ops"], "rate_limit": {"requests_per_s": 500, "burst": 500}}
    )
    config_dict["models"].append(
        {"name": "cloud-embed", "backend": "cloud", "upstream_model": "e", "kind": "embedding"}
    )
    return GatewayConfig.model_validate(config_dict)


async def _env(
    cfg: GatewayConfig, upstreams: dict[str, Upstream] | None = None, redis: Any = None
) -> tuple[Env, Any]:
    onprem, cloud, ups = _fake_upstreams()
    redis = redis if redis is not None else aioredis.FakeRedis()
    metrics = Metrics()
    app = create_app(
        Settings(), config=cfg, upstreams={**ups, **(upstreams or {})}, redis=redis, metrics=metrics
    )
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw.test")
    return Env(client, app.state.gateway, onprem, cloud, metrics), redis


@pytest.fixture
async def env(cfg: GatewayConfig) -> AsyncIterator[Env]:
    e, redis = await _env(cfg)
    yield e
    await e.client.aclose()
    await e.gw.aclose()
    await redis.aclose()


def sse_events(text: str) -> list[Any]:
    out: list[Any] = []
    for line in text.splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def sse_text(events: list[Any]) -> str:
    return "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in events
        if isinstance(c, dict) and c.get("choices")
    )


# --- auth / models -------------------------------------------------------------


async def test_auth(env: Env) -> None:
    h_json = {"Content-Type": "application/json", "Authorization": "Bearer sk-ops"}
    r = await env.client.post("/v1/chat/completions", json={"model": "auto", "messages": []})
    assert r.status_code == 400  # body is validated first, still OpenAI-shaped
    assert r.json()["error"]["type"] == "invalid_request_error"
    r = await env.chat("hi", key="sk-nope")
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
    r = await env.client.get("/v1/models", headers={"x-api-key": "sk-ops"})
    assert r.status_code == 200
    r = await env.client.post("/v1/chat/completions", content=b"{not json", headers=h_json)
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert (await env.client.get("/nope")).json()["error"]["message"] == "Not Found"


async def test_models_per_team(env: Env) -> None:
    ids = lambda r: {m["id"] for m in r.json()["data"]}  # noqa: E731
    ops = await env.client.get("/v1/models", headers={"Authorization": "Bearer sk-ops"})
    assert {"auto", "small", "large", "cloud-large", "local-embed"} <= ids(ops)
    risk = await env.client.get("/v1/models", headers={"Authorization": "Bearer sk-risk"})
    assert "cloud-large" not in ids(risk) and "local-small" in ids(risk)


async def test_unknown_and_wrong_kind_model(env: Env) -> None:
    r = await env.chat("hi", model="gpt-9")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    labels = {"endpoint": "chat", "team": "ops", "model": "unknown", "status": "404"}
    assert env.metric("llmgw_requests_total", **labels) == 1
    r = await env.chat("hi", model="local-embed")
    assert r.status_code == 404


# --- routing / cache -------------------------------------------------------------


async def test_simple_onprem_then_exact_then_semantic(env: Env) -> None:
    r = await env.chat("What is the capital of France", headers={"x-request-id": "abc"})
    assert r.status_code == 200, r.text
    assert r.headers["x-request-id"] == "abc"
    assert r.headers["x-llmgw-model"] == "local-small"
    assert r.headers["x-llmgw-route"] == "simple"
    assert r.headers["x-llmgw-cache"] == "miss"
    body = r.json()
    assert body["model"] == "local-small"
    assert body["choices"][0]["message"]["content"].startswith("[onprem/fake-small]")
    assert body["usage"]["completion_tokens"] == 8

    r2 = await env.chat("What is the capital of France")
    assert r2.headers["x-llmgw-cache"] == "exact"
    assert r2.json()["choices"] == body["choices"] and r2.json()["id"] != body["id"]

    r3 = await env.chat("what is  the capital of france")  # fake embedder lowercases
    assert r3.headers["x-llmgw-cache"] == "semantic"
    assert env.stats(env.onprem).chat == 1
    for result in ("miss", "exact", "semantic"):
        assert env.metric("llmgw_cache_lookups_total", result=result) == 1
    assert env.metric("llmgw_cache_saved_tokens_total", team="ops") > 0


async def test_complex_goes_cloud_and_is_billed(env: Env) -> None:
    r = await env.chat("Explain step by step how deposits are insured")
    assert r.headers["x-llmgw-model"] == "cloud-large"
    u = r.json()["usage"]
    cost = (u["prompt_tokens"] * 2.5 + u["completion_tokens"] * 10.0) / 1e6
    assert float(r.headers["x-llmgw-cost-usd"]) == pytest.approx(cost)
    usage = (await env.client.get("/v1/usage", headers={"x-api-key": "sk-ops"})).json()
    assert usage["cost_usd"] == pytest.approx(cost)
    assert usage["prompt_tokens"] == u["prompt_tokens"]
    assert env.metric("llmgw_cost_usd_total", team="ops", model="cloud-large") == pytest.approx(
        cost
    )


async def test_pii_never_reaches_cloud(env: Env) -> None:
    r = await env.chat(f"Step by step: check loan for IIN {IIN}", model="cloud-large")
    assert r.status_code == 200
    assert r.headers["x-llmgw-model"] == "local-small"
    assert r.headers["x-llmgw-route"] == "explicit+pii"
    assert r.headers["x-llmgw-cache"] == "bypass"
    assert env.stats(env.cloud).chat == 0
    assert env.metric("llmgw_pii_detections_total", kind="iin") == 1


async def test_pii_fails_closed_when_onprem_down(env: Env) -> None:
    env.fake(env.onprem).down = True
    r = await env.chat(f"client {IIN} balance?")
    assert r.status_code == 502 and r.json()["error"]["code"] == "upstream_error"
    assert env.stats(env.cloud).chat == 0


async def test_fallback_and_circuit_breaker(env: Env) -> None:
    env.fake(env.onprem).down = True
    r = await env.chat("hello there")
    assert r.status_code == 200
    assert r.headers["x-llmgw-model"] == "cloud-small"
    assert r.headers["x-llmgw-fallbacks"] == "1"
    # 2 attempts on onprem opened its breaker (threshold 2): next call skips it
    r = await env.chat("hello there")
    assert r.headers["x-llmgw-model"] == "cloud-small"
    assert r.headers["x-llmgw-cache"] == "miss"  # fallback answers aren't cached
    assert env.stats(env.onprem).chat == 2
    assert env.metric("llmgw_circuit_state", backend="onprem") == 2
    assert (
        env.metric("llmgw_fallbacks_total", from_model="local-small", to_model="cloud-small") == 2
    )


async def test_cache_bypass_rules(env: Env) -> None:
    r = await env.chat("hi", temperature=0.9)
    assert r.headers["x-llmgw-cache"] == "bypass"
    await env.chat("hi again")
    r = await env.chat("hi again", headers={"Cache-Control": "no-cache"})
    assert r.headers["x-llmgw-cache"] == "bypass"


# --- streaming ---------------------------------------------------------------------


async def test_stream_then_cached_replay(env: Env) -> None:
    opts = {"stream": True, "stream_options": {"include_usage": True}}
    r = await env.chat("Name three rivers", **opts)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-llmgw-model"] == "local-small"
    ev = sse_events(r.text)
    assert ev[-1] == "[DONE]"
    assert ev[-2]["usage"]["completion_tokens"] == 8 and ev[-2]["choices"] == []
    assert {e["model"] for e in ev[:-1]} == {"local-small"}
    text = sse_text(ev)
    assert text.startswith("[onprem/fake-small]")

    r2 = await env.chat("Name three rivers", **opts)
    assert r2.headers["x-llmgw-cache"] == "exact"
    ev2 = sse_events(r2.text)
    assert sse_text(ev2) == text and ev2[-2]["usage"]["completion_tokens"] == 8
    assert env.stats(env.onprem).stream == 1
    # same answer for a non-streaming client
    r3 = await env.chat("Name three rivers")
    assert r3.json()["choices"][0]["message"]["content"] == text


async def test_stream_without_usage_and_with_fallback(env: Env) -> None:
    env.fake(env.onprem).down = True
    r = await env.chat("Name three lakes", stream=True)
    assert r.headers["x-llmgw-model"] == "cloud-small"
    ev = sse_events(r.text)
    assert all("usage" not in e for e in ev[:-1])
    assert sse_text(ev).startswith("[cloud/fake-small]")
    usage = (await env.client.get("/v1/usage", headers={"x-api-key": "sk-ops"})).json()
    assert usage["completion_tokens"] == 8  # billed from upstream usage even if client didn't ask


class HalfStream:
    """Sends one chunk then dies, like a dropped connection mid-answer."""

    name = "onprem"

    async def chat(self, req: Any) -> Any:
        raise UpstreamError("onprem", "nope")

    async def chat_stream(self, req: Any) -> AsyncIterator[ChatCompletionChunk]:
        yield ChatCompletionChunk(
            id="c1", model=req.model, choices=[ChunkChoice(delta=Delta(content="partial answer"))]
        )
        raise UpstreamError("onprem", "connection reset")

    async def embeddings(self, req: Any) -> Any:
        raise UpstreamError("onprem", "nope")

    async def aclose(self) -> None:
        pass


async def test_stream_breaks_midway(cfg: GatewayConfig) -> None:
    e, redis = await _env(cfg, {"onprem": HalfStream()})
    try:
        r = await e.chat("Name three seas", stream=True)
        ev = sse_events(r.text)
        assert sse_text(ev) == "partial answer"
        assert ev[-2]["error"]["code"] == "upstream_error" and ev[-1] == "[DONE]"
        assert e.metric("llmgw_upstream_errors_total", backend="onprem", kind="transport") == 1
        usage = (await e.client.get("/v1/usage", headers={"x-api-key": "sk-ops"})).json()
        assert usage["completion_tokens"] > 0  # partial output is estimated and billed
        r = await e.chat("Name three seas", stream=True)
        assert r.headers["x-llmgw-cache"] == "miss"  # broken answers aren't cached
    finally:
        await e.client.aclose()
        await e.gw.aclose()
        await redis.aclose()


# --- limits ------------------------------------------------------------------------


async def test_rate_limit(env: Env) -> None:
    codes = [(await env.chat(f"q{i}", key="sk-product")).status_code for i in range(2)]
    assert codes == [200, 200]
    r = await env.chat("q3", key="sk-product")
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limit_exceeded"
    assert int(r.headers["retry-after"]) >= 1
    assert env.metric("llmgw_rate_limited_total", team="product", reason="rate") == 1


async def test_daily_budget(env: Env) -> None:
    rec = UsageRecord("product", "k", "cloud-small", "cloud", 600, 400, 0.0)
    await env.gw.accountant.record(rec)
    r = await env.chat("hi", key="sk-product")
    assert r.status_code == 429 and r.json()["error"]["code"] == "insufficient_quota"
    assert env.metric("llmgw_team_tokens_today", team="product") == 1000


async def test_redis_down_fails_open(cfg: GatewayConfig) -> None:
    server = FakeServer()
    server.connected = False
    e, _ = await _env(cfg, redis=aioredis.FakeRedis(server=server))
    try:
        r = await e.chat("hello")
        assert r.status_code == 200 and r.headers["x-llmgw-cache"] == "miss"
        assert e.metric("llmgw_dependency_errors_total", dep="redis", op="ratelimit") == 1
        assert (await e.client.get("/healthz")).json()["redis"] is False
    finally:
        await e.client.aclose()
        await e.gw.aclose()


# --- embeddings / metrics -----------------------------------------------------------


async def test_embeddings(env: Env) -> None:
    h = {"Authorization": "Bearer sk-ops"}
    body = {"model": "local-embed", "input": ["первый текст", "second text"]}
    r = await env.client.post("/v1/embeddings", json=body, headers=h)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["model"] == "local-embed" and len(data["data"]) == 2
    assert len(data["data"][0]["embedding"]) == 32

    body = {"model": "cloud-embed", "input": f"IIN {IIN}"}
    r = await env.client.post("/v1/embeddings", json=body, headers=h)
    assert r.status_code == 403 and r.json()["error"]["code"] == "sensitive_data_external"
    body = {"model": "cloud-embed", "input": "plain text"}
    assert (await env.client.post("/v1/embeddings", json=body, headers=h)).status_code == 200
    body = {"model": "auto", "input": "x"}
    assert (await env.client.post("/v1/embeddings", json=body, headers=h)).status_code == 404


async def test_metrics_and_health(env: Env) -> None:
    await env.chat("hello")
    text = (await env.client.get("/metrics")).text
    for name in (
        "llmgw_requests_total",
        "llmgw_request_duration_seconds_bucket",
        "llmgw_route_decisions_total",
        "llmgw_tokens_total",
        "llmgw_upstream_duration_seconds_bucket",
    ):
        assert name in text
    assert (await env.client.get("/healthz")).json() == {
        "status": "ok",
        "redis": True,
        "version": "0.1.0",
    }


async def test_client_disconnect_settles_in_background(env: Env) -> None:
    ctx = env.gw.authenticate("sk-ops")
    msgs = [ChatMessage(role="user", content="Name three mountains")]
    req = ChatCompletionRequest(model="auto", stream=True, messages=msgs)
    res = await env.gw.chat_stream(req, ctx)
    events: Any = res.events
    first, second = await anext(events), await anext(events)  # role chunk, then some text
    assert "assistant" in first and "content" in second
    await events.aclose()  # what the server does when the client hangs up
    await env.gw.drain()
    usage = await env.gw.accountant.usage_today("ops")
    assert usage["requests"] == 1 and usage["completion_tokens"] > 0
    assert (await env.gw.chat_stream(req, ctx)).cache == "miss"  # partial answer not cached
