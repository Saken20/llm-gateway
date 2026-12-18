"""FastAPI app + composition root. Everything is built in create_app() so tests and
evals can swap in fakes (upstreams, redis, embedder) without patching."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from llmgw import __version__
from llmgw.cache import RedisCache
from llmgw.config import HASHED_EMBEDDER, GatewayConfig, Settings, load_config
from llmgw.embeddings import HashedEmbedder, UpstreamEmbedder
from llmgw.errors import GatewayError
from llmgw.gateway import Gateway
from llmgw.limits import RedisAccountant, RedisRateLimiter
from llmgw.logs import get_logger, request_id_var
from llmgw.metrics import Metrics
from llmgw.pii import RegexPIIFilter
from llmgw.protocols import Embedder, RequestContext, RouteDecision, Upstream
from llmgw.resilience import Breakers, FallbackRunner
from llmgw.router import RuleRouter
from llmgw.types import ChatCompletionRequest, EmbeddingRequest, ModelList, new_id
from llmgw.upstream import OpenAICompatUpstream

log = get_logger("llmgw.http")


class RequestIdMiddleware:
    """x-request-id in/out, contextvar for logs, one access line per request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        rid = headers.get(b"x-request-id", b"").decode()[:64] or new_id("req")
        token = request_id_var.set(rid)
        status = 500
        t0 = time.perf_counter()

        async def send_wrapper(msg: Message) -> None:
            nonlocal status
            if msg["type"] == "http.response.start":
                status = msg["status"]
                msg["headers"] = [*msg.get("headers", []), (b"x-request-id", rid.encode())]
            await send(msg)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            if scope["path"] not in ("/metrics", "/healthz"):
                log.info(
                    "request",
                    extra={
                        "method": scope["method"],
                        "path": scope["path"],
                        "status": status,
                        "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                    },
                )
            request_id_var.reset(token)


def _make_redis(settings: Settings) -> Redis:
    if settings.use_fakeredis:
        from fakeredis import aioredis  # dev extra; local runs without docker

        return aioredis.FakeRedis()
    return Redis.from_url(settings.redis_url)


def _make_embedder(config: GatewayConfig, ups: Mapping[str, Upstream]) -> Embedder:
    name = config.cache.embedding_model
    m = config.model(name) if name and name != HASHED_EMBEDDER else None
    if m is None:
        return HashedEmbedder()
    return UpstreamEmbedder(ups[m.backend], m.upstream_model)


def _route_headers(
    model: str, decision: RouteDecision, cache: str, fallbacks: int
) -> dict[str, str]:
    return {
        "x-llmgw-model": model,
        "x-llmgw-route": decision.reason,
        "x-llmgw-cache": cache,
        "x-llmgw-fallbacks": str(fallbacks),
    }


def _api_key(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip() or None
    return request.headers.get("x-api-key")


def create_app(
    settings: Settings | None = None,
    *,
    config: GatewayConfig | None = None,
    upstreams: Mapping[str, Upstream] | None = None,
    redis: Redis | None = None,
    embedder: Embedder | None = None,
    metrics: Metrics | None = None,
) -> FastAPI:
    settings = settings or Settings()
    config = config or load_config(settings.config_path)
    metrics = metrics or Metrics()
    redis = redis if redis is not None else _make_redis(settings)
    ups: dict[str, Upstream] = dict(upstreams or {})
    for b in config.backends:
        ups.setdefault(b.name, OpenAICompatUpstream.from_config(b))

    cache = None
    if config.cache.enabled:
        emb = embedder or _make_embedder(config, ups)
        cache = RedisCache(redis, config.cache, emb, metrics)
    runner = FallbackRunner(
        config.routing.retry, Breakers(config.routing.breaker, metrics=metrics), metrics
    )
    gw = Gateway(
        config,
        ups,
        RuleRouter(config),
        RegexPIIFilter(config.routing.sensitive_terms or None),
        cache,
        RedisRateLimiter(redis),
        RedisAccountant(redis),
        metrics,
        runner,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        log.info(
            "gateway up",
            extra={"backends": [b.name for b in config.backends], "version": __version__},
        )
        yield
        await gw.aclose()
        await redis.aclose()

    app = FastAPI(title="llmgw", version=__version__, lifespan=lifespan)
    app.add_middleware(RequestIdMiddleware)
    app.state.gateway = gw
    app.state.metrics = metrics
    app.state.redis = redis

    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(exc.body().model_dump(), exc.status, headers=exc.headers)

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
        # bad JSON, 404 route, 405... same error shape as everything else
        kind = "server_error" if exc.status_code >= 500 else "invalid_request_error"
        err = GatewayError(exc.status_code, str(exc.detail), kind)
        return JSONResponse(err.body().model_dump(), exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        msg = "; ".join(
            f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}" for e in exc.errors()
        )
        err = GatewayError(400, msg[:500] or "invalid request")
        return JSONResponse(err.body().model_dump(), 400)

    async def context(request: Request) -> RequestContext:
        ctx = gw.authenticate(_api_key(request))
        await gw.admit(ctx)
        return ctx

    def count(endpoint: str, team: str, model: str, status: int) -> None:
        metrics.requests.labels(endpoint, team, model, str(status)).inc()

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(body: ChatCompletionRequest, request: Request) -> Response:
        team = "-"
        try:
            ctx = await context(request)
            team = ctx.team.name
            use_cache = "no-cache" not in request.headers.get("cache-control", "").lower()
            if body.stream:
                s = await gw.chat_stream(body, ctx, use_cache)
                count("chat", team, s.model, 200)
                headers = _route_headers(s.model, s.decision, s.cache, s.fallbacks)
                headers |= {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
                return StreamingResponse(s.events, media_type="text/event-stream", headers=headers)
            r = await gw.chat(body, ctx, use_cache)
            count("chat", team, r.model, 200)
            headers = _route_headers(r.model, r.decision, r.cache, r.fallbacks)
            headers["x-llmgw-cost-usd"] = f"{r.cost_usd:.8f}"
            return JSONResponse(
                r.response.model_dump(mode="json", exclude_none=True), headers=headers
            )
        except GatewayError as e:
            count("chat", team, gw.model_label(body.model), e.status)
            raise

    @app.post("/v1/embeddings")
    async def embeddings(body: EmbeddingRequest, request: Request) -> dict[str, Any]:
        team = "-"
        try:
            ctx = await context(request)
            team = ctx.team.name
            resp = await gw.embeddings(body, ctx)
        except GatewayError as e:
            count("embeddings", team, gw.model_label(body.model), e.status)
            raise
        count("embeddings", team, resp.model, 200)
        return resp.model_dump(mode="json")

    @app.get("/v1/models")
    async def models(request: Request) -> ModelList:
        ctx = gw.authenticate(_api_key(request))
        return gw.list_models(ctx.team)

    @app.get("/v1/usage")
    async def usage(request: Request) -> dict[str, Any]:
        """Today's counters for the caller's team (UTC day)."""
        ctx = gw.authenticate(_api_key(request))
        acc = gw.accountant
        return {
            "team": ctx.team.name,
            "day": acc.day(),
            "daily_token_budget": ctx.team.daily_token_budget,
            **await acc.usage_today(ctx.team.name),
        }

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        try:
            redis_ok = bool(await redis.ping())
        except Exception:
            redis_ok = False
        return {"status": "ok", "redis": redis_ok, "version": __version__}

    return app
