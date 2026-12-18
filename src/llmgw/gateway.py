"""Request pipeline: auth -> limits -> PII scan -> route -> cache -> upstream with
fallback -> accounting. HTTP lives in app.py; this file knows nothing about FastAPI."""

from __future__ import annotations

import asyncio
import hashlib
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel

from llmgw.config import GatewayConfig, ModelConfig, TeamConfig
from llmgw.errors import GatewayError
from llmgw.limits import RedisAccountant
from llmgw.logs import get_logger, request_id_var
from llmgw.metrics import Metrics
from llmgw.protocols import (
    Cache,
    CacheHit,
    PIIFilter,
    PIIResult,
    RateLimiter,
    RequestContext,
    RouteDecision,
    Router,
    Upstream,
    UsageRecord,
)
from llmgw.resilience import AllUpstreamsFailed, FallbackRunner, error_kind
from llmgw.types import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChunkChoice,
    Delta,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelCard,
    ModelList,
    Usage,
    new_id,
    now_ts,
)
from llmgw.upstream import UpstreamError, UpstreamTimeout

T = TypeVar("T")
log = get_logger(__name__)

DONE = "data: [DONE]\n\n"


def sse(obj: BaseModel) -> str:
    return f"data: {obj.model_dump_json(exclude_none=True)}\n\n"


def estimate_tokens(text: str) -> int:
    # only when an upstream sends no usage; ~4 chars/token is rough, worse for kk/ru
    return max(1, len(text) // 4) if text else 0


@dataclass(slots=True)
class Prepared:
    req: ChatCompletionRequest
    masked: ChatCompletionRequest
    pii: PIIResult
    decision: RouteDecision
    scope: str
    cache: str  # off | bypass | miss | exact | semantic
    hit: CacheHit | None
    t0: float


@dataclass(frozen=True, slots=True)
class ChatResult:
    response: ChatCompletionResponse
    model: str
    decision: RouteDecision
    cache: str
    fallbacks: int
    cost_usd: float


@dataclass(frozen=True, slots=True)
class StreamResult:
    events: AsyncIterator[str]
    model: str
    decision: RouteDecision
    cache: str
    fallbacks: int


@dataclass(slots=True)
class _StreamAcc:
    parts: list[str] = field(default_factory=list)
    finish: str | None = None
    usage: Usage | None = None

    def add(self, ch: ChatCompletionChunk) -> None:
        if ch.usage:
            self.usage = ch.usage
        for c in ch.choices:
            if c.delta.content:
                self.parts.append(c.delta.content)
            if c.finish_reason:
                self.finish = c.finish_reason

    @property
    def text(self) -> str:
        return "".join(self.parts)


class Gateway:
    def __init__(
        self,
        config: GatewayConfig,
        upstreams: Mapping[str, Upstream],
        router: Router,
        pii: PIIFilter,
        cache: Cache | None,
        limiter: RateLimiter,
        accountant: RedisAccountant,
        metrics: Metrics,
        runner: FallbackRunner,
    ) -> None:
        self.config = config
        self._ups = dict(upstreams)
        self._router = router
        self._pii = pii
        self._cache = cache if config.cache.enabled else None
        self._limiter = limiter
        self.accountant = accountant
        self._metrics = metrics
        self.runner = runner
        self._tasks: set[asyncio.Task[None]] = set()
        r = config.routing
        self._aliases = [r.auto_model, *r.tiers]

    # --- auth / limits ----------------------------------------------------

    def authenticate(self, key: str | None) -> RequestContext:
        team = self.config.team_for_key(key) if key else None
        if team is None or key is None:
            raise GatewayError(401, "invalid or missing API key", code="invalid_api_key")
        rid = request_id_var.get() or new_id("req")
        return RequestContext(team, rid, hashlib.sha256(key.encode()).hexdigest()[:12])

    async def admit(self, ctx: RequestContext) -> None:
        """Rate limits (key, then team) and the daily token budget. Redis down = fail open."""
        team = ctx.team
        buckets = [(f"team:{team.name}", team.rate_limit)]
        if team.key_rate_limit:
            buckets.insert(0, (f"key:{ctx.api_key_id}", team.key_rate_limit))
        for key, rl in buckets:
            try:
                res = await self._limiter.acquire(key, rl.requests_per_s, rl.burst)
            except Exception as e:
                self._dep_error("ratelimit", e)
                continue
            if not res.allowed:
                self._metrics.rate_limited.labels(team.name, "rate").inc()
                raise GatewayError(
                    429,
                    f"rate limit exceeded for {key.split(':')[0]}",
                    "requests",
                    "rate_limit_exceeded",
                    {"Retry-After": str(max(1, math.ceil(res.retry_after_s)))},
                )
        try:
            used = await self.accountant.tokens_used_today(team.name)
        except Exception as e:
            self._dep_error("budget", e)
            return
        self._metrics.team_tokens_today.labels(team.name).set(used)
        # soft limit: the request that crosses the line still finishes
        if team.daily_token_budget is not None and used >= team.daily_token_budget:
            self._metrics.rate_limited.labels(team.name, "budget").inc()
            raise GatewayError(
                429,
                f"daily token budget exhausted ({used}/{team.daily_token_budget})",
                "insufficient_quota",
                "insufficient_quota",
                {"Retry-After": str(self.accountant.seconds_to_midnight())},
            )

    # --- models -----------------------------------------------------------

    def _usable(self, m: ModelConfig, team: TeamConfig) -> bool:
        allowed = team.allowed_models is None or m.name in team.allowed_models
        return allowed and (team.allow_external or self.config.is_onprem(m))

    def list_models(self, team: TeamConfig) -> ModelList:
        cards = [ModelCard(id=a) for a in self._aliases]
        cards += [
            ModelCard(id=m.name, owned_by=m.backend)
            for m in self.config.models
            if self._usable(m, team)
        ]
        return ModelList(data=cards)

    def model_label(self, name: str) -> str:
        # client-sent names go into metric labels only if we know them (cardinality)
        return name if name in self._aliases or self.config.model(name) else "unknown"

    def _check_model(self, name: str, team: TeamConfig, kind: str) -> ModelConfig | None:
        if kind == "chat" and name in self._aliases:
            return None
        m = self.config.model(name)
        if m is None or m.kind != kind:
            raise GatewayError(404, f"model '{name}' not found", code="model_not_found")
        if team.allowed_models is not None and name not in team.allowed_models:
            raise GatewayError(
                403, f"model '{name}' not allowed for team", code="model_not_allowed"
            )
        return m

    # --- chat -------------------------------------------------------------

    async def _prepare(
        self, req: ChatCompletionRequest, ctx: RequestContext, use_cache: bool
    ) -> Prepared:
        t0 = time.perf_counter()
        self._check_model(req.model, ctx.team, "chat")
        masked, pii = self._pii.mask_request(req)
        for m in pii.matches:
            self._metrics.pii.labels(m.kind).inc()
        decision = self._router.route(req, ctx, pii)
        self._metrics.routes.labels(decision.reason, decision.tier or "-").inc()
        log.info(
            "route",
            extra={
                "team": ctx.team.name,
                "model": req.model,
                "reason": decision.reason,
                "chain": [m.name for m in decision.chain],
                "pii": sorted(pii.kinds),  # kinds only, never the values
            },
        )
        scope = f"{ctx.team.name}:{req.model}:{decision.tier or '-'}"
        hit = None
        if self._cache is None:
            state = "off"
        elif not use_cache or pii.has_pii or not self._cacheable(req):
            # PII: two prompts differing only in an IIN embed almost the same -> leak
            state = "bypass"
        else:
            hit = await self._cache.lookup(scope, req)
            state = hit.layer if hit else "miss"
        if state != "off":
            self._metrics.cache.labels(state).inc()
        return Prepared(req, masked, pii, decision, scope, state, hit, t0)

    def _cacheable(self, req: ChatCompletionRequest) -> bool:
        t = req.temperature
        return t is None or t <= self.config.cache.max_temperature

    def _upstream_req(self, prep: Prepared, m: ModelConfig) -> ChatCompletionRequest:
        external = not self.config.is_onprem(m)
        if external and prep.decision.sensitive and not prep.decision.mask_for_external:
            # router never builds such a chain; refuse instead of leaking if it ever does
            raise UpstreamError(m.backend, "sensitive request to external model", retryable=False)
        base = prep.masked if external else prep.req
        return base.model_copy(update={"model": m.upstream_model, "stream": False})

    async def _run(
        self, decision: RouteDecision, op: Callable[[ModelConfig], Awaitable[T]]
    ) -> tuple[T, ModelConfig, int]:
        if not decision.chain:
            raise GatewayError(503, "no model allowed for this request", "server_error", "no_route")
        try:
            return await self.runner.run(decision.chain, op)
        except AllUpstreamsFailed as e:
            last = e.last
            if last is None:
                status, code = 503, "upstream_unavailable"
            elif isinstance(last, UpstreamTimeout):
                status, code = 504, "upstream_timeout"
            elif last.status in (400, 422):
                status, code = 400, "upstream_rejected"
            else:
                status, code = 502, "upstream_error"
            kind = "server_error" if status >= 500 else "invalid_request_error"
            raise GatewayError(status, f"all upstreams failed: {e}"[:500], kind, code) from e

    def _from_cache(self, hit: CacheHit) -> ChatCompletionResponse:
        return hit.response.model_copy(update={"id": new_id(), "created": now_ts()})

    async def _account_hit(self, ctx: RequestContext, resp: ChatCompletionResponse) -> None:
        m = self.config.model(resp.model)
        u = resp.usage or Usage()
        saved = m.price.cost(u.prompt_tokens, u.completion_tokens) if m else 0.0
        await self._account(ctx, resp.model, "cache", u, saved, cached=True)

    async def _account(
        self,
        ctx: RequestContext,
        model: str,
        backend: str,
        usage: Usage,
        cost: float,
        cached: bool = False,
        estimated: bool = False,
    ) -> None:
        team = ctx.team.name
        if cached:
            self._metrics.cache_saved_usd.labels(team).inc(cost)
            self._metrics.cache_saved_tokens.labels(team).inc(usage.total_tokens)
        else:
            self._metrics.tokens.labels(team, model, "prompt").inc(usage.prompt_tokens)
            self._metrics.tokens.labels(team, model, "completion").inc(usage.completion_tokens)
            self._metrics.cost.labels(team, model).inc(cost)
        rec = UsageRecord(
            team,
            ctx.api_key_id,
            model,
            backend,
            usage.prompt_tokens,
            usage.completion_tokens,
            cost,
            cached,
            {"usage": "estimated"} if estimated else {},
        )
        try:
            await self.accountant.record(rec)
        except Exception as e:
            self._dep_error("accounting", e)

    async def chat(
        self, req: ChatCompletionRequest, ctx: RequestContext, use_cache: bool = True
    ) -> ChatResult:
        prep = await self._prepare(req, ctx, use_cache)
        if prep.hit:
            resp = self._from_cache(prep.hit)
            await self._account_hit(ctx, resp)
            self._observe(prep)
            return ChatResult(resp, resp.model, prep.decision, prep.cache, 0, 0.0)

        async def call(m: ModelConfig) -> ChatCompletionResponse:
            return await self._ups[m.backend].chat(self._upstream_req(prep, m))

        resp, model, idx = await self._run(prep.decision, call)
        resp = resp.model_copy(update={"model": model.name})
        usage, estimated = resp.usage, False
        if usage is None or not usage.total_tokens:
            usage = Usage.of(estimate_tokens(req.prompt_text()), estimate_tokens(resp.text()))
            estimated = True
        cost = model.price.cost(usage.prompt_tokens, usage.completion_tokens)
        await self._account(ctx, model.name, model.backend, usage, cost, estimated=estimated)
        finish = resp.choices[0].finish_reason if resp.choices else None
        # fallback answers are degraded, don't pin them in the cache
        if self._cache and prep.cache == "miss" and idx == 0 and finish in ("stop", "length"):
            await self._cache.store(prep.scope, req, resp)
        self._observe(prep)
        return ChatResult(resp, model.name, prep.decision, prep.cache, idx, cost)

    def _observe(self, prep: Prepared) -> None:
        self._metrics.latency.labels("chat", prep.cache).observe(time.perf_counter() - prep.t0)

    async def chat_stream(
        self, req: ChatCompletionRequest, ctx: RequestContext, use_cache: bool = True
    ) -> StreamResult:
        """Fallback works until the first chunk; after that a failure ends the stream."""
        prep = await self._prepare(req, ctx, use_cache)
        want_usage = bool(req.stream_options and req.stream_options.include_usage)
        if prep.hit:
            resp = self._from_cache(prep.hit)
            await self._account_hit(ctx, resp)
            self._observe(prep)
            return StreamResult(replay(resp, want_usage), resp.model, prep.decision, prep.cache, 0)

        async def start(
            m: ModelConfig,
        ) -> tuple[ChatCompletionChunk, AsyncIterator[ChatCompletionChunk]]:
            it = self._ups[m.backend].chat_stream(self._upstream_req(prep, m))
            try:
                first = await anext(it)
            except StopAsyncIteration:
                raise UpstreamError(m.backend, "empty stream") from None
            return first, it

        (first, it), model, idx = await self._run(prep.decision, start)
        self._metrics.ttft.labels(model.name).observe(time.perf_counter() - prep.t0)
        events = self._relay(prep, ctx, model, idx, first, it, want_usage)
        return StreamResult(events, model.name, prep.decision, prep.cache, idx)

    async def _relay(
        self,
        prep: Prepared,
        ctx: RequestContext,
        model: ModelConfig,
        idx: int,
        first: ChatCompletionChunk,
        it: AsyncIterator[ChatCompletionChunk],
        want_usage: bool,
    ) -> AsyncIterator[str]:
        acc = _StreamAcc()
        err: UpstreamError | None = None
        try:
            chunk: ChatCompletionChunk | None = first
            while chunk is not None:
                acc.add(chunk)
                # we always ask upstream for usage; pass it on only if the client asked
                if chunk.choices or (want_usage and chunk.usage):
                    upd: dict[str, Any] = {"model": model.name}
                    if not want_usage:
                        upd["usage"] = None
                    yield sse(chunk.model_copy(update=upd))
                chunk = await anext(it, None)
        except UpstreamError as e:
            err = e
        except BaseException:
            # client went away: this task is being cancelled, settle in the background
            self._spawn(self._settle(prep, ctx, model, idx, acc, it, ok=False))
            raise
        if err is not None:
            self.runner.breakers.get(model.backend).failure()
            self._metrics.upstream_errors.labels(model.backend, error_kind(err)).inc()
            log.warning("stream broke", extra={"model": model.name, "error": str(err)})
        await self._settle(prep, ctx, model, idx, acc, it, ok=err is None)
        if err is not None:
            body = GatewayError(
                502, f"upstream stream failed: {err}", "server_error", "upstream_error"
            )
            yield sse(body.body())
        yield DONE

    async def _settle(
        self,
        prep: Prepared,
        ctx: RequestContext,
        model: ModelConfig,
        idx: int,
        acc: _StreamAcc,
        it: AsyncIterator[ChatCompletionChunk],
        ok: bool,
    ) -> None:
        aclose = getattr(it, "aclose", None)
        if aclose is not None:
            with suppress(Exception):  # already broken, nothing left to clean up
                await aclose()
        usage, estimated = acc.usage, False
        if usage is None or not usage.total_tokens:
            usage = Usage.of(estimate_tokens(prep.req.prompt_text()), estimate_tokens(acc.text))
            estimated = True
        cost = model.price.cost(usage.prompt_tokens, usage.completion_tokens)
        await self._account(ctx, model.name, model.backend, usage, cost, estimated=estimated)
        cacheable = ok and idx == 0 and prep.cache == "miss" and acc.finish in ("stop", "length")
        if self._cache and cacheable and acc.text:
            resp = ChatCompletionResponse(
                model=model.name,
                choices=[
                    Choice(
                        message=ChatMessage(role="assistant", content=acc.text),
                        finish_reason=acc.finish,
                    )
                ],
                usage=usage,
            )
            await self._cache.store(prep.scope, prep.req, resp)
        self._observe(prep)

    # --- embeddings -------------------------------------------------------

    async def embeddings(self, req: EmbeddingRequest, ctx: RequestContext) -> EmbeddingResponse:
        t0 = time.perf_counter()
        model = self._check_model(req.model, ctx.team, "embedding")
        assert model is not None
        texts = req.inputs()
        sensitive = False
        for t in texts:
            for m in self._pii.scan(t).matches:
                self._metrics.pii.labels(m.kind).inc()
                sensitive = True
        external = not self.config.is_onprem(model)
        if external and (sensitive or not ctx.team.allow_external):
            # vector spaces differ between models, so rerouting isn't an option
            raise GatewayError(
                403,
                "input contains personal/sensitive data; use an on-prem embedding model",
                code="sensitive_data_external",
            )
        upreq = req.model_copy(update={"model": model.upstream_model})
        decision = RouteDecision((model,), "embedding", None, sensitive)

        async def call(m: ModelConfig) -> EmbeddingResponse:
            return await self._ups[m.backend].embeddings(upreq)

        resp, _, _ = await self._run(decision, call)
        resp = resp.model_copy(update={"model": model.name})
        usage, estimated = resp.usage, False
        if not usage.total_tokens:
            usage = Usage.of(sum(estimate_tokens(t) for t in texts), 0)
            estimated = True
        cost = model.price.cost(usage.prompt_tokens, 0)
        await self._account(ctx, model.name, model.backend, usage, cost, estimated=estimated)
        self._metrics.latency.labels("embeddings", "off").observe(time.perf_counter() - t0)
        return resp

    # --- misc -------------------------------------------------------------

    def _dep_error(self, op: str, e: Exception) -> None:
        log.warning("%s failed, continuing", op, extra={"error": repr(e)})
        self._metrics.dependency_errors.labels("redis", op).inc()

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        """Wait for background settles (client disconnects). Tests and shutdown use it."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def aclose(self) -> None:
        await self.drain()
        for up in self._ups.values():
            await up.aclose()


async def replay(resp: ChatCompletionResponse, want_usage: bool) -> AsyncIterator[str]:
    """A cached answer as an SSE stream: role, the whole text in one delta, finish, usage."""
    cid, model = resp.id, resp.model
    finish = resp.choices[0].finish_reason if resp.choices else "stop"
    yield sse(
        ChatCompletionChunk(
            id=cid, model=model, choices=[ChunkChoice(delta=Delta(role="assistant"))]
        )
    )
    if text := resp.text():
        yield sse(
            ChatCompletionChunk(
                id=cid, model=model, choices=[ChunkChoice(delta=Delta(content=text))]
            )
        )
    yield sse(ChatCompletionChunk(id=cid, model=model, choices=[ChunkChoice(finish_reason=finish)]))
    if want_usage and resp.usage:
        yield sse(ChatCompletionChunk(id=cid, model=model, usage=resp.usage))
    yield DONE
