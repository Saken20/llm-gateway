"""Seams between the gateway pipeline and its pluggable parts."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from llmgw.config import ModelConfig, TeamConfig
from llmgw.types import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    EmbeddingRequest,
    EmbeddingResponse,
)

# --- PII ---------------------------------------------------------------------

PIIKind = Literal["iin", "phone", "email", "card", "sensitive_term"]


@dataclass(frozen=True, slots=True)
class PIIMatch:
    kind: PIIKind
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class PIIResult:
    masked: str
    matches: tuple[PIIMatch, ...] = ()

    @property
    def has_pii(self) -> bool:
        return bool(self.matches)

    @property
    def kinds(self) -> set[PIIKind]:
        return {m.kind for m in self.matches}


@runtime_checkable
class PIIFilter(Protocol):
    def scan(self, text: str) -> PIIResult: ...

    def mask_request(
        self, req: ChatCompletionRequest
    ) -> tuple[ChatCompletionRequest, PIIResult]: ...


# --- upstream ----------------------------------------------------------------


@runtime_checkable
class Upstream(Protocol):
    """One OpenAI-compatible backend. `req.model` is already the upstream model id."""

    name: str

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse: ...

    def chat_stream(self, req: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]: ...

    async def embeddings(self, req: EmbeddingRequest) -> EmbeddingResponse: ...

    async def aclose(self) -> None: ...


# --- routing -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RequestContext:
    team: TeamConfig
    request_id: str
    api_key_id: str  # short hash, never the key itself


@dataclass(frozen=True, slots=True)
class RouteDecision:
    chain: tuple[ModelConfig, ...]  # tried in order
    reason: str  # e.g. "sensitive->onprem", "simple->small", "explicit"
    tier: str | None
    sensitive: bool
    mask_for_external: bool = False


class Router(Protocol):
    def route(
        self, req: ChatCompletionRequest, ctx: RequestContext, pii: PIIResult
    ) -> RouteDecision: ...


# --- cache / embeddings ------------------------------------------------------


class Embedder(Protocol):
    name: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class CacheHit:
    response: ChatCompletionResponse
    layer: Literal["exact", "semantic"]
    similarity: float = 1.0


class Cache(Protocol):
    """Scope = team + logical model, so teams never see each other's answers."""

    async def lookup(self, scope: str, req: ChatCompletionRequest) -> CacheHit | None: ...

    async def store(
        self, scope: str, req: ChatCompletionRequest, resp: ChatCompletionResponse
    ) -> None: ...


# --- limits / accounting -----------------------------------------------------


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    allowed: bool
    remaining: float
    retry_after_s: float = 0.0


class RateLimiter(Protocol):
    async def acquire(
        self, key: str, rate_per_s: float, burst: int, cost: float = 1.0
    ) -> RateLimitResult: ...


@dataclass(frozen=True, slots=True)
class UsageRecord:
    team: str
    api_key_id: str
    model: str
    backend: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    cached: bool = False
    extra: dict[str, str] = field(default_factory=dict)


class Accountant(Protocol):
    async def tokens_used_today(self, team: str) -> int: ...

    async def record(self, rec: UsageRecord) -> None: ...
