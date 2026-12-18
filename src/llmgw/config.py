"""Settings from env + gateway config from YAML (backends, models, routing, teams, prices)."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLMGW_", env_file=".env", extra="ignore")

    config_path: Path = Path("config/gateway.yaml")
    redis_url: str = "redis://localhost:6379/0"
    use_fakeredis: bool = False
    log_level: str = "INFO"
    log_json: bool = True
    host: str = "0.0.0.0"
    port: int = 8080


class BackendKind(StrEnum):
    ONPREM = "onprem"
    EXTERNAL = "external"


class BackendConfig(BaseModel):
    name: str
    kind: BackendKind
    base_url: str
    api_key_env: str | None = None
    timeout_s: float = 60.0
    connect_timeout_s: float = 5.0

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None


class Price(BaseModel):
    """USD per 1M tokens."""

    input_per_1m: float = Field(default=0.0, ge=0)
    output_per_1m: float = Field(default=0.0, ge=0)

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_per_1m + completion_tokens * self.output_per_1m) / 1e6


class ModelConfig(BaseModel):
    name: str  # what clients send in "model"
    backend: str
    upstream_model: str
    kind: Literal["chat", "embedding"] = "chat"
    tier: Literal["small", "large"] | None = None
    price: Price = Field(default_factory=Price)


class RetryConfig(BaseModel):
    max_attempts: int = Field(default=2, ge=1)
    backoff_s: float = Field(default=0.2, ge=0)


class BreakerConfig(BaseModel):
    failure_threshold: int = Field(default=3, ge=1)
    reset_timeout_s: float = Field(default=30.0, gt=0)


class RoutingConfig(BaseModel):
    auto_model: str = "auto"
    # tier -> ordered fallback chain of model names
    tiers: dict[str, list[str]] = Field(default_factory=dict)
    simple_max_chars: int = 600
    simple_max_messages: int = 4
    complex_markers: list[str] = Field(default_factory=list)
    sensitive_terms: list[str] = Field(default_factory=list)  # empty -> built-in kk/ru/en list
    # off = PII never leaves on-prem. on = if all on-prem models fail, maskable PII
    # (IIN/phone/email/card) may go to external models as placeholders
    pii_external_fallback: bool = False
    retry: RetryConfig = Field(default_factory=RetryConfig)
    breaker: BreakerConfig = Field(default_factory=BreakerConfig)


class CacheConfig(BaseModel):
    enabled: bool = True
    exact_ttl_s: int = 3600
    semantic_enabled: bool = True
    semantic_threshold: float = Field(default=0.92, gt=0, le=1)
    semantic_ttl_s: int = 3600
    max_entries_per_scope: int = 1000
    # logical embedding model for the semantic layer; None or "hashed" -> offline hashed embedder
    embedding_model: str | None = None
    # long prompts (pasted docs) look alike in embedding space but need different answers
    semantic_max_chars: int = 2000
    # skip caching when temperature is above this (sampling answers aren't reusable)
    max_temperature: float = 0.3


class RateLimitConfig(BaseModel):
    requests_per_s: float = Field(default=5.0, gt=0)
    burst: int = Field(default=10, ge=1)


class TeamConfig(BaseModel):
    name: str
    # plain demo keys or "sha256:<hex>"
    api_keys: list[str] = Field(min_length=1)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    key_rate_limit: RateLimitConfig | None = None  # extra bucket per API key
    daily_token_budget: int | None = Field(default=None, ge=1)
    allow_external: bool = True
    allowed_models: list[str] | None = None


HASHED_EMBEDDER = "hashed"


def _key_digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class GatewayConfig(BaseModel):
    backends: list[BackendConfig]
    models: list[ModelConfig]
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    teams: list[TeamConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_refs(self) -> GatewayConfig:
        backends = {b.name for b in self.backends}
        if len(backends) != len(self.backends):
            raise ValueError("duplicate backend names")
        names = {m.name for m in self.models}
        if len(names) != len(self.models):
            raise ValueError("duplicate model names")
        for m in self.models:
            if m.backend not in backends:
                raise ValueError(f"model {m.name}: unknown backend {m.backend}")
        kinds = {m.name: m.kind for m in self.models}
        for tier, chain in self.routing.tiers.items():
            for name in chain:
                if kinds.get(name) != "chat":
                    raise ValueError(f"tier {tier}: unknown chat model {name}")
        emb = self.cache.embedding_model
        if emb and emb != HASHED_EMBEDDER and kinds.get(emb) != "embedding":
            raise ValueError(f"cache.embedding_model is not an embedding model: {emb}")
        seen: set[str] = set()
        for t in self.teams:
            for k in t.api_keys:
                d = _stored_digest(k)
                if d in seen:
                    raise ValueError(f"api key reused across teams ({t.name})")
                seen.add(d)
        return self

    def backend(self, name: str) -> BackendConfig:
        return next(b for b in self.backends if b.name == name)

    def model(self, name: str) -> ModelConfig | None:
        return next((m for m in self.models if m.name == name), None)

    def backend_of(self, model: ModelConfig) -> BackendConfig:
        return self.backend(model.backend)

    def is_onprem(self, model: ModelConfig) -> bool:
        return self.backend_of(model).kind is BackendKind.ONPREM

    def team_for_key(self, key: str) -> TeamConfig | None:
        digest = _key_digest(key)
        found: TeamConfig | None = None
        # walk every key so timing doesn't leak which team matched
        for t in self.teams:
            for k in t.api_keys:
                if hmac.compare_digest(_stored_digest(k), digest):
                    found = t
        return found


def _stored_digest(k: str) -> str:
    return k.removeprefix("sha256:") if k.startswith("sha256:") else _key_digest(k)


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    # ${VAR:-default} so the same yaml works locally and inside compose
    if isinstance(value, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def load_config(path: str | Path) -> GatewayConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return GatewayConfig.model_validate(_expand(raw))
