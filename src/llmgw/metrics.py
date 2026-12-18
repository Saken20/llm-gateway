"""Prometheus metrics. Own registry per app so tests don't trip over duplicates."""

from __future__ import annotations

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
)

# *_created series double the scrape size and nobody graphs them
disable_created_metrics()  # type: ignore[no-untyped-call]

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        r = self.registry = registry or CollectorRegistry()
        self.requests = Counter(
            "llmgw_requests",
            "Requests by endpoint, team, model and HTTP status",
            ["endpoint", "team", "model", "status"],
            registry=r,
        )
        self.latency = Histogram(
            "llmgw_request_duration_seconds",
            "Gateway latency (streams: until the last chunk)",
            ["endpoint", "cache"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.ttft = Histogram(
            "llmgw_ttft_seconds",
            "Time to first streamed chunk",
            ["model"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.upstream_latency = Histogram(
            "llmgw_upstream_duration_seconds",
            "Successful upstream call latency (streams: until the first chunk)",
            ["backend", "model"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.tokens = Counter(
            "llmgw_tokens", "Upstream tokens", ["team", "model", "kind"], registry=r
        )
        self.cost = Counter(
            "llmgw_cost_usd", "Spend by configured prices", ["team", "model"], registry=r
        )
        self.cache = Counter(
            "llmgw_cache_lookups",
            "Cache outcome: exact|semantic|miss, bypass = not cacheable",
            ["result"],
            registry=r,
        )
        self.cache_saved_usd = Counter(
            "llmgw_cache_saved_usd", "What cache hits would have cost", ["team"], registry=r
        )
        self.cache_saved_tokens = Counter(
            "llmgw_cache_saved_tokens", "Tokens served from cache", ["team"], registry=r
        )
        self.routes = Counter(
            "llmgw_route_decisions", "Router decisions", ["reason", "tier"], registry=r
        )
        self.fallbacks = Counter(
            "llmgw_fallbacks",
            "Requests served by a model other than the first in the chain",
            ["from_model", "to_model"],
            registry=r,
        )
        self.retries = Counter("llmgw_retries", "Upstream retries", ["backend"], registry=r)
        self.upstream_errors = Counter(
            "llmgw_upstream_errors", "Upstream failures", ["backend", "kind"], registry=r
        )
        self.circuit = Gauge(
            "llmgw_circuit_state", "0 closed, 1 half-open, 2 open", ["backend"], registry=r
        )
        self.rate_limited = Counter(
            "llmgw_rate_limited", "Rejected by rate limit or budget", ["team", "reason"], registry=r
        )
        self.pii = Counter("llmgw_pii_detections", "PII matches on input", ["kind"], registry=r)
        self.team_tokens_today = Gauge(
            "llmgw_team_tokens_today", "Tokens used today (UTC)", ["team"], registry=r
        )
        self.dependency_errors = Counter(
            "llmgw_dependency_errors",
            "Redis/embedder errors the gateway survived",
            ["dep", "op"],
            registry=r,
        )
