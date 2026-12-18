from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi import FastAPI

from llmgw.config import GatewayConfig
from llmgw.pii import RegexPIIFilter
from llmgw.upstream import OpenAICompatUpstream
from llmgw.upstream.fake import FakeUpstreamConfig, create_fake_upstream

# hosts are never resolved: every backend gets an ASGI transport to a fake app
TEST_CONFIG: dict[str, Any] = {
    "backends": [
        {"name": "onprem", "kind": "onprem", "base_url": "http://onprem.test/v1"},
        {
            "name": "cloud",
            "kind": "external",
            "base_url": "http://cloud.test/v1",
            "api_key_env": "TEST_CLOUD_KEY",
        },
    ],
    "models": [
        {
            "name": "local-small",
            "backend": "onprem",
            "upstream_model": "fake-small",
            "tier": "small",
        },
        {
            "name": "cloud-small",
            "backend": "cloud",
            "upstream_model": "fake-small",
            "tier": "small",
            "price": {"input_per_1m": 0.15, "output_per_1m": 0.60},
        },
        {
            "name": "cloud-large",
            "backend": "cloud",
            "upstream_model": "fake-large",
            "tier": "large",
            "price": {"input_per_1m": 2.5, "output_per_1m": 10.0},
        },
        {
            "name": "local-embed",
            "backend": "onprem",
            "upstream_model": "fake-embed",
            "kind": "embedding",
        },
    ],
    "routing": {
        "tiers": {"small": ["local-small", "cloud-small"], "large": ["cloud-large", "local-small"]},
        "complex_markers": ["step by step", "сравни"],
        "retry": {"max_attempts": 2, "backoff_s": 0},
        "breaker": {"failure_threshold": 2, "reset_timeout_s": 5},
    },
    "cache": {"embedding_model": "local-embed"},
    "teams": [
        {"name": "risk", "api_keys": ["sk-risk"], "allow_external": False},
        {
            "name": "product",
            "api_keys": ["sk-product"],
            "daily_token_budget": 1000,
            "rate_limit": {"requests_per_s": 1, "burst": 2},
        },
    ],
}


@pytest.fixture
def config_dict() -> dict[str, Any]:
    return yaml.safe_load(yaml.safe_dump(TEST_CONFIG))  # deep copy


@pytest.fixture
def gateway_config(config_dict: dict[str, Any]) -> GatewayConfig:
    return GatewayConfig.model_validate(config_dict)


@pytest.fixture
def config_file(tmp_path: Path, config_dict: dict[str, Any]) -> Path:
    p = tmp_path / "gateway.yaml"
    p.write_text(yaml.safe_dump(config_dict), encoding="utf-8")
    return p


@pytest.fixture
def pii() -> RegexPIIFilter:
    return RegexPIIFilter()


FakeFactory = Callable[..., tuple[FastAPI, OpenAICompatUpstream]]


@pytest.fixture
async def make_fake() -> AsyncIterator[FakeFactory]:
    """make_fake(name, **FakeUpstreamConfig fields) -> (fake app, client wired to it)."""
    clients: list[OpenAICompatUpstream] = []

    def factory(name: str = "fake", **cfg: Any) -> tuple[FastAPI, OpenAICompatUpstream]:
        app = create_fake_upstream(FakeUpstreamConfig(name=name, **cfg))
        client = OpenAICompatUpstream(
            name, f"http://{name}.test/v1", transport=httpx.ASGITransport(app=app)
        )
        clients.append(client)
        return app, client

    yield factory
    for c in clients:
        await c.aclose()
