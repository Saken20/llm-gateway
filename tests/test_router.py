from typing import Any

import pytest

from llmgw.config import GatewayConfig
from llmgw.pii import RegexPIIFilter
from llmgw.protocols import RequestContext, RouteDecision
from llmgw.router import RuleRouter
from llmgw.types import ChatCompletionRequest, ChatMessage


def _ctx(cfg: GatewayConfig, key: str) -> RequestContext:
    team = cfg.team_for_key(key)
    assert team is not None
    return RequestContext(team, "req-1", "k1")


def _route(
    cfg: GatewayConfig, text: str, model: str = "auto", key: str = "sk-product", **kw: Any
) -> RouteDecision:
    req = ChatCompletionRequest(model=model, messages=[ChatMessage(role="user", content=text)])
    _, pii = RegexPIIFilter().mask_request(req)
    return RuleRouter(cfg).route(req, _ctx(cfg, key), pii)


def names(d: RouteDecision) -> list[str]:
    return [m.name for m in d.chain]


def test_simple_goes_small(gateway_config: GatewayConfig) -> None:
    d = _route(gateway_config, "What are your opening hours?")
    assert (d.reason, d.tier, d.sensitive) == ("simple", "small", False)
    assert names(d) == ["local-small", "cloud-small"]


@pytest.mark.parametrize(
    "text",
    [
        "Explain step by step how a mortgage works",
        "Сравни два тарифа",
        "x" * 700,
        "fix this:\n```py\nprint(1)\n```",
    ],
)
def test_complex_goes_large(gateway_config: GatewayConfig, text: str) -> None:
    d = _route(gateway_config, text)
    assert (d.reason, d.tier) == ("complex", "large")
    assert names(d) == ["cloud-large", "local-small"]


def test_many_turns_is_complex(gateway_config: GatewayConfig) -> None:
    msgs = [ChatMessage(role="user", content="hi")] * 5
    req = ChatCompletionRequest(model="auto", messages=msgs)
    assert RuleRouter(gateway_config).is_complex(req)


def test_pii_forces_onprem(gateway_config: GatewayConfig) -> None:
    d = _route(gateway_config, "Step by step: check client IIN 900101300007")
    assert d.sensitive and d.reason == "complex+pii"
    assert names(d) == ["local-small"]
    assert not d.mask_for_external


def test_sensitive_term_kk_forces_onprem(gateway_config: GatewayConfig) -> None:
    d = _route(gateway_config, "Менің жалақы туралы сұрағым бар", model="cloud-small")
    assert d.sensitive and names(d) == ["local-small"]


def test_explicit_model_then_tier_mates(gateway_config: GatewayConfig) -> None:
    d = _route(gateway_config, "hello", model="cloud-small")
    assert d.reason == "explicit" and names(d) == ["cloud-small", "local-small"]


def test_tier_alias(gateway_config: GatewayConfig) -> None:
    d = _route(gateway_config, "hello", model="large")
    assert d.reason == "tier" and names(d) == ["cloud-large", "local-small"]


def test_onprem_only_team(gateway_config: GatewayConfig) -> None:
    d = _route(gateway_config, "compare step by step", key="sk-risk")
    assert d.reason == "complex+onprem-only" and names(d) == ["local-small"]


def test_unknown_model_empty_chain(gateway_config: GatewayConfig) -> None:
    assert _route(gateway_config, "hi", model="local-embed").chain == ()


def test_allowed_models_filter(config_dict: dict[str, Any]) -> None:
    config_dict["teams"][1]["allowed_models"] = ["cloud-small"]
    cfg = GatewayConfig.model_validate(config_dict)
    assert names(_route(cfg, "hello")) == ["cloud-small"]


def test_masked_external_fallback_opt_in(config_dict: dict[str, Any]) -> None:
    config_dict["routing"]["pii_external_fallback"] = True
    cfg = GatewayConfig.model_validate(config_dict)
    d = _route(cfg, "email me at a.b@mail.kz")
    assert names(d) == ["local-small", "cloud-small"] and d.mask_for_external
    # topic-level sensitivity can't be masked away, so it still stays home
    d = _route(cfg, "my salary is late, email a.b@mail.kz")
    assert names(d) == ["local-small"] and not d.mask_for_external
