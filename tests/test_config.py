from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from llmgw.config import GatewayConfig, Price, Settings, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_load_from_file(config_file: Path) -> None:
    cfg = load_config(config_file)
    assert cfg.model("cloud-large") is not None
    assert cfg.model("nope") is None
    small = cfg.model("local-small")
    assert small is not None and cfg.is_onprem(small)


def test_repo_config_is_valid() -> None:
    cfg = load_config(ROOT / "config" / "gateway.yaml")
    assert cfg.routing.tiers["small"]


def test_env_expansion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ONPREM_URL", "http://gpu-box:8000/v1")
    p = tmp_path / "c.yaml"
    p.write_text(
        "backends:\n"
        "  - {name: a, kind: onprem, base_url: '${ONPREM_URL:-http://x}'}\n"
        "  - {name: b, kind: external, base_url: '${MISSING_VAR:-http://fallback}'}\n"
        "models: []\n",
        encoding="utf-8",
    )
    cfg = load_config(p)
    assert cfg.backend("a").base_url == "http://gpu-box:8000/v1"
    assert cfg.backend("b").base_url == "http://fallback"


def test_team_for_key(gateway_config: GatewayConfig) -> None:
    team = gateway_config.team_for_key("sk-risk")
    assert team is not None and team.name == "risk"
    assert gateway_config.team_for_key("sk-wrong") is None


def test_hashed_keys(config_dict: dict[str, Any]) -> None:
    import hashlib

    config_dict["teams"][0]["api_keys"] = ["sha256:" + hashlib.sha256(b"secret").hexdigest()]
    cfg = GatewayConfig.model_validate(config_dict)
    team = cfg.team_for_key("secret")
    assert team is not None and team.name == "risk"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["models"].append({**c["models"][0]}),
        lambda c: c["models"][0].update(backend="ghost"),
        lambda c: c["routing"]["tiers"].update(small=["ghost"]),
        lambda c: c["cache"].update(embedding_model="ghost"),
        lambda c: c["teams"][1]["api_keys"].append("sk-risk"),
        lambda c: c["backends"].append({**c["backends"][0]}),
    ],
)
def test_invalid_refs(config_dict: dict[str, Any], mutate: Any) -> None:
    mutate(config_dict)
    with pytest.raises(ValidationError):
        GatewayConfig.model_validate(config_dict)


def test_price() -> None:
    assert Price(input_per_1m=2.0, output_per_1m=8.0).cost(1_000_000, 500_000) == pytest.approx(6.0)


def test_backend_api_key(gateway_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_CLOUD_KEY", "k")
    assert gateway_config.backend("cloud").api_key() == "k"
    assert gateway_config.backend("onprem").api_key() is None


def test_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLMGW_USE_FAKEREDIS", "true")
    monkeypatch.setenv("LLMGW_PORT", "9000")
    s = Settings()
    assert s.use_fakeredis and s.port == 9000
