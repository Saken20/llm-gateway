"""Sanity checks on the eval dataset, so a typo there can't skew the numbers."""

from __future__ import annotations

from collections import Counter

from evals.workload import build_workload, load_jsonl
from llmgw.config import load_config
from llmgw.pii import RegexPIIFilter, iin_ok, luhn_ok
from llmgw.router import RuleRouter
from llmgw.types import ChatCompletionRequest


def _req(text: str) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": "auto", "messages": [{"role": "user", "content": text}]}
    )


def test_workload_is_deterministic_and_mixed() -> None:
    a, b = build_workload(200, 42), build_workload(200, 42)
    assert [i.text for i in a] == [i.text for i in b]
    kinds = Counter(i.kind for i in a)
    assert sum(kinds.values()) == 200
    assert set(kinds) == {"simple", "complex", "pii", "negative"}
    assert {i.lang for i in a} == {"en", "ru", "kk"}


def test_planted_pii_values_are_valid() -> None:
    for it in build_workload(300, 1):
        for s in it.secrets:
            digits = "".join(ch for ch in s if ch.isdigit())
            if it.pii_kind == "iin":
                assert iin_ok(s)
            if it.pii_kind == "card":
                assert luhn_ok(digits)


def test_dataset_labels_match_the_filter_and_router() -> None:
    pii = RegexPIIFilter()
    router = RuleRouter(load_config("config/gateway.yaml"))
    for it in load_jsonl("intents.jsonl"):
        for v in it["variants"]:
            assert not pii.scan(v).has_pii, v
            assert router.is_complex(_req(v)) is (it["kind"] == "complex"), v
    for p in load_jsonl("cache_pairs.jsonl"):
        assert not pii.scan(p["a"]).has_pii and not pii.scan(p["b"]).has_pii
    for t in load_jsonl("pii.jsonl"):
        filled = t["text"].format(
            iin="900101300017",
            phone="+7 701 123 45 67",
            email="a.b@example.kz",
            card="4400 0000 0000 0008",
        )
        assert pii.scan(filled).has_pii, filled
