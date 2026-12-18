import json
import logging

import pytest

from llmgw.logs import JsonFormatter, request_id_var, setup_logging
from llmgw.types import ChatCompletionRequest, ChatMessage, EmbeddingRequest, Usage


def test_message_text_variants() -> None:
    assert ChatMessage(role="user", content="x").text() == "x"
    parts = [{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}]
    assert ChatMessage(role="user", content=parts).text() == "a b"
    assert ChatMessage(role="assistant").text() == ""


def test_request_keeps_unknown_params() -> None:
    req = ChatCompletionRequest.model_validate(
        {"model": "auto", "messages": [{"role": "user", "content": "q"}], "tools": [{"x": 1}]}
    )
    assert req.model_dump()["tools"] == [{"x": 1}]
    assert req.prompt_text() == "user: q"


def test_request_needs_messages() -> None:
    with pytest.raises(ValueError):
        ChatCompletionRequest(model="auto", messages=[])


def test_embedding_inputs_and_usage() -> None:
    assert EmbeddingRequest(model="e", input="one").inputs() == ["one"]
    assert Usage.of(3, 4).total_tokens == 7


def test_json_formatter_includes_extra_and_request_id() -> None:
    rec = logging.makeLogRecord(
        {
            "msg": "routed %s",
            "args": ("x",),
            "levelname": "INFO",
            "name": "t",
            "route": "sensitive->onprem",
        }
    )
    token = request_id_var.set("req-1")
    try:
        out = json.loads(JsonFormatter().format(rec))
    finally:
        request_id_var.reset(token)
    assert out["msg"] == "routed x"
    assert out["route"] == "sensitive->onprem"
    assert out["request_id"] == "req-1"


def test_json_formatter_exception() -> None:
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        rec = logging.makeLogRecord({"msg": "fail", "exc_info": sys.exc_info()})
    assert "RuntimeError" in json.loads(JsonFormatter().format(rec))["exc"]


def test_setup_logging() -> None:
    setup_logging("debug", json_output=False)
    assert logging.getLogger().level == logging.DEBUG
    setup_logging("info")
    assert isinstance(logging.getLogger().handlers[0].formatter, JsonFormatter)
