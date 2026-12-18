import httpx
import pytest

from llmgw.config import BackendConfig, BackendKind
from llmgw.types import ChatCompletionRequest, ChatMessage, EmbeddingRequest
from llmgw.upstream import OpenAICompatUpstream, UpstreamError, UpstreamTimeout

from .conftest import FakeFactory


def _req(text: str = "hello there", **kw: object) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="fake-small", messages=[ChatMessage(role="user", content=text)], **kw
    )


async def test_chat(make_fake: FakeFactory) -> None:
    _, up = make_fake("cloud", reply_words=5)
    resp = await up.chat(_req())
    assert resp.text().startswith("[cloud/fake-small]")
    assert resp.usage is not None
    assert resp.usage.completion_tokens == 5
    assert resp.usage.total_tokens == resp.usage.prompt_tokens + 5


async def test_stream_collects_text_and_usage(make_fake: FakeFactory) -> None:
    _, up = make_fake("cloud", reply_words=6)
    chunks = [c async for c in up.chat_stream(_req())]
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    full = await up.chat(_req())
    assert text == full.text()
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.completion_tokens == 6


async def test_embeddings(make_fake: FakeFactory) -> None:
    _, up = make_fake("onprem", embedding_dim=16)
    resp = await up.embeddings(EmbeddingRequest(model="e", input=["a b", "c"]))
    assert [d.index for d in resp.data] == [0, 1]
    assert len(resp.data[0].embedding) == 16


async def test_5xx_is_retryable(make_fake: FakeFactory) -> None:
    _, up = make_fake("cloud", down=True)
    with pytest.raises(UpstreamError) as ei:
        await up.chat(_req())
    assert ei.value.status == 503 and ei.value.retryable


async def test_stream_error(make_fake: FakeFactory) -> None:
    _, up = make_fake("cloud", fail_next=1, failure_status=429)
    with pytest.raises(UpstreamError) as ei:
        _ = [c async for c in up.chat_stream(_req())]
    assert ei.value.status == 429 and ei.value.retryable


async def test_4xx_not_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "bad"}})

    up = OpenAICompatUpstream("x", "http://x.test/v1", transport=httpx.MockTransport(handler))
    with pytest.raises(UpstreamError) as ei:
        await up.chat(_req())
    assert not ei.value.retryable
    await up.aclose()


@pytest.mark.parametrize(
    ("exc", "cls"),
    [(httpx.ReadTimeout("slow"), UpstreamTimeout), (httpx.ConnectError("refused"), UpstreamError)],
)
async def test_transport_errors(exc: Exception, cls: type[Exception]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    up = OpenAICompatUpstream("x", "http://x.test/v1", transport=httpx.MockTransport(handler))
    with pytest.raises(cls):
        await up.chat(_req())
    with pytest.raises(cls):
        _ = [c async for c in up.chat_stream(_req())]
    await up.aclose()


async def test_auth_header_and_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"model": "m", "choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    monkeypatch.setenv("K", "secret")
    cfg = BackendConfig(
        name="c", kind=BackendKind.EXTERNAL, base_url="http://c.test/v1", api_key_env="K"
    )
    up = OpenAICompatUpstream.from_config(cfg, transport=httpx.MockTransport(handler))
    resp = await up.chat(_req(seed=7))
    assert resp.text() == "ok"
    assert seen["auth"] == "Bearer secret"
    body = seen["body"]
    assert isinstance(body, dict) and body["seed"] == 7 and body["stream"] is False
    await up.aclose()
