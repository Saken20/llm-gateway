import httpx

from llmgw.upstream.fake import FakeUpstreamConfig, count_tokens, create_fake_upstream


async def _client(**cfg: object) -> httpx.AsyncClient:
    app = create_fake_upstream(FakeUpstreamConfig(**cfg))  # type: ignore[arg-type]
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://f.test")


CHAT = {"model": "fake-small", "messages": [{"role": "user", "content": "hi"}]}


async def test_control_and_stats() -> None:
    async with await _client(name="p") as c:
        assert (await c.get("/v1/models")).json()["data"][0]["owned_by"] == "p"
        assert (await c.post("/v1/chat/completions", json=CHAT)).status_code == 200
        await c.post("/_control", json={"fail_next": 2, "failure_status": 502})
        codes = [(await c.post("/v1/chat/completions", json=CHAT)).status_code for _ in range(3)]
        assert codes == [502, 502, 200]
        stats = (await c.get("/_stats")).json()
        assert stats["chat"] == 4 and stats["failures"] == 2
        assert (await c.post("/_reset")).json()["chat"] == 0


async def test_failure_rate_is_seeded() -> None:
    async def run() -> list[int]:
        async with await _client(failure_rate=0.5, seed=42) as c:
            return [
                (await c.post("/v1/chat/completions", json=CHAT)).status_code for _ in range(20)
            ]

    a, b = await run(), await run()
    assert a == b
    assert 200 in a and 503 in a


async def test_max_tokens_caps_reply() -> None:
    async with await _client(reply_words=50) as c:
        r = await c.post("/v1/chat/completions", json={**CHAT, "max_tokens": 4})
        assert r.json()["usage"]["completion_tokens"] == 4


def test_count_tokens() -> None:
    assert count_tokens("") == 0
    assert count_tokens("a b  c") == 3
