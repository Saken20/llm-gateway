"""Fake OpenAI-compatible provider for tests, evals and the compose demo.

Stands in for paid external APIs: latency, failures and outages are tunable at
runtime through /_control, call counts are exposed on /_stats.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from llmgw.types import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChunkChoice,
    Delta,
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelCard,
    ModelList,
    Usage,
    new_id,
)


class FakeUpstreamConfig(BaseModel):
    name: str = "fake"
    models: list[str] = Field(default_factory=lambda: ["fake-small", "fake-large"])
    latency_ms: float = 0.0  # time to first token
    per_token_ms: float = 0.0
    failure_rate: float = Field(default=0.0, ge=0, le=1)
    failure_status: int = 503
    fail_next: int = 0  # deterministic: fail the next N calls
    down: bool = False  # every call fails
    hang_s: float = 0.0  # sleep this long before answering (timeout tests)
    reply_words: int = 24
    embedding_dim: int = 64
    seed: int = 0


class FakeStats(BaseModel):
    chat: int = 0
    stream: int = 0
    embeddings: int = 0
    failures: int = 0


def count_tokens(text: str) -> int:
    # rough but deterministic; good enough for accounting tests
    return max(1, len(text.split())) if text else 0


def _reply(name: str, model: str, prompt: str, words: int) -> str:
    h = hashlib.sha256(prompt.encode()).hexdigest()
    filler = [h[i : i + 4] for i in range(0, 64, 4)]
    body = [filler[i % len(filler)] for i in range(max(0, words - 1))]
    return " ".join([f"[{name}/{model}]", *body]).strip()


def _embed(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    for tok in text.lower().split():
        d = hashlib.blake2b(tok.encode(), digest_size=8).digest()
        vec[int.from_bytes(d[:4], "little") % dim] += 1.0 if d[4] & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def create_fake_upstream(cfg: FakeUpstreamConfig | None = None) -> FastAPI:
    app = FastAPI(title="fake-upstream")
    state: dict[str, Any] = {"cfg": cfg or FakeUpstreamConfig(), "stats": FakeStats()}
    state["rng"] = random.Random(state["cfg"].seed)

    def conf() -> FakeUpstreamConfig:
        c: FakeUpstreamConfig = state["cfg"]
        return c

    def stats() -> FakeStats:
        s: FakeStats = state["stats"]
        return s

    async def maybe_fail() -> JSONResponse | None:
        c = conf()
        if c.hang_s:
            await asyncio.sleep(c.hang_s)
        failed = c.down or c.fail_next > 0 or state["rng"].random() < c.failure_rate
        if c.fail_next > 0:
            c.fail_next -= 1
        if failed:
            stats().failures += 1
            return JSONResponse(
                {"error": {"message": "simulated failure", "type": "server_error"}},
                status_code=c.failure_status,
            )
        if c.latency_ms:
            await asyncio.sleep(c.latency_ms / 1000)
        return None

    @app.get("/v1/models")
    async def models() -> ModelList:
        return ModelList(data=[ModelCard(id=m, owned_by=conf().name) for m in conf().models])

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(req: ChatCompletionRequest) -> Any:
        c = conf()
        if req.stream:
            stats().stream += 1
        else:
            stats().chat += 1
        if (err := await maybe_fail()) is not None:
            return err
        prompt = req.prompt_text()
        words = min(c.reply_words, req.max_tokens or c.reply_words)
        text = _reply(c.name, req.model, prompt, words)
        usage = Usage.of(count_tokens(prompt), count_tokens(text))
        if not req.stream:
            if c.per_token_ms:
                await asyncio.sleep(c.per_token_ms * usage.completion_tokens / 1000)
            return ChatCompletionResponse(
                model=req.model,
                choices=[Choice(message=ChatMessage(role="assistant", content=text))],
                usage=usage,
            )
        include_usage = bool(req.stream_options and req.stream_options.include_usage)
        return StreamingResponse(
            _stream(req.model, text, usage, include_usage, c.per_token_ms),
            media_type="text/event-stream",
        )

    async def _stream(
        model: str, text: str, usage: Usage, include_usage: bool, per_token_ms: float
    ) -> AsyncIterator[str]:
        cid = new_id()
        first = ChatCompletionChunk(
            id=cid, model=model, choices=[ChunkChoice(delta=Delta(role="assistant"))]
        )
        yield f"data: {first.model_dump_json(exclude_none=True)}\n\n"
        for i, word in enumerate(text.split(" ")):
            if per_token_ms:
                await asyncio.sleep(per_token_ms / 1000)
            piece = word if i == 0 else " " + word
            ch = ChatCompletionChunk(
                id=cid, model=model, choices=[ChunkChoice(delta=Delta(content=piece))]
            )
            yield f"data: {ch.model_dump_json(exclude_none=True)}\n\n"
        last = ChatCompletionChunk(id=cid, model=model, choices=[ChunkChoice(finish_reason="stop")])
        yield f"data: {last.model_dump_json(exclude_none=True)}\n\n"
        if include_usage:
            u = ChatCompletionChunk(id=cid, model=model, choices=[], usage=usage)
            yield f"data: {u.model_dump_json(exclude_none=True)}\n\n"
        yield "data: [DONE]\n\n"

    @app.post("/v1/embeddings", response_model=None)
    async def embeddings(req: EmbeddingRequest) -> Any:
        stats().embeddings += 1
        if (err := await maybe_fail()) is not None:
            return err
        texts = req.inputs()
        data = [
            EmbeddingData(index=i, embedding=_embed(t, conf().embedding_dim))
            for i, t in enumerate(texts)
        ]
        n = sum(count_tokens(t) for t in texts)
        return EmbeddingResponse(data=data, model=req.model, usage=Usage.of(n, 0))

    @app.post("/_control")
    async def control(request: Request) -> FakeUpstreamConfig:
        patch = await request.json()
        state["cfg"] = conf().model_copy(update=patch)
        if "seed" in patch:
            state["rng"] = random.Random(state["cfg"].seed)
        return conf()

    @app.get("/_stats")
    async def get_stats() -> FakeStats:
        return stats()

    @app.post("/_reset")
    async def reset() -> FakeStats:
        state["stats"] = FakeStats()
        return stats()

    app.state.fake = state
    return app


def main() -> None:  # pragma: no cover - CLI wrapper
    import uvicorn

    p = argparse.ArgumentParser(description="fake OpenAI-compatible upstream")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9101)
    p.add_argument("--config", default="{}", help="JSON FakeUpstreamConfig")
    a = p.parse_args()
    cfg = FakeUpstreamConfig.model_validate(json.loads(a.config))
    uvicorn.run(create_fake_upstream(cfg), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":  # pragma: no cover
    main()
