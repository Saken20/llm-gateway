"""httpx client for any OpenAI-compatible backend (Ollama, vLLM, hosted APIs)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from llmgw.config import BackendConfig
from llmgw.types import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    StreamOptions,
)


class UpstreamError(Exception):
    def __init__(
        self, backend: str, message: str, status: int | None = None, retryable: bool = True
    ) -> None:
        super().__init__(f"{backend}: {message}")
        self.backend = backend
        self.status = status
        self.retryable = retryable


class UpstreamTimeout(UpstreamError):
    pass


def _retryable(status: int) -> bool:
    # 4xx other than 408/429 is our fault (bad request), retrying won't help
    return status >= 500 or status in (408, 429)


class OpenAICompatUpstream:
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        connect_timeout_s: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = name
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            timeout=httpx.Timeout(timeout_s, connect=connect_timeout_s),
            transport=transport,
        )

    @classmethod
    def from_config(
        cls, cfg: BackendConfig, transport: httpx.AsyncBaseTransport | None = None
    ) -> OpenAICompatUpstream:
        return cls(
            cfg.name, cfg.base_url, cfg.api_key(), cfg.timeout_s, cfg.connect_timeout_s, transport
        )

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            r = await self._client.post(path, json=body)
        except httpx.TimeoutException as e:
            raise UpstreamTimeout(self.name, f"timeout: {e!r}") from e
        except httpx.TransportError as e:
            raise UpstreamError(self.name, f"transport: {e!r}") from e
        if r.status_code >= 400:
            raise UpstreamError(
                self.name,
                f"HTTP {r.status_code}: {r.text[:200]}",
                r.status_code,
                _retryable(r.status_code),
            )
        data: dict[str, Any] = r.json()
        return data

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        body = req.model_dump(exclude_none=True)
        body["stream"] = False
        body.pop("stream_options", None)
        return ChatCompletionResponse.model_validate(await self._post("chat/completions", body))

    async def chat_stream(self, req: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        # always ask for usage so streamed requests can be billed too
        req = req.model_copy(
            update={"stream": True, "stream_options": StreamOptions(include_usage=True)}
        )
        body = req.model_dump(exclude_none=True)
        try:
            async with self._client.stream("POST", "chat/completions", json=body) as r:
                if r.status_code >= 400:
                    text = (await r.aread()).decode(errors="replace")
                    raise UpstreamError(
                        self.name,
                        f"HTTP {r.status_code}: {text[:200]}",
                        r.status_code,
                        _retryable(r.status_code),
                    )
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        return
                    yield ChatCompletionChunk.model_validate(json.loads(payload))
        except httpx.TimeoutException as e:
            raise UpstreamTimeout(self.name, f"timeout: {e!r}") from e
        except httpx.TransportError as e:
            raise UpstreamError(self.name, f"transport: {e!r}") from e

    async def embeddings(self, req: EmbeddingRequest) -> EmbeddingResponse:
        body = req.model_dump(exclude_none=True)
        return EmbeddingResponse.model_validate(await self._post("embeddings", body))

    async def aclose(self) -> None:
        await self._client.aclose()
