"""Shared bits for evals/load: in-process gateway wiring, fakes, stats, machine info."""

from __future__ import annotations

import contextlib
import ctypes
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fakeredis import aioredis
from fastapi import FastAPI

from llmgw.app import create_app
from llmgw.config import GatewayConfig, Settings, load_config
from llmgw.metrics import Metrics
from llmgw.protocols import Embedder, Upstream
from llmgw.upstream import OpenAICompatUpstream
from llmgw.upstream.fake import FakeStats, FakeUpstreamConfig, create_fake_upstream

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).parent / "out"
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")


class CapturingTransport(httpx.ASGITransport):
    """ASGI transport that keeps every request body, so we can grep cloud traffic for PII."""

    def __init__(self, app: FastAPI) -> None:
        super().__init__(app=app)
        self.bodies: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append((await request.aread()).decode("utf-8", "replace"))
        return await super().handle_async_request(request)


@dataclass
class Fake:
    app: FastAPI
    upstream: OpenAICompatUpstream
    transport: CapturingTransport

    @property
    def stats(self) -> FakeStats:
        s: FakeStats = self.app.state.fake["stats"]
        return s

    def control(self, **patch: Any) -> None:
        st = self.app.state.fake
        st["cfg"] = st["cfg"].model_copy(update=patch)


def fake(name: str, **cfg: Any) -> Fake:
    app = create_fake_upstream(FakeUpstreamConfig(name=name, **cfg))
    tr = CapturingTransport(app)
    return Fake(app, OpenAICompatUpstream(name, f"http://{name}.fake/v1", transport=tr), tr)


def ollama_upstream(timeout_s: float = 180) -> OpenAICompatUpstream:
    return OpenAICompatUpstream("ollama", OLLAMA_URL, timeout_s=timeout_s)


def base_config(**patch: Any) -> GatewayConfig:
    """config/gateway.yaml with top-level sections patched (dict merge, one level deep)."""
    data = load_config(ROOT / "config" / "gateway.yaml").model_dump()
    for k, v in patch.items():
        data[k] = {**data[k], **v} if isinstance(v, dict) and isinstance(data[k], dict) else v
    return GatewayConfig.model_validate(data)


def with_teams(cfg: GatewayConfig, *teams: dict[str, Any]) -> GatewayConfig:
    data = cfg.model_dump()
    names = {t["name"] for t in teams}
    data["teams"] = [t for t in data["teams"] if t["name"] not in names] + list(teams)
    return GatewayConfig.model_validate(data)


@dataclass
class GW:
    client: httpx.AsyncClient
    app: FastAPI
    metrics: Metrics

    def sample(self, name: str, **labels: str) -> float:
        """Sum of all samples called `name` whose labels include `labels`."""
        total = 0.0
        for fam in self.metrics.registry.collect():
            for s in fam.samples:
                if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()):
                    total += s.value
        return total

    async def aclose(self) -> None:
        await self.client.aclose()
        await self.app.state.gateway.aclose()
        await self.app.state.redis.aclose()


def gateway(
    cfg: GatewayConfig, upstreams: dict[str, Upstream], embedder: Embedder | None = None
) -> GW:
    metrics = Metrics()
    app = create_app(
        Settings(),
        config=cfg,
        upstreams=upstreams,
        redis=aioredis.FakeRedis(),
        embedder=embedder,
        metrics=metrics,
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gw.local", timeout=600
    )
    return GW(client, app, metrics)


def pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summary_ms(values_s: list[float]) -> dict[str, float | int | None]:
    ms = [v * 1000 for v in values_s]
    return {
        "n": len(ms),
        "p50_ms": pct(ms, 50),
        "p95_ms": pct(ms, 95),
        "mean_ms": float(np.mean(ms)) if ms else None,
    }


async def ollama_available() -> dict[str, Any] | None:
    root = OLLAMA_URL.rsplit("/v1", 1)[0]
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            tags = (await c.get(f"{root}/api/tags")).json()
            ver = (await c.get(f"{root}/api/version")).json().get("version")
    except (httpx.HTTPError, ValueError):
        return None
    return {"version": ver, "models": sorted(m["name"] for m in tags.get("models", []))}


def _ram_gb() -> float | None:
    if sys.platform == "win32":

        class MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MemStatus()
        st.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return round(float(st.ullTotalPhys) / 2**30, 1)
    try:
        with open("/proc/meminfo") as f:
            return round(int(f.readline().split()[1]) / 2**20, 1)
    except OSError:
        return None


def machine_info() -> dict[str, Any]:
    gpu = None
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        gpu = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            or None
        )
    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpu": gpu,
        "python": platform.python_version(),
    }
