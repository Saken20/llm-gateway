"""Load test: gateway in-process with fake upstreams at 1/10/50 clients, plus a short run
against real Ollama. Writes evals/out/load.json and rebuilds evals/results.md.

    python -m evals.load [--skip-ollama]
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import random
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from evals import harness as h
from evals import report
from evals.workload import load_jsonl
from llmgw.config import GatewayConfig
from llmgw.embeddings import HashedEmbedder

KEY = "sk-loadtest-demo"
UPSTREAM_MS = 50
LEVELS = (1, 10, 50)
_WORDS = [
    "deposit",
    "card",
    "transfer",
    "limit",
    "branch",
    "rate",
    "loan",
    "account",
    "app",
    "fee",
    "cash",
    "tenge",
]


async def drive(
    client: httpx.AsyncClient,
    path: str,
    make_body: Callable[[int], dict[str, Any]],
    concurrency: int,
    n: int,
    headers: dict[str, str],
) -> dict[str, Any]:
    counter = itertools.count()
    lat: list[float] = []
    cache: Counter[str] = Counter()
    errors = 0

    async def worker() -> None:
        nonlocal errors
        while (i := next(counter)) < n:
            t0 = time.perf_counter()
            r = await client.post(path, json=make_body(i), headers=headers)
            dt = time.perf_counter() - t0
            if r.status_code == 200:
                lat.append(dt)
                if "x-llmgw-cache" in r.headers:
                    cache[r.headers["x-llmgw-cache"]] += 1
            else:
                errors += 1

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - t0
    s = h.summary_ms(lat)
    return {
        "concurrency": concurrency,
        "requests": n,
        "errors": errors,
        "rps": len(lat) / wall,
        "p50_ms": s["p50_ms"],
        "p95_ms": s["p95_ms"],
        "cache": dict(cache),
    }


def chat(text: str, model: str = "auto", **kw: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": text}], **kw}


def unique_prompt(i: int) -> str:
    # random word soup: different enough that the semantic layer can't hit either
    rng = random.Random(i)
    return f"q{i} " + " ".join(rng.choices(_WORDS, k=8)) + f" {rng.getrandbits(64):x}?"


def load_config() -> GatewayConfig:
    team = {
        "name": "loadtest",
        "api_keys": [KEY],
        "rate_limit": {"requests_per_s": 1e6, "burst": 10**6},
    }
    return h.with_teams(h.base_config(), team)


async def direct_run(c: int, n: int, upstream_ms: float) -> dict[str, Any]:
    app = h.fake("onprem", latency_ms=upstream_ms).app
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://direct.local"
    ) as dc:
        return await drive(
            dc, "/v1/chat/completions", lambda i: chat(unique_prompt(i), "fake-small"), c, n, {}
        )


async def gateway_run(
    scenario: str, c: int, n: int, upstream_ms: float, cfg: GatewayConfig
) -> dict[str, Any]:
    onprem = h.fake("onprem", latency_ms=upstream_ms)
    cloud = h.fake("cloud", latency_ms=upstream_ms)
    gw = h.gateway(cfg, {"ollama": onprem.upstream, "cloud": cloud.upstream}, HashedEmbedder())
    auth = {"Authorization": f"Bearer {KEY}"}
    if scenario == "nocache":
        auth["Cache-Control"] = "no-cache"

    def body(i: int) -> dict[str, Any]:
        return chat(unique_prompt(0 if scenario == "hit" else i))

    if scenario == "hit":
        await gw.client.post("/v1/chat/completions", json=body(0), headers=auth)
    r = await drive(gw.client, "/v1/chat/completions", body, c, n, auth)
    await gw.aclose()
    return r


async def fake_runs() -> dict[str, Any]:
    cfg = load_config()
    runs: list[dict[str, Any]] = []
    for c in LEVELS:
        n = max(200, c * 20)
        runs.append({"scenario": "direct", **await direct_run(c, n, UPSTREAM_MS)})
        for scenario in ("miss", "hit"):
            r = await gateway_run(scenario, c, n, UPSTREAM_MS, cfg)
            runs.append({"scenario": scenario, **r})
            print(f"  c={c:3d} {scenario:6s} {r['rps']:7.0f} req/s p95 {r['p95_ms']:.1f} ms")
    return {"upstream_latency_ms": UPSTREAM_MS, "runs": runs}


async def overhead(n: int = 500) -> dict[str, Any]:
    """1 client, instant upstream: whatever is left is the gateway's own cost."""
    cfg = load_config()
    out: dict[str, Any] = {"requests": n, "direct": await direct_run(1, n, 0)}
    for scenario in ("nocache", "miss", "hit"):
        out[f"gateway {scenario}"] = await gateway_run(scenario, 1, n, 0, cfg)
    return out


async def ollama_runs(max_tokens: int = 64, n: int = 12) -> dict[str, Any]:
    prompts = [i["variants"][0] for i in load_jsonl("intents.jsonl") if i["kind"] == "simple"]
    extra = {"max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none"}
    cfg = load_config()
    runs = []
    async with httpx.AsyncClient(base_url=h.OLLAMA_URL + "/", timeout=300) as dc:
        # first call after a model swap is slow; keep it out of the numbers
        await dc.post("chat/completions", json=chat("hi", "qwen3:1.7b", **extra))
        for c in (1, 4):
            d = await drive(
                dc,
                "chat/completions",
                lambda i: chat(prompts[i % len(prompts)], "qwen3:1.7b", **extra),
                c,
                n,
                {},
            )
            runs.append({"target": "ollama direct", **d})
            gw = h.gateway(cfg, {"ollama": h.ollama_upstream(), "cloud": h.fake("cloud").upstream})
            hdr = {"Authorization": f"Bearer {KEY}", "Cache-Control": "no-cache"}
            r = await drive(
                gw.client,
                "/v1/chat/completions",
                lambda i: chat(prompts[i % len(prompts)], "local-small", **extra),
                c,
                n,
                hdr,
            )
            r["overhead_p50_ms"] = r["p50_ms"] - d["p50_ms"]
            runs.append({"target": "via gateway", **r})
            await gw.aclose()
            print(f"  ollama c={c} direct p50 {d['p50_ms']:.0f} ms, via gw {r['p50_ms']:.0f} ms")
    return {"max_tokens": max_tokens, "runs": runs}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ollama", action="store_true")
    a = ap.parse_args()
    h.OUT.mkdir(exist_ok=True)
    ollama = None if a.skip_ollama else await h.ollama_available()
    res: dict[str, Any] = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "machine": h.machine_info(),
        "ollama_info": ollama,
        "fake": await fake_runs(),
        "overhead": await overhead(),
    }
    if ollama:
        res["ollama"] = await ollama_runs()
    (h.OUT / "load.json").write_text(json.dumps(res, indent=1), "utf-8")
    report.write()
    print("wrote", h.OUT / "load.json")


if __name__ == "__main__":
    asyncio.run(main())
