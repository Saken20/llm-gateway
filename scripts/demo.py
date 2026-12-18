"""Walks through the main features against a running gateway (make up / make dev).

python scripts/demo.py [--url http://localhost:8080]
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import httpx

PRODUCT, RISK = "sk-product-demo", "sk-risk-demo"


def ask(c: httpx.Client, key: str, text: str, title: str, **kw: Any) -> None:
    body = {
        "model": "auto",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 120,
        "reasoning_effort": "none",
        **kw,
    }
    t0 = time.perf_counter()
    r = c.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
    ms = (time.perf_counter() - t0) * 1000
    hd = r.headers
    print(f"\n== {title}\n> {text}")
    print(
        f"  {r.status_code} model={hd.get('x-llmgw-model')} route={hd.get('x-llmgw-route')} "
        f"cache={hd.get('x-llmgw-cache')} fallbacks={hd.get('x-llmgw-fallbacks')} "
        f"cost=${hd.get('x-llmgw-cost-usd', '0')} {ms:.0f} ms"
    )
    if r.status_code == 200:
        print("  " + r.json()["choices"][0]["message"]["content"].strip()[:200].replace("\n", " "))
    else:
        print("  " + json.dumps(r.json()["error"], ensure_ascii=False))


def stream(c: httpx.Client, key: str, text: str) -> None:
    body = {
        "model": "auto",
        "stream": True,
        "max_tokens": 80,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": text}],
    }
    print(f"\n== streaming (SSE)\n> {text}\n  ", end="")
    t0, first = time.perf_counter(), None
    with c.stream(
        "POST", "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}
    ) as r:
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])
            for choice in ch.get("choices", []):
                piece = choice.get("delta", {}).get("content")
                if piece:
                    first = first or time.perf_counter()
                    print(piece, end="", flush=True)
    if first:
        print(f"\n  ttft {(first - t0) * 1000:.0f} ms")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    a = ap.parse_args()
    with httpx.Client(base_url=a.url, timeout=180) as c:
        models = c.get("/v1/models", headers={"Authorization": f"Bearer {PRODUCT}"}).json()
        print("models for team product:", [m["id"] for m in models["data"]])
        q = "Как заблокировать карту?"
        ask(c, PRODUCT, q, "simple question (ru) -> small on-prem model")
        ask(c, PRODUCT, q, "same question again -> exact cache")
        ask(c, PRODUCT, "Как мне заблокировать свою карту?", "paraphrase -> semantic cache")
        ask(c, PRODUCT, "Как разблокировать карту?", "opposite meaning -> has to miss")
        ask(
            c,
            PRODUCT,
            "Сравни депозит и облигации пошагово: доходность, риски.",
            "complex (ru) -> large tier (cloud)",
        )
        ask(
            c,
            PRODUCT,
            "Менің ЖСН 900101300017, аударым неге қабылданбады?",
            "PII (kk, IIN) -> on-prem only, cache bypassed",
        )
        ask(
            c,
            RISK,
            "Compare fixed and floating mortgage rates step by step.",
            "team with allow_external=false -> on-prem even for complex",
        )
        stream(c, PRODUCT, "Қазақстанның астанасы қай қала?")
        usage = c.get("/v1/usage", headers={"Authorization": f"Bearer {PRODUCT}"}).json()
        print("\n== /v1/usage (team product, today UTC)\n ", usage)
        print("\nGrafana: http://localhost:3000  Prometheus: http://localhost:9090")


if __name__ == "__main__":
    main()
