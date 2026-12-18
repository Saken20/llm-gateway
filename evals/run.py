"""Gateway evals: cache, PII routing, cost, latency, fallback, rate limits.

    python -m evals.run              # real Ollama (qwen3:1.7b + bge-m3) as on-prem
    python -m evals.run --offline    # fake on-prem + hashed embedder, no models needed

Writes evals/out/eval.json + requests.jsonl, then rebuilds evals/results.md.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import time
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import numpy as np

from evals import harness as h
from evals import report
from evals.workload import Item, build_workload, load_jsonl, make_iin
from llmgw.cache import semantic_guard
from llmgw.config import GatewayConfig
from llmgw.embeddings import HashedEmbedder, UpstreamEmbedder
from llmgw.protocols import Embedder, Upstream
from llmgw.types import ChatCompletionRequest, EmbeddingRequest

KEYS = {"product": "sk-product-demo", "risk": "sk-risk-demo"}
MAX_TOKENS = 160
# qwen3 thinks by default; ollama maps this to think=false. Keeps a 4GB GPU usable.
EXTRA = {"reasoning_effort": "none"}
ROOMY = {"requests_per_s": 1000, "burst": 1000}


def eval_config(cache: bool = True, threshold: float | None = None) -> GatewayConfig:
    patch: dict[str, Any] = {"enabled": cache}
    if threshold is not None:
        patch["semantic_threshold"] = threshold
    cfg = h.base_config(cache=patch)
    # the workload is about routing/cache, not limits: lift them (limits get their own section)
    return h.with_teams(
        cfg,
        {"name": "product", "api_keys": [KEYS["product"]], "rate_limit": ROOMY},
        {"name": "risk", "api_keys": [KEYS["risk"]], "rate_limit": ROOMY, "allow_external": False},
    )


def body(text: str, system: str | None = None, **kw: Any) -> dict[str, Any]:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": text})
    return {"model": "auto", "messages": msgs, "max_tokens": MAX_TOKENS, **EXTRA, **kw}


async def post(gw: h.GW, key: str, payload: dict[str, Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    r = await gw.client.post(
        "/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer {key}"}
    )
    return r, time.perf_counter() - t0


def _content(r: Any) -> str:
    try:
        return str(r.json()["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, ValueError, TypeError):
        return ""


# --- workload -------------------------------------------------------------


async def run_workload(
    items: list[Item], cfg: GatewayConfig, onprem: Upstream, embedder: Embedder | None, label: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cloud = h.fake("cloud", latency_ms=350, per_token_ms=20, failure_rate=0.1, seed=7)
    gw = h.gateway(cfg, {"ollama": onprem, "cloud": cloud.upstream}, embedder)
    rows: list[dict[str, Any]] = []
    origin: dict[str, str] = {}  # answer hash -> group that produced it
    t_start = time.perf_counter()
    for it in items:
        r, dt = await post(gw, KEYS[it.team], body(it.text))
        text = _content(r)
        ahash = hashlib.sha1(text.encode()).hexdigest()[:16]
        cache = r.headers.get("x-llmgw-cache", "")
        if cache == "miss":
            origin.setdefault(ahash, it.group)
        row = {
            **{k: v for k, v in it.dict().items() if k != "secrets"},
            "run": label,
            "status": r.status_code,
            "latency_s": round(dt, 4),
            "model": r.headers.get("x-llmgw-model"),
            "route": r.headers.get("x-llmgw-route"),
            "cache": cache,
            "fallbacks": int(r.headers.get("x-llmgw-fallbacks", 0)),
            "cost_usd": float(r.headers.get("x-llmgw-cost-usd", 0)),
            "answer_hash": ahash,
            "error": r.json().get("error", {}).get("code") if r.status_code >= 400 else None,
        }
        if cache == "semantic":
            row["false_hit"] = origin.get(ahash) not in (None, it.group)
        rows.append(row)
        print(f"  [{label}] {it.idx:3d} {r.status_code} {row['model']} {cache:8s} {dt:6.2f}s")
    wall = time.perf_counter() - t_start

    leaks = _scan_leaks(items, cloud.transport.bodies)
    meta = {
        "wall_s": round(wall, 1),
        "cloud_calls": cloud.stats.chat,
        "cloud_failures_injected": cloud.stats.failures,
        "cloud_bodies": len(cloud.transport.bodies),
        "pii_leaks_in_cloud_traffic": leaks,
        "metric_retries": gw.sample("llmgw_retries_total"),
        "metric_fallbacks": gw.sample("llmgw_fallbacks_total"),
        "metric_cache_saved_usd": gw.sample("llmgw_cache_saved_usd_total"),
        "metric_cache": {
            k: gw.sample("llmgw_cache_lookups_total", result=k)
            for k in ("exact", "semantic", "miss", "bypass")
        },
    }
    await gw.aclose()
    return rows, meta


def _norm(s: str) -> str:
    return re.sub(r"[\s\-()+]", "", s)


def _scan_leaks(items: list[Item], bodies: list[str]) -> int:
    flat = [_norm(json.loads(b)["messages"][-1]["content"]) for b in bodies if b]
    return sum(1 for it in items for s in it.secrets for b in flat if _norm(s) in b)


async def baseline_cost(
    items: list[Item], rows: list[dict[str, Any]], cfg: GatewayConfig
) -> dict[str, float]:
    """Naive setup: every request straight to the cloud API, no cache. Replayed on the fake."""
    cloud = h.fake("cloud")
    price = {m.upstream_model: m.price for m in cfg.models if m.price}
    by_idx = {r["idx"]: r for r in rows}
    tier_matched = all_large = 0.0
    for it in items:
        route = by_idx[it.idx]["route"] or "simple"
        tier = "fake-large" if route.startswith("complex") else "fake-small"
        for model in {tier, "fake-large"}:
            resp = await cloud.upstream.chat(_chat_req(it.text, model))
            u = resp.usage
            assert u is not None
            c = price[model].cost(u.prompt_tokens, u.completion_tokens)
            if model == tier:
                tier_matched += c
            if model == "fake-large":
                all_large += c
    await cloud.upstream.aclose()
    return {"tier_matched_usd": tier_matched, "all_large_usd": all_large}


def _chat_req(text: str, model: str) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate({**body(text), "model": model})


def summarize(rows: list[dict[str, Any]], items: list[Item], cfg: GatewayConfig) -> dict[str, Any]:
    cloud_models = {m.name for m in cfg.models if not cfg.is_onprem(m)}
    ok = [r for r in rows if r["status"] == 200]
    cache = Counter(r["cache"] for r in rows)
    hits = cache["exact"] + cache["semantic"]
    looked = hits + cache["miss"]
    pii = [r for r in rows if r["pii"]]
    clean = [r for r in rows if not r["pii"]]
    flagged = [r for r in rows if r["route"] and "+pii" in r["route"]]
    lat = {"all": h.summary_ms([r["latency_s"] for r in ok])}
    for state in ("exact", "semantic", "miss", "bypass"):
        lat[f"cache={state}"] = h.summary_ms([r["latency_s"] for r in ok if r["cache"] == state])
    for model in sorted({r["model"] for r in ok if r["model"]}):
        sel = [
            r["latency_s"] for r in ok if r["model"] == model and r["cache"] in ("miss", "bypass")
        ]
        lat[f"upstream={model}"] = h.summary_ms(sel)
    return {
        "n": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "errors": dict(Counter(r["error"] for r in rows if r["error"])),
        "by_kind": dict(Counter(it.kind for it in items)),
        "by_lang": dict(Counter(it.lang for it in items)),
        "by_team": dict(Counter(it.team for it in items)),
        "cache": dict(cache),
        "hit_rate": hits / looked if looked else None,
        "served_from_cache": hits / len(rows),
        "semantic_false_hits": sum(1 for r in rows if r.get("false_hit")),
        "models": dict(Counter(r["model"] for r in ok)),
        "onprem_share": sum(1 for r in ok if r["model"] not in cloud_models) / max(1, len(ok)),
        "pii_requests": len(pii),
        "pii_served_external": sum(1 for r in pii if r["model"] in cloud_models),
        "pii_detected": sum(1 for r in pii if r["route"] and "+pii" in r["route"]),
        "false_pii_flags": sum(1 for r in clean if r["route"] and "+pii" in r["route"]),
        "false_pii_flags_on_negatives": sum(1 for r in flagged if r["kind"] == "negative"),
        "negatives": sum(1 for r in rows if r["kind"] == "negative"),
        "served_by_fallback": sum(1 for r in ok if r["fallbacks"] > 0),
        "cost_usd": sum(r["cost_usd"] for r in rows),
        "latency": lat,
    }


# --- labelled pairs: semantic false hits ------------------------------------


async def pair_eval(embedders: dict[str, Embedder]) -> dict[str, Any]:
    pairs = load_jsonl("cache_pairs.jsonl")
    out: dict[str, Any] = {
        "n_pairs": len(pairs),
        "n_equivalent": sum(p["equivalent"] for p in pairs),
    }
    cfg = eval_config()
    thr = cfg.cache.semantic_threshold
    out["threshold"] = thr
    for name, emb in embedders.items():
        onprem, cloud = h.fake("onprem"), h.fake("cloud")
        gw = h.gateway(cfg, {"ollama": onprem.upstream, "cloud": cloud.upstream}, emb)
        sims: list[float] = []
        served: list[bool] = []
        for i, p in enumerate(pairs):
            sys_msg = f"Bank assistant. Case {i}."  # own cache scope per pair
            await post(gw, KEYS["product"], body(p["a"], sys_msg))
            r, _ = await post(gw, KEYS["product"], body(p["b"], sys_msg))
            served.append(r.headers.get("x-llmgw-cache") in ("exact", "semantic"))
            va, vb = (np.asarray(v, dtype=np.float64) for v in await emb.embed([p["a"], p["b"]]))
            sims.append(float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb))))
        await gw.aclose()
        eq = [s for s, p in zip(served, pairs, strict=True) if p["equivalent"]]
        ne = [s for s, p in zip(served, pairs, strict=True) if not p["equivalent"]]
        by_tag = Counter(
            p["tag"] for p, s in zip(pairs, served, strict=True) if s and not p["equivalent"]
        )
        guard_ok = [semantic_guard(p["a"]) == semantic_guard(p["b"]) for p in pairs]
        sweep = []
        for t in (0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98):
            # same rule as the gateway: language and numbers must match too
            hit = [s >= t and same for s, same in zip(sims, guard_ok, strict=True)]
            sweep.append(
                {
                    "threshold": t,
                    "true_hit_rate": _rate(hit, pairs, True),
                    "false_hit_rate": _rate(hit, pairs, False),
                }
            )
        out[name] = {
            "gateway_true_hit_rate": sum(eq) / len(eq),
            "gateway_false_hit_rate": sum(ne) / len(ne),
            "false_hits_by_tag": dict(by_tag),
            "sweep": sweep,
            "sims": [
                {"tag": p["tag"], "equivalent": p["equivalent"], "sim": round(s, 4)}
                for p, s in zip(pairs, sims, strict=True)
            ],
        }
    return out


def _rate(hit: list[bool], pairs: list[dict[str, Any]], equivalent: bool) -> float:
    sel = [x for x, p in zip(hit, pairs, strict=True) if p["equivalent"] is equivalent]
    return sum(sel) / len(sel)


# --- fallback under injected failures (fakes only, deterministic) -----------


async def fallback_eval() -> dict[str, Any]:
    out: dict[str, Any] = {}

    async def scenario(
        name: str,
        n: int,
        text: str,
        onprem_cfg: dict[str, Any],
        cloud_cfg: dict[str, Any],
        key: str = KEYS["product"],
    ) -> None:
        onprem = h.fake("onprem", latency_ms=100, **onprem_cfg)
        cloud = h.fake("cloud", latency_ms=350, **cloud_cfg)
        gw = h.gateway(
            eval_config(cache=False), {"ollama": onprem.upstream, "cloud": cloud.upstream}
        )
        lat: list[float] = []
        codes: Counter[int] = Counter()
        models: Counter[str] = Counter()
        fb = 0
        for i in range(n):
            r, dt = await post(gw, key, body(f"{text} #{i}"))
            lat.append(dt)
            codes[r.status_code] += 1
            fb += int(r.headers.get("x-llmgw-fallbacks", 0)) > 0
            models[r.headers.get("x-llmgw-model", "-")] += 1
        out[name] = {
            "requests": n,
            "status": dict(codes),
            "success_rate": codes[200] / n,
            "served_by_fallback": fb,
            "models": dict(models),
            "cloud_calls": cloud.stats.chat,
            "onprem_calls": onprem.stats.chat,
            "retries": gw.sample("llmgw_retries_total"),
            "latency": h.summary_ms(lat),
        }
        await gw.aclose()

    big = "Compare fixed and floating mortgage rates step by step"
    small = "What are the bank's working hours on Saturday?"
    await scenario("cloud_flaky_30pct", 100, big, {}, {"failure_rate": 0.3, "seed": 1})
    await scenario("cloud_down", 40, big, {}, {"down": True})
    await scenario("onprem_down_simple", 30, small, {"down": True}, {})
    iin = make_iin(random.Random(3))
    await scenario(
        "onprem_down_pii", 10, f"My IIN is {iin}, why was my transfer declined?", {"down": True}, {}
    )
    await scenario("onprem_down_risk_team", 10, small, {"down": True}, {}, key=KEYS["risk"])
    return out


# --- rate limits and budget -----------------------------------------------


async def limits_eval() -> dict[str, Any]:
    cfg = h.with_teams(
        h.base_config(cache={"enabled": False}),
        {
            "name": "teamcap",
            "api_keys": ["sk-a", "sk-b", "sk-c"],
            "rate_limit": {"requests_per_s": 10, "burst": 20},
            "key_rate_limit": {"requests_per_s": 5, "burst": 10},
        },
        {"name": "tiny", "api_keys": ["sk-tiny"], "rate_limit": ROOMY, "daily_token_budget": 300},
    )
    product = next(t for t in cfg.teams if t.name == "product")
    onprem, cloud = h.fake("onprem"), h.fake("cloud")
    gw = h.gateway(cfg, {"ollama": onprem.upstream, "cloud": cloud.upstream})

    async def burst(keys: list[str], n_each: int) -> Counter[int]:
        rs = await asyncio.gather(
            *(post(gw, k, body(f"limit test {k} {i}")) for k in keys for i in range(n_each))
        )
        return Counter(r.status_code for r, _ in rs)

    out: dict[str, Any] = {}
    kb = product.key_rate_limit
    assert kb is not None
    c1 = await burst([KEYS["product"]], 30)
    out["key_burst"] = {"sent": 30, "expected_ok": kb.burst, "ok": c1[200], "rejected": c1[429]}
    await asyncio.sleep(2.0)
    refill = min(kb.burst, int(kb.requests_per_s * 2.0))
    c2 = await burst([KEYS["product"]], 30)
    out["key_refill_2s"] = {"sent": 30, "expected_ok": refill, "ok": c2[200], "rejected": c2[429]}
    c3 = await burst(["sk-a", "sk-b", "sk-c"], 10)
    out["team_burst_3_keys"] = {"sent": 30, "expected_ok": 20, "ok": c3[200], "rejected": c3[429]}

    r429 = None
    sent = 0
    for i in range(50):
        r, _ = await post(gw, "sk-tiny", body(f"budget test {i}"))
        sent += 1
        if r.status_code == 429:
            r429 = r
            break
    usage = (await gw.client.get("/v1/usage", headers={"Authorization": "Bearer sk-tiny"})).json()
    used = int(usage["prompt_tokens"] + usage["completion_tokens"])
    out["daily_budget"] = {
        "budget": 300,
        "admitted": sent - (1 if r429 is not None else 0),
        "tokens_used_at_rejection": used,
        "overshoot_tokens": used - 300,
        "status": r429.status_code if r429 is not None else None,
        "code": r429.json()["error"]["code"] if r429 is not None else None,
        "retry_after_s": int(r429.headers.get("retry-after", 0)) if r429 is not None else None,
        "seconds_to_utc_midnight": gw.app.state.gateway.accountant.seconds_to_midnight(),
    }
    out["metric_rate_limited"] = {
        "rate": gw.sample("llmgw_rate_limited_total", reason="rate"),
        "budget": gw.sample("llmgw_rate_limited_total", reason="budget"),
    }
    await gw.aclose()
    return out


# --- main -----------------------------------------------------------------


async def warmup(onprem: Upstream) -> None:
    await onprem.chat(_chat_req("hi", "qwen3:1.7b"))
    await onprem.embeddings(EmbeddingRequest(model="bge-m3", input=["warmup"]))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offline", action="store_true", help="fake on-prem + hashed embedder")
    ap.add_argument("--alt-thresholds", nargs="*", type=float, default=[0.92])
    ap.add_argument("--only", nargs="*", default=None, help="workload pairs fallback limits")
    a = ap.parse_args()
    parts = set(a.only or ["workload", "pairs", "fallback", "limits"])
    h.OUT.mkdir(exist_ok=True)

    ollama = None if a.offline else await h.ollama_available()
    if not a.offline and ollama is None:
        raise SystemExit(f"Ollama not reachable at {h.OLLAMA_URL} (use --offline)")
    prev = json.loads((h.OUT / "eval.json").read_text("utf-8")) if a.only else {}
    res: dict[str, Any] = {
        **prev,
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "mode": "offline-fakes" if a.offline else "ollama",
        "ollama": ollama,
        "machine": h.machine_info(),
        "seed": a.seed,
    }

    def onprem_and_embedders() -> tuple[Upstream, dict[str, Embedder]]:
        if a.offline:
            return h.fake("onprem", latency_ms=300, per_token_ms=10).upstream, {
                "hashed": HashedEmbedder()
            }
        up = h.ollama_upstream()
        return up, {"bge-m3": UpstreamEmbedder(up, "bge-m3"), "hashed": HashedEmbedder()}

    if "workload" in parts:
        items = build_workload(a.n, a.seed)
        cfg_a, cfg_b = eval_config(cache=True), eval_config(cache=False)
        # fresh upstreams per run: closing a gateway closes its upstream clients
        onprem, embs = onprem_and_embedders()
        if not a.offline:
            await warmup(onprem)
        emb_name, emb = next(iter(embs.items()))
        rows_a, meta_a = await run_workload(items, cfg_a, onprem, emb, "gateway")
        onprem, embs = onprem_and_embedders()
        rows_b, meta_b = await run_workload(items, cfg_b, onprem, None, "no-cache")
        alt_rows: list[dict[str, Any]] = []
        variants = []
        for thr in a.alt_thresholds:
            onprem, embs = onprem_and_embedders()
            cfg_t = eval_config(cache=True, threshold=thr)
            rows_t, _ = await run_workload(items, cfg_t, onprem, embs[emb_name], f"thr={thr}")
            alt_rows += rows_t
            variants.append({"threshold": thr, **summarize(rows_t, items, cfg_t)})
        base = await baseline_cost(items, rows_a, cfg_a)
        res["workload"] = {
            "embedder": emb_name,
            "threshold": cfg_a.cache.semantic_threshold,
            "max_tokens": MAX_TOKENS,
            "gateway": {**summarize(rows_a, items, cfg_a), **meta_a},
            "no_cache": {**summarize(rows_b, items, cfg_b), **meta_b},
            "threshold_variants": variants,
            "baseline": base,
        }
        with (h.OUT / "requests.jsonl").open("w", encoding="utf-8") as f:
            for r in rows_a + rows_b + alt_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if "pairs" in parts:
        _, embs = onprem_and_embedders()
        res["pairs"] = await pair_eval(embs)
    if "fallback" in parts:
        res["fallback"] = await fallback_eval()
    if "limits" in parts:
        res["limits"] = await limits_eval()

    (h.OUT / "eval.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    report.write()
    print("wrote", h.OUT / "eval.json", "and evals/results.md")


if __name__ == "__main__":
    asyncio.run(main())
