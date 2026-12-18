# llmgw: LLM gateway for on-prem and cloud models

An OpenAI-compatible gateway that sits between internal apps and LLMs. It decides where each
request may go (on-prem or an external API), caches answers, enforces per-team limits and
budgets, counts tokens and money, and exports everything to Prometheus/Grafana.
Built for the Kazakhstan setting: kk/ru/en text, IIN and KZ phone numbers in the PII filter.

## Problem

Banks and public-sector teams in KZ usually run a model on their own hardware and also
use external APIs for harder tasks. Without a shared entry point every team wires its own
client, and the same problems show up again and again:

- customer data (IIN, phone, card number) ends up in a prompt to an external provider;
- nobody knows which team spent how much, and there are no limits;
- the same FAQ question is paid for hundreds of times;
- when a provider goes down, every app fails in its own way.

## What it does

- **OpenAI-compatible API**: `/v1/chat/completions` (with SSE streaming), `/v1/embeddings`,
  `/v1/models`. Any OpenAI SDK works by changing `base_url`. API keys map to teams.
- **Backends from YAML**: on-prem (Ollama, vLLM) and external OpenAI-compatible providers.
  Logical model names (`local-small`, `cloud-large`) hide the upstream names.
- **Rule routing**: `model: auto` picks the small or large tier from prompt length, turn
  count, code blocks and kk/ru/en "complex task" markers. PII, sensitive terms or a team
  with `allow_external: false` restrict the chain to on-prem models.
- **Resilience**: retries with backoff, then the next model in the chain; one circuit
  breaker per backend. Streams fall back only before the first chunk.
- **Cache**: exact match first, then semantic match on the last user turn (bge-m3
  embeddings, or an offline hashed embedder). Scoped per team, model, context, language
  and numbers. TTL and a size cap per scope.
- **Limits and accounting**: token buckets per key and per team (atomic Lua in Redis), a
  soft daily token budget, and token and cost accounting per request from the price table.
  `GET /v1/usage` shows today's counters.
- **PII filter**: IIN (with checksum), KZ phones, emails, and cards (Luhn), plus
  kk/ru/en sensitive terms ("зарплата", "жалақы", "passport"...). Matches force on-prem.
- **Observability**: Prometheus `/metrics`, a provisioned Grafana dashboard (17 panels) and
  JSON logs with a request id.

## Architecture

```mermaid
flowchart LR
    apps["Internal apps / OpenAI SDK"] -->|"Bearer key"| api

    subgraph gw["llmgw (FastAPI)"]
        api["auth: key -> team"] --> lim["rate limit + daily budget"]
        lim --> pii["PII filter kk/ru/en"]
        pii --> router["rule router"]
        router --> cache["cache: exact -> semantic"]
        cache --> runner["fallback runner: retries + circuit breakers"]
        runner --> acc["token + cost accounting"]
    end

    runner --> onprem["on-prem: Ollama / vLLM<br/>qwen3:1.7b, bge-m3"]
    runner --> ext["external OpenAI-compatible API"]
    lim <--> redis[("Redis")]
    cache <--> redis
    acc <--> redis
    gw -->|"/metrics"| prom["Prometheus"] --> graf["Grafana"]
```

Request flow for `POST /v1/chat/completions`:

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant R as Redis
    participant O as On-prem model
    participant X as External API

    C->>G: chat request + API key
    G->>R: key bucket, team bucket, tokens used today
    alt over limit or budget
        G-->>C: 429 + Retry-After
    end
    G->>G: PII scan -> route (tier, chain, on-prem only?)
    alt no PII and cacheable
        G->>R: exact key, then semantic lookup
        R-->>G: hit -> answer replayed (JSON or SSE)
    end
    G->>X: try 1st model in chain (if allowed)
    X--xG: 503 / timeout -> retry, breaker counts it
    G->>O: next model in chain
    O-->>G: answer + usage
    G->>R: store in cache (first-choice answers only), add usage + cost
    G-->>C: answer + x-llmgw-model / route / cache / cost headers
```

## Results

All numbers come from `python -m evals.run` and `python -m evals.load` on one laptop
(AMD CPU with 12 threads, 6 GB RAM, RTX 3050 Laptop 4 GB) with real Ollama 0.40.22 running
qwen3:1.7b and bge-m3. The external provider is a local fake with placeholder prices.
Full tables, setup and caveats are in [evals/results.md](evals/results.md).

Workload: 200 synthetic chat requests (ru 92 / kk 60 / en 48; 120 FAQ with repeats and
paraphrases, 30 complex, 30 with PII, 20 tricky non-PII numbers), two teams, cloud fake
at 350 ms + 20 ms/token with 10% injected 503s.

| what | result |
|---|---|
| cache hit rate, (exact+semantic)/(exact+semantic+miss) | **53.5%** (79 exact, 12 semantic, 79 miss); 45.5% of all requests served from cache |
| semantic false hits, 23 labelled near-duplicates (open/close, Sat/Sun, USD/EUR, other language) | **0%** at threshold 0.96 (paraphrase recall 11.8%); 26% at 0.92 |
| PII requests answered by an external model | **0 of 30**; 0 planted values found in external traffic; 0 of 20 hard negatives flagged |
| cost vs "every request to the per-tier cloud model, no cache" | **-64.9%** (routing alone -41.9%); placeholder prices, on-prem counted as $0 |
| latency p50 / p95, exact hit vs miss | 2.8 / 8.1 ms vs 1459 / 2499 ms (miss = qwen3:1.7b on the 3050) |
| latency p50 over the workload, cache on vs off | 878 ms vs 1461 ms |
| 30% injected cloud failures, 100 complex requests | 100% answered; 81 via the on-prem fallback, because the breaker opened and kept the cloud out |
| cloud fully down, 40 requests | 100% answered; cloud called 3 times, then the breaker kept traffic away |
| rate limits: key burst 10, refill after 2 s, team cap 20 over 3 keys | admitted 10 / 10 / 20, exactly as configured |
| gateway overhead p50, 1 client, instant upstream | 1.8 ms (cache off), 3.0 ms (cache miss path), 1.9 ms total on an exact hit |
| throughput, single process, fake upstream 50 ms | 264 req/s on misses at 50 clients (CPU-bound), ~530 req/s on exact hits |

![eval charts](evals/eval_charts.png)

*Charts from the eval run (matplotlib), not the Grafana dashboard.*

Grafana dashboard screenshot: docs screenshot TODO. Run `docker compose up -d`, then
`python scripts/demo.py` and `python -m evals.load --skip-ollama` against it for some
traffic, open http://localhost:3000 and save the screenshot as `evals/grafana.png`.

Demo GIF: TODO. Record `python scripts/demo.py` (about a minute).

## Run it

### Docker (gateway, fake cloud, Redis, Prometheus, Grafana)

Ollama runs on the host by default (the GPU is easier to use there):

```bash
ollama pull qwen3:1.7b && ollama pull bge-m3
cp .env.example .env
docker compose up -d --build      # or: make up
python scripts/demo.py            # or: make demo
```

| service | url |
|---|---|
| gateway | http://localhost:8080 |
| Grafana (anonymous viewer, dashboard set as home) | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| fake external provider | http://localhost:9101 |

To run Ollama in a container instead, use `make up-gpu` (`--profile ollama`) and set
`OLLAMA_BASE_URL=http://ollama:11434/v1` in `.env`.

### Without Docker

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,eval]"
make fake-cloud     # terminal 1: fake external provider on :9101
make dev            # terminal 2: gateway on :8080, in-memory fakeredis
make demo
```

No Ollama? Set `CACHE_EMBEDDING_MODEL=hashed` and the semantic cache uses the offline
embedder. Chat requests then fall back to the cloud fake, but PII requests fail with 502/503
(on purpose).

### Tests, lint, evals

```bash
make test     # pytest, coverage gate 60% (currently ~96%)
make lint     # ruff check + ruff format --check + mypy --strict
make eval     # python -m evals.run (needs Ollama; --offline = fakes only)
make load     # python -m evals.load (--skip-ollama for fakes only)
```

### Calling it

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-product-demo")
r = client.chat.completions.with_raw_response.create(
    model="auto",  # or small / large / local-small / cloud-large
    messages=[{"role": "user", "content": "Как заблокировать карту?"}],
)
print(r.headers["x-llmgw-model"], r.headers["x-llmgw-route"], r.headers["x-llmgw-cache"])
print(r.parse().choices[0].message.content)
```

Response headers: `x-llmgw-model`, `x-llmgw-route` (`simple`, `complex`, `tier`, `explicit`,
plus `+pii` / `+onprem-only`), `x-llmgw-cache` (`exact`, `semantic`, `miss`, `bypass`),
`x-llmgw-fallbacks`, `x-llmgw-cost-usd` (non-stream), `x-request-id`.
`Cache-Control: no-cache` skips the cache for one request.

Errors use the OpenAI shape: 401 `invalid_api_key`, 404 `model_not_found`,
429 `rate_limit_exceeded` / `insufficient_quota` with `Retry-After`,
403 `sensitive_data_external` (PII sent to an external embedding model), 502/503 when no
allowed upstream answered.

## Configuration

Everything lives in [config/gateway.yaml](config/gateway.yaml); `${VAR:-default}` is
expanded from the environment.

```yaml
routing:
  tiers:
    small: [local-small, cloud-small]   # on-prem first, cloud as fallback
    large: [cloud-large, local-small]
  pii_external_fallback: false          # PII never leaves on-prem
  retry: {max_attempts: 2, backoff_s: 0.2}
  breaker: {failure_threshold: 3, reset_timeout_s: 30}
cache:
  semantic_threshold: 0.96
  embedding_model: ${CACHE_EMBEDDING_MODEL:-local-embed}   # bge-m3, or "hashed"
teams:
  - name: risk
    api_keys: ["sk-risk-demo"]          # plain demo keys or "sha256:<hex>"
    allow_external: false
    rate_limit: {requests_per_s: 5, burst: 10}
    daily_token_budget: 200000
```

Prices are per 1M input/output tokens per model. The cloud prices in the repo are
examples for the fake provider; replace them with your contract prices.

## Metrics

`llmgw_requests_total{endpoint,team,model,status}`, `llmgw_request_duration_seconds{endpoint,cache}`,
`llmgw_ttft_seconds`, `llmgw_upstream_duration_seconds`, `llmgw_tokens_total`,
`llmgw_cost_usd_total`, `llmgw_cache_lookups_total{result}`, `llmgw_cache_saved_usd_total`,
`llmgw_cache_saved_tokens_total`, `llmgw_route_decisions_total{reason,tier}`,
`llmgw_fallbacks_total`, `llmgw_retries_total`, `llmgw_upstream_errors_total`,
`llmgw_circuit_state`, `llmgw_rate_limited_total{team,reason}`, `llmgw_pii_detections_total`,
`llmgw_team_tokens_today`, `llmgw_dependency_errors_total`.

Label values are bounded: unknown client model names are recorded as `unknown`, teams come
from config, and route reasons are a small fixed set.

## Why it's built this way

- **PII skips the cache.** Two prompts that differ only in an IIN embed almost the same, so a
  semantic hit could hand one customer's answer to another.
- **The semantic cache is conservative (0.96) and also matches language and numbers.** On the
  labelled pairs bge-m3 gives near-duplicates with a different meaning (open/close, Saturday/
  Sunday) up to 0.957, while 15 of 17 real paraphrases score below 0.96. No threshold
  separates them well, so the default prefers no wrong answers over more hits. The first
  eval run, before the language check, answered 7 questions with a cached answer in another
  language (bge-m3 is multilingual). Since then the script (kk / other Cyrillic / Latin) and
  the exact numbers are part of the semantic scope.
- **Only first-choice answers are cached.** Answers from a fallback model or a broken stream
  are not stored, so an outage can't fill the cache with second-best answers.
- **`temperature` not set counts as cacheable.** An explicit temperature above
  `cache.max_temperature` skips the cache.
- **Fail open on Redis.** If Redis is down, rate limits, budget, accounting and cache are
  skipped (and counted in `llmgw_dependency_errors_total`) instead of failing every request.
  Routing and the PII check don't depend on Redis, so the safety rules still hold.
- **Soft daily budget, reset at UTC midnight.** The request that crosses the line still
  finishes; the next one gets 429 with `Retry-After` = seconds to midnight. In the eval the
  overshoot was 8 tokens on a 300-token budget.
- **Breakers per process, one per backend.** Simple and good enough for one replica. With
  many replicas each one learns about an outage on its own (3 failures each).
- **Brute-force semantic search per scope.** Fine up to about 1k entries per scope (the cap);
  past that it should be a vector index (Redis Search / pgvector).
- **Hit rate = (exact + semantic) / (exact + semantic + miss).** Bypassed requests (PII,
  no-cache) are left out because the cache never had a chance.
- **Saved cost is priced with the model that produced the cached answer**, not the model
  that would have answered now.
- **The large tier's on-prem fallback is qwen3:1.7b**, the only chat model that fits next to
  bge-m3 on a 4 GB GPU. Complex answers get worse when the cloud is down, but they don't fail.
- **`pii_external_fallback` is opt-in.** When enabled, maskable PII (IIN/phone/email/card)
  may go to the cloud as placeholders after every on-prem model has failed. Sensitive
  terms never leave on-prem.
- **Embedding models are never rerouted.** A different embedding model would produce vectors
  from another space, so PII sent to an external embedding model gets 403.
- **Usage when the upstream doesn't send it** is estimated at about 4 characters per token
  and marked `usage=estimated` in logs. Ollama 0.40 does send a usage chunk when
  `stream_options.include_usage` is set, and qwen3's thinking comes back in a separate
  `reasoning` field, which is passed through as is.

## Limits and what's next

- The semantic layer barely helps on short FAQs at a safe threshold (12 of 91 hits). Next:
  check candidates with a cross-encoder reranker, or map questions to canonical intents.
- Routing is rules (length, markers), not a trained classifier. A small classifier trained on
  real traffic labels would route better.
- The PII filter is regex + checksums: no names or addresses. NER for kk/ru is the next step.
- Breaker state and the semantic index live per process and per Redis key; multi-replica
  setups need shared breaker state.
- The load test runs in one process with fakeredis; real Redis, uvicorn workers and network
  will change the numbers. The external provider is a fake.
- Auth is static API keys (plain or sha256). No OIDC or per-key scopes yet.

## Layout

```
src/llmgw/        app.py (FastAPI, composition root), gateway.py, router.py, cache.py,
                  embeddings.py, limits.py, resilience.py, pii.py, metrics.py, config.py,
                  upstream/ (OpenAI-compatible client + fake provider)
config/           gateway.yaml
deploy/           prometheus.yml, grafana/ (datasource, dashboard provisioning, llmgw.json)
evals/            data/ (workload, PII templates, labelled cache pairs), run.py, load.py,
                  report.py, results.md, eval_charts.png, out/ (raw json)
scripts/demo.py   feature walkthrough against a running gateway
tests/            unit + end-to-end over HTTP with fake upstreams and fakeredis
```

All data is synthetic. Demo keys in the config are not secrets.
