PY ?= python
COMPOSE ?= docker compose

.PHONY: install up up-gpu down logs test lint fmt fake-cloud dev eval load demo

install:
	$(PY) -m pip install -e ".[dev,eval]"

# gateway + fake cloud + redis + prometheus + grafana; Ollama expected on the host
up:
	$(COMPOSE) up -d --build

# same, with Ollama in a container (set OLLAMA_BASE_URL=http://ollama:11434/v1 in .env)
up-gpu:
	$(COMPOSE) --profile ollama up -d --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f gateway

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy

fmt:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

# local run without docker: `make fake-cloud` in one shell, `make dev` in another
fake-cloud:
	$(PY) -m llmgw.upstream.fake --port 9101 --config '{"name":"cloud","latency_ms":350,"per_token_ms":20}'

dev:
	LLMGW_USE_FAKEREDIS=true $(PY) -m llmgw

eval:
	$(PY) -m evals.run

load:
	$(PY) -m evals.load

demo:
	$(PY) scripts/demo.py
