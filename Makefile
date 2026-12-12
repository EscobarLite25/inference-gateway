.PHONY: install lint fmt typecheck test check fetch-traces inspect-traces fake-replicas build-traces

install:
	uv sync

lint:
	uv run ruff check .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

test:
	uv run pytest -q

check: lint typecheck test

fetch-traces:
	bash scripts/fetch_traces.sh

inspect-traces:
	uv run python -m replay.inspect_traces data/raw/lmcache-agentic-traces/data

N ?= 4
PORT ?= 8100
fake-replicas:
	uv run python -m fakevllm --replicas $(N) --port $(PORT) $(ARGS)

build-traces:
	uv run python -m replay.traces
