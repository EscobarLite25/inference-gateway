.PHONY: install lint fmt typecheck test check fetch-traces inspect-traces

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
