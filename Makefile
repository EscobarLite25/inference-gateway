.PHONY: install lint fmt typecheck test check fetch-traces inspect-traces fake-replicas build-traces \
        gateway experiment e0 requirements kaggle-bundle notebooks dashboard monitor monitor-down \
        vllm-up vllm-status vllm-down measure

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

# gateway in front of the 4 replicas started by `make fake-replicas`
POLICY ?= round_robin
GW_PORT ?= 9400
REPLICAS ?= --replica http://127.0.0.1:8100 --replica http://127.0.0.1:8101 \
            --replica http://127.0.0.1:8102 --replica http://127.0.0.1:8103
gateway:
	uv run python -m gateway --port $(GW_PORT) --policy $(POLICY) $(REPLICAS)

# make experiment CFG=experiments/configs/e3_session_hash_fake.yaml
experiment:
	uv run python -m experiments.run $(CFG)

e0:
	uv run python -m experiments.e0_overhead

# regenerate requirements*.txt from uv.lock (after changing pyproject.toml and running `uv lock`)
requirements:
	echo "# Generated from uv.lock by 'make requirements'; edit pyproject.toml instead" > requirements.txt
	uv export --no-hashes --no-dev --no-emit-project --format requirements-txt --quiet | grep -v '^ *#' >> requirements.txt
	echo "# Generated from uv.lock by 'make requirements'; edit pyproject.toml instead" > requirements-dev.txt
	echo "-r requirements.txt" >> requirements-dev.txt
	uv export --no-hashes --only-dev --no-emit-project --format requirements-txt --quiet | grep -v '^ *#' >> requirements-dev.txt

# phase 7: package the committed code for Kaggle, and rebuild the notebook from its source
kaggle-bundle:
	scripts/make_kaggle_bundle.sh

notebooks:
	python3 scripts/py2ipynb.py notebooks/src/kaggle_sanity.py notebooks/kaggle_sanity.ipynb
	python3 scripts/py2ipynb.py notebooks/src/kaggle_phase7.py notebooks/kaggle_phase7.ipynb

# one page with every result: results/dashboard.html
dashboard:
	uv run python -m experiments.dashboard

# live monitoring (Docker): Grafana http://localhost:3300, Prometheus http://localhost:9490
monitor:
	docker compose -f deploy/monitoring/docker-compose.yml up -d
	@echo "Grafana: http://localhost:3300   Prometheus: http://localhost:9490"

monitor-down:
	docker compose -f deploy/monitoring/docker-compose.yml down

# your own GPUs (docs/running-on-your-gpus.md): one vLLM server per GPU, then check one
vllm-up:
	bash scripts/vllm_servers.sh start

vllm-status:
	bash scripts/vllm_servers.sh status

vllm-down:
	bash scripts/vllm_servers.sh stop

# make measure URL=http://localhost:8000 [ONLY="flags decode"]
URL ?= http://localhost:8000
measure:
	uv run python -m experiments.measure $(URL) $(if $(ONLY),--only $(ONLY))
