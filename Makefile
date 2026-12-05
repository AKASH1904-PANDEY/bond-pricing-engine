IMAGE ?= yubi-bond-pricing:1.0.0
PY    := .venv/bin/python

.PHONY: run build run-local setup test bench price lint lock clean

## One command: build the pinned image and run checks + tests + sample pricing + benchmark.
run: build
	mkdir -p out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE)

build:
	docker build -t $(IMAGE) .

## Same pipeline without Docker (needs uv; uses the committed uv.lock).
setup:
	uv sync --frozen --extra dev

run-local: setup
	PYTHONPATH=src PYTHON=$(PY) bash scripts/run_all.sh

test: setup
	$(PY) -m pytest

lint: setup
	$(PY) -m ruff check src tests && $(PY) -m mypy

price: setup
	PYTHONPATH=src $(PY) -m bond_pricing price --bonds data/sample_bonds.json \
		--ticks data/sample_ticks.csv --trades data/sample_trades.csv --out out

bench: setup
	PYTHONPATH=src $(PY) -m bond_pricing bench --n 2000 --out out

## Re-resolve pins (only when intentionally upgrading).
lock:
	uv lock && uv export --frozen --extra dev --no-emit-project --format requirements-txt -o requirements.txt

clean:
	rm -rf out .pytest_cache .mypy_cache .ruff_cache .hypothesis
