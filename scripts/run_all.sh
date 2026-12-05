#!/usr/bin/env bash
# End-to-end pipeline executed by `make run` (inside Docker) and `make run-local`.
# Inputs can be overridden to price out-of-sample data:
#   BONDS=... TICKS=... TRADES=... BENCH_N=... OUT=...
set -euo pipefail

BONDS="${BONDS:-data/sample_bonds.json}"
TICKS="${TICKS:-data/sample_ticks.csv}"
TRADES="${TRADES:-data/sample_trades.csv}"
BENCH_N="${BENCH_N:-2000}"
OUT="${OUT:-out}"
PY="${PYTHON:-python}"

start=$(date +%s)
echo "=== [1/4] static checks: ruff + mypy --strict ==="
"$PY" -m ruff check src tests
"$PY" -m mypy

echo "=== [2/4] test suite: unit + invariant (property-based) + edge/adversarial ==="
"$PY" -m pytest

echo "=== [3/4] sample evaluation pricing ==="
"$PY" -m bond_pricing price --bonds "$BONDS" --ticks "$TICKS" --trades "$TRADES" --out "$OUT"

echo "=== [4/4] benchmark (${BENCH_N} bonds) ==="
"$PY" -m bond_pricing bench --n "$BENCH_N" --out "$OUT"

echo "=== done in $(( $(date +%s) - start ))s | artifacts: ${OUT}/results.json ${OUT}/results.csv ${OUT}/benchmark.json ==="
