# High-Precision Bond Pricing Engine

Yubi Engineering Campus Challenge, Problem 1. This is a deterministic `Decimal` bond pricing engine. It covers fixed, floating and zero-coupon bonds, seven day-count conventions, stub periods, business-day and month-end rolls, and market-data ingestion that handles stale, missing and out-of-order ticks. It reports clean/dirty/accrued, YTM, duration, convexity, DV01 and price elasticity.

## One command

```bash
make run
```

This builds the pinned image (`python:3.13.18-slim-trixie`, hash-locked dependencies) and runs four stages:

1. Static checks: `ruff` and `mypy --strict`
2. The test suite: 106 tests (unit, Hypothesis property/invariant, edge and adversarial cases)
3. Pricing of the sample evaluation data in `data/`
4. A 2,000-bond latency and throughput benchmark

Artifacts are written to `out/` (`results.json`, `results.csv`, `benchmark.json`). The full pipeline takes about 20 s after the image build.

Without Docker, `make run-local` runs the identical pipeline from `uv.lock` (requires [uv](https://docs.astral.sh/uv/)).

### Pricing your own (out-of-sample) data

```bash
docker run --rm -v "$PWD/my:/app/my:ro" -v "$PWD/out:/app/out" \
  -e BONDS=my/bonds.json -e TICKS=my/ticks.csv -e TRADES=my/trades.csv yubi-bond-pricing:1.0.0
# or directly:
PYTHONPATH=src python -m bond_pricing price --bonds my/bonds.json --ticks my/ticks.csv --out out
```

## Execution flow

```
bonds.json ──► io.load_bonds ──► TermSheet (pydantic, frozen, Decimal-only) ──┐   bad sheet → per-bond error row
ticks.csv  ──► MarketDataStore.ingest ── validate → order by (ts, seq) → reject future-dated
                │                        malformed / duplicate / out-of-order are counted, never fatal
                ▼
engine.resolve (per bond): fresh yield quote ▸ fresh clean-price quote ▸ curve + z-spread ▸ error
                │   stale quotes fall through with a warning; FRNs get index curve + valid fixing
                ▼
PricingJob (immutable, picklable) ──► price_jobs (serial or ProcessPool, order-preserving)
                │
   schedule.generate_schedule   backward roll from maturity, front stubs, EOM, BDC-adjusted payments
   cashflows.project            remaining flows + exact exponents n_i (Fraction) + accrued
   analytics.YieldModel         one-pass S0/S1/S2 → price, dP/dy, d²P/dy², Newton YTM
   pricing._result              quantize dirty & accrued, then clean = dirty − accrued (exact parity)
                ▼
out/results.json · results.csv (+ demand elasticity from trades.csv)
```

## Module map (`src/bond_pricing/`)

| Module | Responsibility |
|---|---|
| `precision.py` | Single decimal context: 34 digits, `ROUND_HALF_EVEN`, traps on NaN/÷0/overflow; reporting quanta |
| `daycount.py` | ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA, 30/360, 30E/360, 30E/360-ISDA as **exact `Fraction`s** |
| `bizdays.py` | Weekend and holiday calendar; FOLLOWING, MODIFIED_FOLLOWING, PRECEDING, MODIFIED_PRECEDING; EOM month arithmetic |
| `models.py` | Pydantic `TermSheet`, `MarketTick`, which reject floats, NaN/Inf, unknown fields and inconsistent terms |
| `schedule.py` | Coupon schedule, stubs, notional-period grid anchored at maturity |
| `curve.py` | Zero curve (continuous compounding, ACT/365F, linear-in-rate, flat extrapolation), forwards |
| `market_data.py` | Arrival-order-independent tick store, staleness and missing-data policy, curve assembly |
| `cashflows.py` | Projection of remaining flows (fixed / FRN forward projection / zero), accrued interest |
| `analytics.py` | Yield model, analytic risk measures, safeguarded Newton solver |
| `elasticity.py` | Price-yield elasticity (point and arc); demand price elasticity (log-log OLS) |
| `engine.py` | Source resolution, failure isolation, parallel batch |
| `benchmark.py`, `cli.py`, `io.py` | Benchmark runner, CLI, Decimal-safe file I/O |

## Input formats

**`bonds.json`**: `{"as_of": "<ISO-8601 with offset>", "bonds": [TermSheet, ...]}`. Key fields:

- `coupon_type` (`FIXED|FLOATING|ZERO`), `issue_date`, `maturity_date`, `coupon_rate`, `frequency` (1/2/4/12)
- `day_count`, `business_day_convention`, `end_of_month`, `first_coupon_date` (stub), `holidays`, `settlement_days`
- FRN only: `index_curve_id`, `quoted_margin`
- Curve fallback: `discount_curve_id`, `z_spread`

Rates are decimal fractions (`0.071` = 7.10%). JSON numbers are parsed straight to `Decimal`.

**`ticks.csv`**: `kind,key,value,timestamp,seq,source`, where `kind` is one of:

- `ZERO_RATE` (key `CURVE:TENOR`)
- `BOND_YIELD`
- `BOND_CLEAN_PRICE` (per 100 face)
- `INDEX_FIXING`

Timestamps must carry a UTC offset.

**`trades.csv`** (optional): `bond_id,price,quantity`. Used to estimate the demand price elasticity.

## Outputs (per bond, prices per 100 face)

The output fields are: `clean_price`, `accrued_interest`, `dirty_price`, `ytm`, `macaulay_duration`, `modified_duration`, `convexity`, `dv01`, `price_yield_elasticity`, `next_coupon_date`, `source`, `solver_iterations`, `warnings`, and `demand` (if trades are supplied).

## Other targets

`make test`, `make lint`, `make price`, `make bench`, `make lock` (re-resolve pins deliberately), `make clean`.
