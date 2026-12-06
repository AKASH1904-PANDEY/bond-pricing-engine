**Problem Number & Title:** Problem 1 - High-Precision Bond Pricing Engine
**Candidate Name:** Akash Pandey
**Institution & Roll Identifier:** VIT-AP University | 23BCE8752
**GitHub Repository Link:** https://github.com/AKASH1904-PANDEY/bond-pricing-engine.git
**Target Commit Hash:** a7c7871

## 1. Problem Definition
Price a mixed bond book deterministically from noisy market data. The engine returns clean, dirty, accrued, YTM, duration, convexity and elasticity. It must have no float drift, and no single bad input may abort the batch.

## 2. Solution Approach with Use Case
A desk prices its book at 17:00 IST. Term sheets are validated individually, so a bad one becomes an error row. Ticks enter a store that rejects future-dated and malformed data. Each bond then resolves to a source: fresh yield, else fresh clean price, else curve plus z-spread; stale quotes fall through with a warning. Resolving is stateful and stays serial; pricing is pure and runs in parallel, giving determinism without locks.

## 3. User Interface Design
The CLI is `python -m bond_pricing price --bonds --ticks [--trades] --out` plus `bench --n`. It reads JSON (parsed as Decimal) and CSV, and writes `results.json`/`.csv` with metrics, warnings, errors and ingest counts. The library API is `BondPricer.from_yield / from_clean_price / from_curve`.

## 4. System Architecture & Technical Approach
- **Precision:** one decimal context (34 digits, HALF_EVEN, traps on). Day counts, seven conventions including ICMA and 30E/360-ISDA, are exact `Fraction`s.
- **Schedule:** coupon dates are `maturity − k·P`, computed from maturity (stepwise rolling drifts 31→28). Stubs fall at the front; payments are business-day-adjusted.
- **Valuation:** P(y)=Σ CFᵢ(1+y/f)^(−nᵢ), with nᵢ the exact fractional period count to each flow. One pass yields S₀, S₁, S₂, giving price, derivatives, duration, convexity and DV01 analytically.
- **YTM:** Newton with a lazy bracket. Because P is convex and decreasing, iterates converge monotonically. Mean 6.9 iterations, max 21.
- **FRN:** coupons are curve forwards plus margin.
- **Elasticity:** price-yield elasticity ε=−D_mod·y, analytic plus arc. Demand elasticity comes from log-log OLS on (price, quantity) trades.

## 5. Invariants, Concurrency & Edge Conditions
106 tests; seeded Hypothesis generates random term sheets.

- **Parity:** `clean+accrued==dirty` holds exactly. Rounding all three values separately broke parity for 21% of bonds, so clean is derived by subtraction.
- **Price-yield behaviour:** price strictly decreases in yield. Analytic derivatives match finite differences. Yield round-trips; par bonds price at 100 within 1e-25.
- **Reference checks:** an FRN prices at par at reset, results match a closed-form annuity, and day counts match exact ISDA values.
- **Schedules:** contiguous; ICMA regular periods equal exactly 1/f; stubs, Feb-29 and EOM rolls covered.
- **Market data:** final state is identical under any arrival permutation. Stale, missing, future-dated and malformed ticks are handled.
- **Concurrency:** parallel output equals serial output, and failures stay isolated per bond.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** 2 vCPU Xeon 2.10 GHz, 7 GB RAM, Linux, CPython 3.13.18, libmpdec 4.0.0.
- **Workload:** 2,000 seeded random bonds (0.3–30y, all frequencies and day counts, yields −1% to 15%), timed with `perf_counter_ns` after warm-up.

| Path | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|
| Yield→risk | 239 µs | 1.24 ms | 1.58 ms | 2,632/s |
| Price→YTM→risk | 829 µs | 3.10 ms | 4.30 ms | 893/s |
| Cold batch, 2 procs | | | | 1,363/s |

The tail comes from 30y monthly bonds (360 flows). The full pipeline runs in 16 s.

## 7. Trade-Off Analysis & Scalability Limits
- **Decimal versus float:** exact but slow; upgrade is a float fast path with Decimal audit.
- **Curve:** linear zero rates give kinked forwards; upgrade is monotone-convex.
- **At 10× throughput:** Decimal loops saturate CPUs, and the serial resolver becomes the bottleneck. Remedy: long-lived workers sharded by bond_id, schedules cached by term-sheet hash, and vectorized risk.
- **At 10× data:** the in-memory tick store is the bottleneck. Remedy: Kafka partitioned by key using the same max-ordering, with Redis snapshots.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic). Each issue was reproduced and fixed with a regression test.

1. Assumed `model_validate_json` preserves Decimal digits. It actually parses through float, turning `0.1000000000000000000000001` into `0.1`. Fix: `parse_float=Decimal` and reject floats.
2. ICMA notional periods were anchored at each period end. A clamped Feb-28 end then rolled back to Jan-28, so a regular period accrued 30/372 instead of 1/12. Hypothesis caught it; the grid is now anchored at maturity.
3. A textbook price quoted from memory was wrong; an independent recomputation confirmed the engine.
4. The API accepted a negative clean price because the dirty price stayed positive. A guard now rejects it.
5. The Dockerfile used an unpinned `docker/dockerfile:1` frontend; it was removed.
