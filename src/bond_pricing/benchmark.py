"""Benchmark runner: seeded synthetic multi-bond workload, per-bond latency percentiles
(perf_counter_ns) and batch throughput, serial and multi-process.

The workload is RANDOM (seeded), not a fixture: tenors 0.3-30y, all frequencies,
all day counts, random issue dates (=> random stubs), random yields in [-1%, 15%].
"""

from __future__ import annotations

import decimal
import os
import platform
import random
import sys
import time
from collections.abc import Callable
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import pydantic

from .bizdays import BusinessDayConvention
from .daycount import DayCount
from .engine import PricingJob, price_jobs
from .models import CouponType, TermSheet
from .precision import PRECISION
from .pricing import BondPricer

FREQS = (1, 2, 4, 12)
DCS = tuple(DayCount)


def synthetic_bonds(n: int, seed: int, settlement: date) -> list[tuple[TermSheet, Decimal]]:
    rng = random.Random(seed)
    out: list[tuple[TermSheet, Decimal]] = []
    for i in range(n):
        issue = settlement - timedelta(days=rng.randint(1, 3650))
        maturity = settlement + timedelta(days=rng.randint(100, 30 * 365))
        zero = rng.random() < 0.1
        ts = TermSheet(
            bond_id=f"SYN{i:06d}",
            coupon_type=CouponType.ZERO if zero else CouponType.FIXED,
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=Decimal(0) if zero else Decimal(rng.randint(25, 1200)) / Decimal(10_000),
            frequency=rng.choice(FREQS),
            day_count=rng.choice(DCS),
            business_day_convention=rng.choice(tuple(BusinessDayConvention)),
            end_of_month=rng.random() < 0.5,
        )
        y = Decimal(rng.randint(-100, 1500)) / Decimal(10_000)
        out.append((ts, y))
    return out


def _percentiles(samples_ns: list[int]) -> dict[str, float]:
    s = sorted(samples_ns)

    def pct(p: float) -> float:  # nearest-rank percentile
        k = max(0, min(len(s) - 1, int(-(-p * len(s) // 100)) - 1))
        return s[k] / 1_000

    return {
        "p50_us": round(pct(50), 1),
        "p95_us": round(pct(95), 1),
        "p99_us": round(pct(99), 1),
        "max_us": round(s[-1] / 1_000, 1),
        "mean_us": round(sum(s) / len(s) / 1_000, 1),
    }


def _time_each(items: list[Any], fn: Callable[[Any], Any]) -> tuple[list[int], float]:
    lat: list[int] = []
    t0 = time.perf_counter()
    for it in items:
        s = time.perf_counter_ns()
        fn(it)
        lat.append(time.perf_counter_ns() - s)
    return lat, time.perf_counter() - t0


def environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count(),
        "pydantic": pydantic.VERSION,
        "decimal_precision_digits": PRECISION,
        # Only the C accelerator exposes __libmpdec_version__ (both report module "decimal").
        "decimal_backend": f"libmpdec {decimal.__libmpdec_version__}"
        if hasattr(decimal, "__libmpdec_version__")
        else "_pydecimal (pure Python)",
    }


def run_benchmark(n: int = 2000, seed: int = 20261205, workers: int | None = None) -> dict[str, Any]:
    settlement = date(2026, 12, 7)
    workload = synthetic_bonds(n, seed, settlement)
    pricers = [(BondPricer(ts), y) for ts, y in workload]

    # Warm-up (imports, caches) excluded from measurement.
    for p, y in pricers[:20]:
        p.from_yield(settlement, y)

    # 1) price-from-yield: projection + valuation + full risk set
    lat_y, wall_y = _time_each(pricers, lambda py: py[0].from_yield(settlement, py[1]))
    # 2) full round trip: clean price -> YTM (Newton) -> risk set
    cleans = [p.from_yield(settlement, y).clean_price for p, y in pricers]
    lat_p, wall_p = _time_each(
        list(zip(pricers, cleans, strict=True)),
        lambda pc: pc[0][0].from_clean_price(settlement, pc[1]),
    )
    # 3) cold path incl. schedule generation, serial vs multi-process batch
    jobs = [PricingJob(ts, settlement, "CLEAN_PRICE", c) for (ts, _), c in zip(workload, cleans, strict=True)]
    t0 = time.perf_counter()
    serial = price_jobs(jobs, workers=1)
    wall_serial = time.perf_counter() - t0
    w = workers or (os.cpu_count() or 1)
    t0 = time.perf_counter()
    parallel = price_jobs(jobs, workers=w)
    wall_par = time.perf_counter() - t0
    identical = [r.to_dict() for r in serial] == [r.to_dict() for r in parallel]

    return {
        "environment": environment(),
        "workload": {"bonds": n, "seed": seed, "settlement": settlement.isoformat()},
        "price_from_yield": {**_percentiles(lat_y), "throughput_bonds_per_s": round(n / wall_y)},
        "ytm_round_trip": {**_percentiles(lat_p), "throughput_bonds_per_s": round(n / wall_p)},
        "batch_cold_serial": {
            "wall_s": round(wall_serial, 3),
            "throughput_bonds_per_s": round(n / wall_serial),
        },
        "batch_cold_parallel": {
            "workers": w,
            "wall_s": round(wall_par, 3),
            "throughput_bonds_per_s": round(n / wall_par),
            "speedup_vs_serial": round(wall_serial / wall_par, 2),
            "results_identical_to_serial": identical,
        },
    }
