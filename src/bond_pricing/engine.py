"""Batch orchestration: resolve market inputs per bond, price, isolate failures.

Two phases:
  1. RESOLVE (single process, cheap): pick the pricing source for each bond from the
     market-data store -> fresh yield quote > fresh clean-price quote > curve + z-spread.
     Stale quotes fall through to the next source with a warning; nothing usable
     produces a per-bond error row (a bad bond never aborts the batch).
  2. PRICE (pure, CPU-bound): jobs are immutable & picklable, so they can be fanned
     out across processes; output order always equals input order (deterministic).
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Literal

from .bizdays import BusinessCalendar
from .curve import ZeroCurve
from .market_data import MarketDataError, MarketDataStore
from .models import CouponType, TermSheet, TickKind
from .pricing import BondPricer, PricingResult
from .schedule import ScheduleError, generate_schedule

Method = Literal["YIELD", "CLEAN_PRICE", "CURVE"]
FIXING_GRACE = timedelta(days=5)


@dataclass(frozen=True, slots=True)
class PricingJob:
    term_sheet: TermSheet
    settlement: date
    method: Method
    quote: Decimal | None = None
    discount_curve: ZeroCurve | None = None
    index_curve: ZeroCurve | None = None
    fixing: Decimal | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BondError:
    bond_id: str
    stage: str
    error_type: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bond_id": self.bond_id,
            "stage": self.stage,
            "error_type": self.error_type,
            "message": self.message,
        }


Outcome = PricingResult | BondError


def settlement_date(ts: TermSheet, trade_date: date) -> date:
    cal = BusinessCalendar(holidays=frozenset(ts.holidays))
    return cal.add_business_days(trade_date, ts.settlement_days)


def resolve(ts: TermSheet, store: MarketDataStore) -> PricingJob | BondError:
    settle = settlement_date(ts, store.as_of.date())
    warnings: list[str] = []
    index_curve: ZeroCurve | None = None
    fixing: Decimal | None = None
    try:
        if ts.coupon_type is CouponType.FLOATING:
            assert ts.index_curve_id is not None  # guaranteed by TermSheet validation
            index_curve, w = store.curve(ts.index_curve_id)
            warnings += w
            fixing, w = _current_fixing(ts, store, settle)
            warnings += w
    except MarketDataError as exc:
        return BondError(ts.bond_id, "resolve", type(exc).__name__, str(exc))

    quote_sources: tuple[tuple[TickKind, Method], ...] = (
        (TickKind.BOND_YIELD, "YIELD"),
        (TickKind.BOND_CLEAN_PRICE, "CLEAN_PRICE"),
    )
    for kind, method in quote_sources:
        tick = store.latest(kind, ts.bond_id)
        if tick is None:
            continue
        if store.is_stale(tick):
            warnings.append(f"stale {kind.value} ignored (ts {tick.timestamp.isoformat()})")
            continue
        return PricingJob(
            ts,
            settle,
            method,
            tick.value,
            None,
            index_curve,
            fixing,
            tuple(warnings),
        )

    if ts.discount_curve_id:
        try:
            curve, w = store.curve(ts.discount_curve_id)
        except MarketDataError as exc:
            return BondError(ts.bond_id, "resolve", type(exc).__name__, str(exc))
        warnings += w
        return PricingJob(ts, settle, "CURVE", None, curve, index_curve, fixing, tuple(warnings))

    reason = "; ".join(warnings) or "no yield/price quote and no discount_curve_id"
    return BondError(ts.bond_id, "resolve", "MissingMarketDataError", reason)


def _current_fixing(ts: TermSheet, store: MarketDataStore, settle: date) -> tuple[Decimal | None, list[str]]:
    """A fixing is valid for the current period only if it was published on/after
    (period start - grace). Older fixings belong to an earlier period and are ignored."""
    assert ts.index_curve_id is not None
    tick = store.latest(TickKind.INDEX_FIXING, ts.index_curve_id)
    if tick is None:
        return None, [f"no fixing for {ts.index_curve_id}; current coupon projected"]
    sched = generate_schedule(ts)
    try:
        period = sched.periods[sched.period_index_for(settle)]
    except ScheduleError:
        return None, []
    if tick.timestamp.date() < period.accrual_start - FIXING_GRACE:
        return None, [f"fixing {tick.timestamp.date()} predates current period; ignored"]
    return tick.value, []


def price_job(job: PricingJob) -> Outcome:
    try:
        pricer = BondPricer(job.term_sheet)
        kw: dict[str, Any] = {"index_curve": job.index_curve, "fixing": job.fixing}
        if job.method == "YIELD":
            assert job.quote is not None
            res = pricer.from_yield(job.settlement, job.quote, **kw)
        elif job.method == "CLEAN_PRICE":
            assert job.quote is not None
            res = pricer.from_clean_price(job.settlement, job.quote, **kw)
        else:
            assert job.discount_curve is not None
            res = pricer.from_curve(
                job.settlement, job.discount_curve, z_spread=job.term_sheet.z_spread, **kw
            )
    except (ValueError, ArithmeticError, LookupError) as exc:
        return BondError(job.term_sheet.bond_id, "price", type(exc).__name__, str(exc))
    if job.warnings:
        res = _with_warnings(res, job.warnings)
    return res


def _with_warnings(res: PricingResult, extra: tuple[str, ...]) -> PricingResult:
    return replace(res, warnings=extra + res.warnings)


def _price_chunk(jobs: Sequence[PricingJob]) -> list[Outcome]:
    return [price_job(j) for j in jobs]


def price_jobs(jobs: Sequence[PricingJob], workers: int = 1) -> list[Outcome]:
    if workers <= 1 or len(jobs) < 2 * workers:
        return _price_chunk(jobs)
    size = -(-len(jobs) // (workers * 4))  # ~4 chunks per worker for load balance
    chunks = [jobs[i : i + size] for i in range(0, len(jobs), size)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_price_chunk, chunks))  # map preserves order
    return [r for chunk in results for r in chunk]


def price_portfolio(bonds: Sequence[TermSheet], store: MarketDataStore, workers: int = 1) -> list[Outcome]:
    resolved = [resolve(ts, store) for ts in bonds]
    jobs = [r for r in resolved if isinstance(r, PricingJob)]
    priced = iter(price_jobs(jobs, workers))
    return [next(priced) if isinstance(r, PricingJob) else r for r in resolved]
