"""Projection of the remaining cash flows of a bond as seen from a settlement date."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction

from .curve import ZeroCurve
from .models import CouponType, TermSheet
from .precision import HUNDRED, ZERO, to_decimal
from .schedule import Schedule, ScheduleError, accrual_fraction


class CashFlowError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CashFlow:
    payment_date: date
    accrual_end: date
    amount: Decimal  # per 100 face (coupon + any redemption)
    periods: Fraction  # exact exponent n_i: coupon periods from settlement to accrual_end


@dataclass(frozen=True, slots=True)
class ProjectedBond:
    bond_id: str
    settlement: date
    frequency: int
    flows: tuple[CashFlow, ...]
    accrued: Decimal  # per 100 face
    current_coupon_rate: Decimal  # annual rate applied to the current period
    next_coupon_date: date
    warnings: tuple[str, ...] = ()


def _floating_rates(
    ts: TermSheet,
    schedule: Schedule,
    first_idx: int,
    index_curve: ZeroCurve,
    fixing: Decimal | None,
) -> tuple[dict[int, Decimal], list[str]]:
    """Annual coupon rate per future period: forward(index) + margin; current period uses fixing."""
    rates: dict[int, Decimal] = {}
    warnings: list[str] = []
    periods = schedule.periods
    for i in range(first_idx, len(periods)):
        p = periods[i]
        if i == first_idx and fixing is not None:
            rates[i] = fixing + ts.quoted_margin
            continue
        start = periods[i - 1].payment_date if i > 0 else p.accrual_start
        if start < index_curve.as_of:
            # Current period fixed in the past but no fixing supplied: project from curve date.
            warnings.append(f"no fixing for current period of {ts.bond_id}; projected from curve")
            start = index_curve.as_of
        tau = to_decimal(p.accrual_fraction)
        if p.payment_date <= start or tau <= 0:
            rates[i] = (fixing or ZERO) + ts.quoted_margin
            continue
        rates[i] = index_curve.simple_forward(start, p.payment_date, tau) + ts.quoted_margin
    return rates, warnings


def project(
    ts: TermSheet,
    schedule: Schedule,
    settlement: date,
    *,
    index_curve: ZeroCurve | None = None,
    fixing: Decimal | None = None,
) -> ProjectedBond:
    """Cash flows strictly after `settlement` (a coupon dated ON settlement belongs to the seller)."""
    try:
        k = schedule.period_index_for(settlement)
    except ScheduleError as exc:
        raise CashFlowError(str(exc)) from exc
    periods = schedule.periods
    warnings: list[str] = []

    if ts.coupon_type is CouponType.FLOATING:
        if index_curve is None:
            raise CashFlowError(f"{ts.bond_id}: FLOATING bond needs an index curve")
        rates, warnings = _floating_rates(ts, schedule, k, index_curve, fixing)
    else:
        rates = {i: ts.coupon_rate for i in range(k, len(periods))}

    redemption = ts.redemption_pct
    flows: list[CashFlow] = []
    # Only the FIRST remaining period needs a grid walk: every later period runs
    # between two consecutive grid dates and therefore spans exactly 1 notional period
    # (property-tested against the full walk in tests/test_schedule.py).
    n0 = schedule.notional_periods(settlement, periods[k].accrual_end)
    for i in range(k, len(periods)):
        p = periods[i]
        n = n0 + (i - k)
        amount = HUNDRED * rates[i] * to_decimal(p.accrual_fraction)
        if i == len(periods) - 1:
            amount += redemption
        flows.append(CashFlow(p.payment_date, p.accrual_end, amount, n))

    current = periods[k]
    if ts.coupon_type is CouponType.ZERO or settlement == current.accrual_start:
        accrued = ZERO
    else:
        frac = accrual_fraction(ts, current.accrual_start, settlement)
        accrued = HUNDRED * rates[k] * to_decimal(frac)

    return ProjectedBond(
        bond_id=ts.bond_id,
        settlement=settlement,
        frequency=ts.frequency,
        flows=tuple(flows),
        accrued=accrued,
        current_coupon_rate=rates[k],
        next_coupon_date=current.payment_date,
        warnings=tuple(warnings),
    )
