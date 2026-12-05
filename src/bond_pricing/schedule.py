"""Cash-flow schedule generation.

Algorithm (market standard, ICMA/ISDA): coupon dates are generated BACKWARD from
maturity, each as `maturity - k * (12/f) months` computed from the anchor (never by
iterating from the previous date, which drifts: 31-Aug -> 28-Feb -> 28-Aug ...).
Any irregular period therefore falls at the FRONT (short or long first stub).

Accrual uses unadjusted dates; payments are rolled by the business-day convention.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from fractions import Fraction

from .bizdays import BusinessCalendar, add_months
from .daycount import DayCount, day_count_days, year_fraction
from .models import CouponType, TermSheet


class ScheduleError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool
    accrual_fraction: Fraction  # year fraction used for the coupon amount


@dataclass(frozen=True, slots=True)
class Schedule:
    bond_id: str
    periods: tuple[CouponPeriod, ...]
    months_per_period: int
    frequency: int
    end_of_month: bool
    day_count: DayCount
    maturity: date
    maturity_payment_date: date

    def period_index_for(self, settlement: date) -> int:
        """Index of the period with accrual_start <= settlement < accrual_end.

        Binary search: O(log n). Raises if settlement is outside [issue, maturity).
        """
        periods = self.periods
        if not periods or settlement < periods[0].accrual_start:
            raise ScheduleError(f"settlement {settlement} precedes issue date")
        if settlement >= periods[-1].accrual_end:
            raise ScheduleError(f"settlement {settlement} is on/after maturity {self.maturity}")
        lo, hi = 0, len(periods) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if periods[mid].accrual_end <= settlement:
                lo = mid + 1
            else:
                hi = mid
        return lo

    # ---- fractional period counting on the notional grid ---------------------------------

    def notional_periods(self, start: date, end: date) -> Fraction:
        """Exact number of (fractional) coupon periods between start and end.

        Walks the notional regular grid g(k) = maturity - k * (12/f) months, i.e. the
        SAME anchor the schedule is rolled from. Each notional period contributes
        (days covered) / (days in notional period), with 'days' measured by the bond's
        day-count numerator (actual or 30/360). A regular period counts exactly 1.
        """
        if end < start:
            raise ScheduleError(f"end {end} precedes start {start}")
        return _walk_grid(
            start,
            end,
            self.maturity,
            self.months_per_period,
            self.end_of_month,
            lambda a, b: day_count_days(self.day_count, a, b, termination=self.maturity),
        )


def _actual_days(a: date, b: date) -> int:
    return (b - a).days


def _walk_grid(
    start: date,
    end: date,
    anchor: date,
    months: int,
    eom: bool,
    days: Callable[[date, date], int],
) -> Fraction:
    """Sum over notional periods [g(k+1), g(k)] of |overlap with [start, end]| / |period|.

    NOTE: the grid must be anchored at the schedule anchor (maturity), not at `end`.
    Anchoring at a clamped date (e.g. 28-Feb produced from a 29th) would roll back to
    the 28th of the previous month instead of the real coupon date (the 29th).
    """
    if end <= start:
        return Fraction(0)

    def g(k: int) -> date:
        return add_months(anchor, -k * months, end_of_month=eom)

    month_gap = (anchor.year * 12 + anchor.month) - (end.year * 12 + end.month)
    k = month_gap // months - 1
    while g(k) < end:
        k -= 1
    while g(k + 1) >= end:
        k += 1
    # Invariant: g(k+1) < end <= g(k)
    total = Fraction(0)
    hi = end
    while hi > start:
        lo, top = g(k + 1), g(k)
        denom = days(lo, top)
        if denom <= 0:
            raise ScheduleError(f"degenerate notional period {lo}..{top}")
        total += Fraction(days(max(start, lo), hi), denom)
        hi = lo
        k += 1
    return total


def accrual_fraction(ts: TermSheet, start: date, end: date) -> Fraction:
    """Year fraction for accrual from `start` to `end` under the bond's convention."""
    if ts.day_count is DayCount.ACT_ACT_ICMA:
        grid = _walk_grid(start, end, ts.maturity_date, ts.months_per_period, ts.end_of_month, _actual_days)
        return grid / ts.frequency
    return year_fraction(ts.day_count, start, end, termination=ts.maturity_date)


def generate_schedule(ts: TermSheet) -> Schedule:
    cal = BusinessCalendar(holidays=frozenset(ts.holidays))
    m = ts.months_per_period
    eom = ts.end_of_month
    maturity = ts.maturity_date

    if ts.coupon_type is CouponType.ZERO:
        boundaries = [ts.issue_date, maturity]
    else:
        stop = ts.first_coupon_date or ts.issue_date
        rolled: list[date] = [maturity]
        k = 1
        while True:
            d = add_months(maturity, -k * m, end_of_month=eom)
            if d <= stop:
                if ts.first_coupon_date is not None:
                    if d != ts.first_coupon_date:
                        raise ScheduleError(
                            f"first_coupon_date {ts.first_coupon_date} is not on the coupon "
                            f"grid rolled back from maturity {maturity} (nearest {d})"
                        )
                    rolled.append(d)
                break
            rolled.append(d)
            k += 1
            if k > 12 * 200:  # pragma: no cover - 200y bound, defensive
                raise ScheduleError("schedule exceeds 200 years")
        boundaries = [ts.issue_date, *reversed(rolled)]
        # Drop a duplicated issue date (issue exactly on the grid without first_coupon_date).
        if boundaries[1] == boundaries[0]:  # pragma: no cover - loop stops at d <= issue
            boundaries.pop(0)

    periods: list[CouponPeriod] = []
    for i, (start, end) in enumerate(itertools.pairwise(boundaries)):
        is_stub = (
            ts.coupon_type is not CouponType.ZERO
            and i == 0
            and _walk_grid(start, end, maturity, m, eom, _actual_days) != 1
        )
        periods.append(
            CouponPeriod(
                accrual_start=start,
                accrual_end=end,
                payment_date=cal.adjust(end, ts.business_day_convention),
                is_stub=is_stub,
                accrual_fraction=(
                    Fraction(0)
                    if ts.coupon_type is CouponType.ZERO
                    else Fraction(1, ts.frequency)
                    if i > 0 and ts.day_count is DayCount.ACT_ACT_ICMA  # regular: exactly 1/f
                    else accrual_fraction(ts, start, end)
                ),
            )
        )

    return Schedule(
        bond_id=ts.bond_id,
        periods=tuple(periods),
        months_per_period=m,
        frequency=ts.frequency,
        end_of_month=eom,
        day_count=ts.day_count,
        maturity=maturity,
        maturity_payment_date=periods[-1].payment_date,
    )
