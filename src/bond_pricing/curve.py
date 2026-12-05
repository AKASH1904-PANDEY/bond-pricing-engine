"""Zero-coupon yield curve.

Convention: continuously-compounded zero rates, time measured ACT/365F from the
curve date, LINEAR interpolation in zero rate, FLAT extrapolation at both ends.
Linear-in-rate is chosen for transparency/defensibility; it does not guarantee
smooth forwards (documented trade-off; monotone-convex would be the upgrade).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from .bizdays import add_months
from .daycount import DayCount, year_fraction
from .precision import ONE, ZERO, to_decimal

_TENOR_RE = re.compile(r"^(\d{1,3})([DWMY])$")


class CurveError(ValueError):
    pass


def tenor_to_date(as_of: date, tenor: str) -> date:
    match = _TENOR_RE.match(tenor.strip().upper())
    if not match:
        raise CurveError(f"bad tenor {tenor!r}; expected e.g. 1D, 2W, 6M, 10Y")
    n, unit = int(match.group(1)), match.group(2)
    if n == 0:
        raise CurveError("tenor must be positive")
    if unit == "D":
        return as_of + timedelta(days=n)
    if unit == "W":
        return as_of + timedelta(weeks=n)
    if unit == "M":
        return add_months(as_of, n)
    return add_months(as_of, 12 * n)


@dataclass(frozen=True, slots=True)
class ZeroCurve:
    curve_id: str
    as_of: date
    times: tuple[Decimal, ...]  # strictly increasing, > 0
    rates: tuple[Decimal, ...]

    @classmethod
    def from_tenors(cls, curve_id: str, as_of: date, points: dict[str, Decimal]) -> ZeroCurve:
        if not points:
            raise CurveError(f"curve {curve_id} has no points")
        pairs = sorted(
            (to_decimal(year_fraction(DayCount.ACT_365F, as_of, tenor_to_date(as_of, t))), r)
            for t, r in points.items()
        )
        times = tuple(p[0] for p in pairs)
        if len(set(times)) != len(times):
            raise CurveError(f"curve {curve_id} has duplicate tenors mapping to the same date")
        return cls(curve_id, as_of, times, tuple(p[1] for p in pairs))

    def time(self, d: date) -> Decimal:
        if d < self.as_of:
            raise CurveError(f"date {d} precedes curve date {self.as_of}")
        return to_decimal(year_fraction(DayCount.ACT_365F, self.as_of, d))

    def zero_rate(self, t: Decimal) -> Decimal:
        times, rates = self.times, self.rates
        if t <= times[0]:
            return rates[0]
        if t >= times[-1]:
            return rates[-1]
        i = bisect_right(times, t)
        t0, t1 = times[i - 1], times[i]
        r0, r1 = rates[i - 1], rates[i]
        return r0 + (r1 - r0) * (t - t0) / (t1 - t0)

    def discount_factor(self, d: date, spread: Decimal = ZERO) -> Decimal:
        t = self.time(d)
        if t == 0:
            return ONE
        return (-(self.zero_rate(t) + spread) * t).exp()

    def simple_forward(self, start: date, end: date, accrual: Decimal) -> Decimal:
        """Simple forward rate over [start, end] such that 1 + F*accrual = DF(s)/DF(e)."""
        if accrual <= 0:
            raise CurveError("accrual must be positive")
        return (self.discount_factor(start) / self.discount_factor(end) - ONE) / accrual
