"""Day-count conventions, returned as EXACT rationals (fractions.Fraction).

Definitions follow the 2006 ISDA Definitions, section 4.16, and the ICMA Rule 251
for ACT/ACT (ICMA). Returning a Fraction means `year_fraction` has no rounding
error at all; the tests compare against exact rationals, not tolerances.
"""

from __future__ import annotations

import calendar
from datetime import date
from enum import StrEnum
from fractions import Fraction


class DayCount(StrEnum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    THIRTY_360_US = "30/360"  # ISDA 4.16(f) "Bond Basis"
    THIRTY_E_360 = "30E/360"  # ISDA 4.16(g) "Eurobond Basis"
    THIRTY_E_360_ISDA = "30E/360-ISDA"  # ISDA 4.16(h)


THIRTY_DAY_FAMILY = frozenset({DayCount.THIRTY_360_US, DayCount.THIRTY_E_360, DayCount.THIRTY_E_360_ISDA})


class DayCountError(ValueError):
    """Raised when a day-count fraction is requested with inconsistent inputs."""


def _is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def _thirty_360_days(dc: DayCount, start: date, end: date, termination: date | None) -> int:
    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day
    if dc is DayCount.THIRTY_360_US:
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    elif dc is DayCount.THIRTY_E_360:
        d1 = min(d1, 30)
        d2 = min(d2, 30)
    elif dc is DayCount.THIRTY_E_360_ISDA:
        if _is_month_end(start):
            d1 = 30
        if _is_month_end(end) and not (end == termination and m2 == 2):
            d2 = 30
    else:  # pragma: no cover - guarded by caller
        raise DayCountError(f"{dc} is not a 30/360 convention")
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def day_count_days(dc: DayCount, start: date, end: date, *, termination: date | None = None) -> int:
    """Numerator 'days' under the convention (30/360 days or actual days)."""
    if end < start:
        raise DayCountError(f"end {end} precedes start {start}")
    if dc in THIRTY_DAY_FAMILY:
        return _thirty_360_days(dc, start, end, termination)
    return (end - start).days


def _act_act_isda(start: date, end: date) -> Fraction:
    if start == end:
        return Fraction(0)
    total = Fraction(0)
    cursor = start
    while cursor < end:
        year_end = date(cursor.year + 1, 1, 1)
        segment_end = min(year_end, end)
        basis = 366 if calendar.isleap(cursor.year) else 365
        total += Fraction((segment_end - cursor).days, basis)
        cursor = segment_end
    return total


def year_fraction(
    dc: DayCount,
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    termination: date | None = None,
) -> Fraction:
    """Exact year fraction between `start` and `end` (end >= start).

    ACT/ACT-ICMA requires the regular (notional) coupon period [ref_start, ref_end]
    containing [start, end] and the coupon frequency. Stub periods that span more
    than one notional period are split by `schedule.accrual_fraction`.
    """
    if end < start:
        raise DayCountError(f"end {end} precedes start {start}")
    if dc is DayCount.ACT_360:
        return Fraction((end - start).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((end - start).days, 365)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if dc in THIRTY_DAY_FAMILY:
        return Fraction(_thirty_360_days(dc, start, end, termination), 360)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or frequency is None:
            raise DayCountError("ACT/ACT-ICMA needs ref_start, ref_end and frequency")
        if not (ref_start <= start <= end <= ref_end) or ref_end <= ref_start:
            raise DayCountError(f"[{start}, {end}] is not inside reference period [{ref_start}, {ref_end}]")
        return Fraction((end - start).days, frequency * (ref_end - ref_start).days)
    raise DayCountError(f"unsupported day count {dc!r}")  # pragma: no cover
