"""Business-day calendar, business-day conventions and month arithmetic."""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum


class BusinessDayConvention(StrEnum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


@dataclass(frozen=True, slots=True)
class BusinessCalendar:
    """Weekend set (Mon=0 .. Sun=6) plus an explicit holiday set."""

    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _roll(self, d: date, step: int) -> date:
        # A calendar with every weekday as weekend would loop forever; bound it.
        for _ in range(366):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ValueError("calendar has no business day within one year")

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention is BusinessDayConvention.UNADJUSTED:
            return d
        if convention is BusinessDayConvention.FOLLOWING:
            return self._roll(d, 1)
        if convention is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING:
            rolled = self._roll(d, 1)
            return rolled if rolled.month == d.month else self._roll(d, -1)
        if convention is BusinessDayConvention.MODIFIED_PRECEDING:
            rolled = self._roll(d, -1)
            return rolled if rolled.month == d.month else self._roll(d, 1)
        raise ValueError(f"unknown convention {convention!r}")  # pragma: no cover

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        while remaining:
            d += timedelta(days=step)
            if self.is_business_day(d):
                remaining -= 1
        return d


_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def days_in_month(year: int, month: int) -> int:
    """Hot path (called per grid step): table lookup instead of calendar.monthrange."""
    if month == 2 and calendar.isleap(year):
        return 29
    return _DAYS_IN_MONTH[month - 1]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, *, end_of_month: bool = False) -> date:
    """Shift `d` by `months`, clamping to the last valid day of the target month.

    With `end_of_month=True` and `d` on a month end, the result is the target
    month's last day (e.g. 2024-02-29 +6M -> 2024-08-31, 2023-04-30 +1M -> 2023-05-31).
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    last = days_in_month(year, month)
    if end_of_month and is_month_end(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))
