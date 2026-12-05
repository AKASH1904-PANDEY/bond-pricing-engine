from __future__ import annotations

from datetime import date

from hypothesis import given
from hypothesis import strategies as st

from bond_pricing.bizdays import BusinessCalendar, add_months, is_month_end
from bond_pricing.bizdays import BusinessDayConvention as B

from .conftest import dates

CAL = BusinessCalendar(holidays=frozenset({date(2026, 12, 25)}))


def test_modified_following_does_not_cross_month_end() -> None:
    sat = date(2026, 1, 31)  # Saturday
    assert CAL.adjust(sat, B.FOLLOWING) == date(2026, 2, 2)
    assert CAL.adjust(sat, B.MODIFIED_FOLLOWING) == date(2026, 1, 30)


def test_modified_preceding_does_not_cross_month_start() -> None:
    sun = date(2026, 3, 1)  # Sunday
    assert CAL.adjust(sun, B.PRECEDING) == date(2026, 2, 27)
    assert CAL.adjust(sun, B.MODIFIED_PRECEDING) == date(2026, 3, 2)


def test_holiday_is_skipped() -> None:
    assert CAL.adjust(date(2026, 12, 25), B.FOLLOWING) == date(2026, 12, 28)
    assert CAL.add_business_days(date(2026, 12, 24), 1) == date(2026, 12, 28)


def test_leap_day_month_arithmetic() -> None:
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 29), 48) == date(2028, 2, 29)
    assert add_months(date(2024, 2, 29), 6, end_of_month=True) == date(2024, 8, 31)
    assert add_months(date(2024, 2, 29), 6, end_of_month=False) == date(2024, 8, 29)
    assert add_months(date(2025, 8, 31), -6) == date(2025, 2, 28)


@given(dates, st.integers(-600, 600))
def test_eom_rule_maps_month_end_to_month_end(d: date, n: int) -> None:
    if is_month_end(d):
        assert is_month_end(add_months(d, n, end_of_month=True))


@given(dates, st.integers(-600, 600))
def test_add_months_never_overshoots_target_month(d: date, n: int) -> None:
    r = add_months(d, n)
    assert (r.year * 12 + r.month) - (d.year * 12 + d.month) == n
    assert r.day <= d.day


@given(dates, st.sampled_from([c for c in B if c is not B.UNADJUSTED]))
def test_adjusted_dates_are_business_days(d: date, conv: B) -> None:
    adj = CAL.adjust(d, conv)
    assert CAL.is_business_day(adj)
    assert abs((adj - d).days) <= 7
    if conv in (B.MODIFIED_FOLLOWING, B.MODIFIED_PRECEDING):
        assert adj.month == d.month
