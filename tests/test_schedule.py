from __future__ import annotations

import itertools
from datetime import date
from fractions import Fraction

import pytest
from hypothesis import given

from bond_pricing.bizdays import BusinessCalendar, BusinessDayConvention, is_month_end
from bond_pricing.daycount import DayCount
from bond_pricing.models import CouponType, TermSheet
from bond_pricing.schedule import ScheduleError, generate_schedule

from .conftest import make_ts, term_sheets


@given(term_sheets())
def test_schedule_structural_invariants(ts: TermSheet) -> None:
    s = generate_schedule(ts)
    p = s.periods
    assert p[0].accrual_start == ts.issue_date
    assert p[-1].accrual_end == ts.maturity_date
    for a, b in itertools.pairwise(p):
        assert a.accrual_end == b.accrual_start  # contiguous, no gaps/overlaps
        assert a.accrual_start < a.accrual_end
        assert a.payment_date <= b.payment_date  # payments ordered
    assert sum(1 for x in p if x.is_stub) <= 1 and not any(x.is_stub for x in p[1:])
    if ts.business_day_convention is not BusinessDayConvention.UNADJUSTED:
        cal = BusinessCalendar()
        assert all(cal.is_business_day(x.payment_date) for x in p)
    if ts.coupon_type is CouponType.ZERO:
        assert len(p) == 1


@given(term_sheets(allow_zero=False))
def test_icma_regular_periods_accrue_exactly_one_over_f(ts: TermSheet) -> None:
    ts = ts.model_copy(update={"day_count": DayCount.ACT_ACT_ICMA})
    s = generate_schedule(ts)
    for x in s.periods:
        if not x.is_stub:
            assert x.accrual_fraction == Fraction(1, ts.frequency)
    # Total accrual == notional periods / f, exactly (stub included).
    total = sum((x.accrual_fraction for x in s.periods), Fraction(0))
    assert total == s.notional_periods(ts.issue_date, ts.maturity_date) / ts.frequency


def test_no_day_drift_when_rolling_from_month_end_without_eom() -> None:
    # Iterative rolling would drift 31-Aug -> 28-Feb -> 28-Aug. Anchored rolling must not.
    ts = make_ts(issue_date=date(2025, 8, 31), maturity_date=date(2030, 8, 31), end_of_month=False)
    ends = [p.accrual_end for p in generate_schedule(ts).periods]
    assert all(d.day == 31 for d in ends if d.month == 8)
    assert all(d.day in (28, 29) for d in ends if d.month == 2)


def test_eom_rule_keeps_every_coupon_on_month_end_including_feb29() -> None:
    ts = make_ts(issue_date=date(2024, 2, 29), maturity_date=date(2032, 2, 29), end_of_month=True)
    ends = [p.accrual_end for p in generate_schedule(ts).periods]
    assert all(is_month_end(d) for d in ends)
    assert date(2028, 2, 29) in ends and date(2027, 2, 28) in ends and date(2031, 8, 31) in ends


def test_short_front_stub() -> None:
    ts = make_ts(issue_date=date(2024, 3, 1), maturity_date=date(2029, 1, 15))
    s = generate_schedule(ts)
    first = s.periods[0]
    assert first.is_stub and first.accrual_end == date(2024, 7, 15)
    # ICMA stub: 136 actual days / (2 * 182 days of notional period 15-Jan..15-Jul)
    assert first.accrual_fraction == Fraction(136, 2 * 182)


def test_long_front_stub_spans_two_notional_periods() -> None:
    ts = make_ts(
        issue_date=date(2025, 11, 20),
        first_coupon_date=date(2026, 6, 30),
        maturity_date=date(2031, 12, 31),
        end_of_month=True,
    )
    s = generate_schedule(ts)
    first = s.periods[0]
    assert first.is_stub and first.accrual_start == date(2025, 11, 20)
    # notional grid: 2025-06-30 | 2025-12-31 | 2026-06-30
    expected = Fraction(41, 2 * 184) + Fraction(181, 2 * 181)
    assert first.accrual_fraction == expected
    assert s.notional_periods(first.accrual_start, first.accrual_end) == expected * 2


def test_first_coupon_off_grid_is_rejected() -> None:
    ts = make_ts(first_coupon_date=date(2024, 6, 1))
    with pytest.raises(ScheduleError, match="not on the coupon grid"):
        generate_schedule(ts)


def test_payment_dates_rolled_but_accrual_unadjusted() -> None:
    ts = make_ts(
        issue_date=date(2025, 5, 31),
        maturity_date=date(2027, 5, 31),
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        end_of_month=True,
    )
    s = generate_schedule(ts)
    may26 = next(p for p in s.periods if p.accrual_end == date(2026, 5, 31))  # Sunday
    assert may26.payment_date == date(2026, 5, 29)  # MF rolls back to Friday


def test_settlement_lookup_boundaries() -> None:
    s = generate_schedule(make_ts())
    assert s.period_index_for(date(2024, 1, 15)) == 0
    assert s.period_index_for(date(2024, 7, 15)) == 1  # coupon date starts next period
    with pytest.raises(ScheduleError):
        s.period_index_for(date(2034, 1, 15))  # on maturity: nothing left to price
    with pytest.raises(ScheduleError):
        s.period_index_for(date(2023, 1, 1))


@given(term_sheets())
def test_every_period_after_the_first_spans_exactly_one_notional_period(ts: TermSheet) -> None:
    """Justifies the O(1) exponent increment n_{i+1} = n_i + 1 used in cash-flow projection."""
    s = generate_schedule(ts)
    for p in s.periods[1:]:
        assert s.notional_periods(p.accrual_start, p.accrual_end) == 1
    if ts.day_count is DayCount.ACT_ACT_ICMA and ts.coupon_type is not CouponType.ZERO:
        from bond_pricing.schedule import accrual_fraction

        for p in s.periods:  # cached fast-path fractions equal the full computation
            assert p.accrual_fraction == accrual_fraction(ts, p.accrual_start, p.accrual_end)
