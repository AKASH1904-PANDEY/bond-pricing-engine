"""Independent closed-form cross-checks (annuity formula), not engine-derived values."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from bond_pricing.daycount import DayCount
from bond_pricing.precision import engine_context
from bond_pricing.pricing import BondPricer

from .conftest import make_ts

D = Decimal


def annuity_price(c: Decimal, y: Decimal, f: int, n: int, w: Decimal) -> Decimal:
    """Dirty price per 100: v^w * [ (100c/f) * sum_{i=0}^{n-1} v^i + 100 v^(n-1) ]."""
    v = 1 / (1 + y / f)
    annuity = (1 - v**n) / (1 - v) if y != 0 else D(n)
    return v**w * (100 * c / f * annuity + 100 * v ** (n - 1))


def test_textbook_10y_5pct_at_6pct() -> None:
    ts = make_ts(issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15))
    r = BondPricer(ts).from_yield(date(2020, 1, 15), D("0.06"))
    # 100*(0.025*a(20,3%) + 1.03^-20) = 92.56126256977... (independently computed)
    assert r.dirty_price == D("92.5612625698")
    assert r.accrued_interest == 0


@given(st.integers(-200, 2000), st.integers(0, 180))
def test_mid_period_matches_closed_form(bp: int, days_in: int) -> None:
    """ACT/ACT-ICMA semiannual bond; settlement `days_in` days after the 15-Jan-2026 coupon.
    Next coupon 15-Jul-2026 (181-day period) => w = (181 - days_in) / 181."""
    ts = make_ts(
        issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15), day_count=DayCount.ACT_ACT_ICMA
    )
    settle = date.fromordinal(date(2026, 1, 15).toordinal() + days_in)
    y = D(bp) / D(10_000)
    r = BondPricer(ts).from_yield(settle, y)
    with engine_context():
        w = D(181 - days_in) / D(181)
        expected = annuity_price(D("0.05"), y, 2, 8, w)  # 8 flows remain: Jul-26 .. Jan-30
        accrued = D(100) * D("0.05") / 2 * D(days_in) / D(181)
    assert abs(r.dirty_price - expected) <= D("5e-11")
    assert abs(r.accrued_interest - accrued) <= D("5e-11")
