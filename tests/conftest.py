"""Shared fixtures and Hypothesis strategies.

Hypothesis runs `derandomize=True` so the property tests are reproducible
(same examples on every machine/CI run) while still exploring a wide, adversarial
input space instead of hand-picked fixtures.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from bond_pricing.bizdays import BusinessDayConvention, add_months
from bond_pricing.daycount import DayCount
from bond_pricing.models import CouponType, TermSheet

settings.register_profile(
    "ci",
    derandomize=True,
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("ci")


def make_ts(**overrides: Any) -> TermSheet:
    base: dict[str, Any] = {
        "bond_id": "T1",
        "coupon_type": CouponType.FIXED,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2034, 1, 15),
        "coupon_rate": Decimal("0.05"),
        "frequency": 2,
        "day_count": DayCount.ACT_ACT_ICMA,
        "business_day_convention": BusinessDayConvention.UNADJUSTED,
        "end_of_month": False,
    }
    base.update(overrides)
    return TermSheet(**base)


dates = st.dates(min_value=date(1995, 1, 1), max_value=date(2045, 12, 31))
frequencies = st.sampled_from((1, 2, 4, 12))
day_counts = st.sampled_from(tuple(DayCount))
conventions = st.sampled_from(tuple(BusinessDayConvention))
coupons = st.integers(min_value=10, max_value=2000).map(lambda bp: Decimal(bp) / Decimal(10_000))
yields = st.integers(min_value=-300, max_value=2500).map(lambda bp: Decimal(bp) / Decimal(10_000))


@st.composite
def term_sheets(draw: st.DrawFn, *, allow_zero: bool = True) -> TermSheet:
    issue = draw(dates)
    months = draw(st.integers(min_value=1, max_value=360))
    extra_days = draw(st.integers(min_value=0, max_value=40))
    maturity = add_months(issue, months) + timedelta(days=extra_days)
    is_zero = allow_zero and draw(st.booleans()) and draw(st.booleans())
    return TermSheet(
        bond_id="H",
        coupon_type=CouponType.ZERO if is_zero else CouponType.FIXED,
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=Decimal(0) if is_zero else draw(coupons),
        frequency=draw(frequencies),
        day_count=draw(day_counts),
        business_day_convention=draw(conventions),
        end_of_month=draw(st.booleans()),
    )


@st.composite
def bond_and_settlement(draw: st.DrawFn, *, allow_zero: bool = True) -> tuple[TermSheet, date]:
    ts = draw(term_sheets(allow_zero=allow_zero))
    span = (ts.maturity_date - ts.issue_date).days
    offset = draw(st.integers(min_value=0, max_value=span - 1))
    return ts, ts.issue_date + timedelta(days=offset)
