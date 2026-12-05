"""Financial invariants, proven over randomly generated (seeded) term sheets."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from bond_pricing.analytics import SolverError, YieldDomainError, YieldModel
from bond_pricing.bizdays import BusinessDayConvention
from bond_pricing.curve import ZeroCurve
from bond_pricing.daycount import DayCount
from bond_pricing.models import CouponType, TermSheet
from bond_pricing.precision import PRICE_QUANTUM, engine_context
from bond_pricing.pricing import BondPricer

from .conftest import bond_and_settlement, make_ts, yields

D = Decimal


def model_for(ts: TermSheet, settle: date) -> YieldModel:
    return YieldModel(BondPricer(ts).project(settle))


@given(bond_and_settlement(), yields)
def test_clean_plus_accrued_equals_dirty_exactly(bs: tuple[TermSheet, date], y: Decimal) -> None:
    ts, settle = bs
    r = BondPricer(ts).from_yield(settle, y)
    assert r.clean_price + r.accrued_interest == r.dirty_price  # exact Decimal equality
    for v in (r.clean_price, r.accrued_interest, r.dirty_price):
        assert v.as_tuple().exponent == PRICE_QUANTUM.as_tuple().exponent


@given(bond_and_settlement(), yields, st.integers(1, 500))
def test_price_strictly_decreasing_in_yield(bs: tuple[TermSheet, date], y: Decimal, bump_bp: int) -> None:
    ts, settle = bs
    with engine_context():
        m = model_for(ts, settle)
        y2 = y + D(bump_bp) / D(10_000)
        assert m.dirty_price(y) > m.dirty_price(y2)


@given(bond_and_settlement(), yields)
def test_risk_measures_coherent(bs: tuple[TermSheet, date], y: Decimal) -> None:
    ts, settle = bs
    r = BondPricer(ts).from_yield(settle, y)
    with engine_context():
        m = model_for(ts, settle)
        last_n = D(m.n_dec[-1])
        assert r.convexity > 0
        assert r.macaulay_duration > 0
        # Macaulay duration is a PV-weighted average time: bounded by final maturity.
        assert r.macaulay_duration <= last_n / m.fdec + D("1e-9")
        # Modified = Macaulay / (1 + y/f)
        assert abs(r.modified_duration - r.macaulay_duration / (1 + y / m.fdec)) < D("1e-9")
        # Elasticity sign: opposite sign of y, exactly zero at y = 0.
        if y > 0:
            assert r.price_yield_elasticity < 0
        elif y < 0:
            assert r.price_yield_elasticity > 0
        else:
            assert r.price_yield_elasticity == 0


@given(bond_and_settlement(), yields)
def test_analytic_derivatives_match_finite_differences(bs: tuple[TermSheet, date], y: Decimal) -> None:
    ts, settle = bs
    h = D("1e-7")
    with engine_context():
        m = model_for(ts, settle)
        ev = m.evaluate(y)
        up, dn = m.dirty_price(y + h), m.dirty_price(y - h)
        fd1 = (up - dn) / (2 * h)
        fd2 = (up - 2 * ev.dirty + dn) / (h * h)
        assert abs(fd1 - ev.d1) <= D("1e-9") * abs(ev.d1) + D("1e-12")
        assert abs(fd2 - ev.d2) <= D("1e-5") * abs(ev.d2) + D("1e-6")


@given(bond_and_settlement(), yields)
def test_ytm_round_trip(bs: tuple[TermSheet, date], y: Decimal) -> None:
    ts, settle = bs
    p = BondPricer(ts)
    fwd = p.from_yield(settle, y)
    assume(fwd.clean_price > 0)
    back = p.from_clean_price(settle, fwd.clean_price)
    # Clean price is reported to 1e-10; the implied yield error is bounded by
    # 1e-10 / (ModD * P) -> compare at 1e-9.
    assert abs(back.ytm - y) < D("1e-9")
    assert back.solver_iterations <= 60


@given(
    st.sampled_from((1, 2, 4, 12)),
    st.integers(1, 40),
    st.integers(10, 2000),
)
def test_par_bond_on_coupon_date_prices_exactly_at_par(freq: int, n_periods: int, bp: int) -> None:
    c = D(bp) / D(10_000)
    issue = date(2020, 1, 31)
    from bond_pricing.bizdays import add_months

    ts = make_ts(
        issue_date=issue,
        maturity_date=add_months(issue, n_periods * 12 // freq, end_of_month=True),
        coupon_rate=c,
        frequency=freq,
        end_of_month=True,
    )
    with engine_context():
        dirty = model_for(ts, issue).dirty_price(c)
    assert abs(dirty - 100) < D("1e-25")


@given(bond_and_settlement())
def test_accrued_is_zero_on_coupon_dates_and_bounded_by_coupon(bs: tuple[TermSheet, date]) -> None:
    ts, settle = bs
    p = BondPricer(ts)
    with engine_context():
        bond = p.project(settle)
        period = p.schedule.periods[p.schedule.period_index_for(settle)]
        coupon = (
            100
            * ts.coupon_rate
            * D(period.accrual_fraction.numerator)
            / D(period.accrual_fraction.denominator)
        )
        assert 0 <= bond.accrued <= coupon
        start = p.project(period.accrual_start)
        assert start.accrued == 0
        if ts.coupon_type is CouponType.ZERO:
            assert bond.accrued == 0


@given(bond_and_settlement())
def test_zero_yield_price_is_sum_of_cash_flows(bs: tuple[TermSheet, date]) -> None:
    ts, settle = bs
    with engine_context():
        bond = BondPricer(ts).project(settle)
        m = YieldModel(bond)
        assert m.dirty_price(D(0)) == sum((cf.amount for cf in bond.flows), D(0))
        assert m.dirty_price(D("-0.005")) > m.dirty_price(D(0))  # negative yield: premium


@given(st.integers(1, 30), st.integers(-200, 2000), st.sampled_from((1, 2, 4, 12)))
def test_zero_coupon_closed_form_and_duration_equals_maturity(years: int, bp: int, freq: int) -> None:
    ts = TermSheet(
        bond_id="Z",
        coupon_type=CouponType.ZERO,
        issue_date=date(2020, 6, 30),
        maturity_date=date(2020 + years, 6, 30),
        frequency=freq,
        end_of_month=True,
    )
    y = D(bp) / D(10_000)
    r = BondPricer(ts).from_yield(date(2020, 6, 30), y)
    with engine_context():
        expected = D(100) / (1 + y / freq) ** (years * freq)
    assert abs(r.dirty_price - expected) <= PRICE_QUANTUM / 2
    assert r.macaulay_duration == D(years)


def test_yield_domain_and_solver_guards() -> None:
    ts = make_ts()
    with engine_context():
        m = model_for(ts, date(2025, 3, 3))
        with pytest.raises(YieldDomainError):
            m.dirty_price(D(-2))  # 1 + y/f = 0
        with pytest.raises(SolverError):
            m.solve_yield(D(0))
        # Extreme but valid prices still solve (deep premium -> very negative yield).
        y, _ = m.solve_yield(D(400))
        assert y < 0 and abs(m.dirty_price(y) - 400) < D("1e-20")
        y, _ = m.solve_yield(D("0.5"))
        assert y > 1


def test_frn_prices_at_par_on_reset_date_with_zero_margin() -> None:
    """Telescoping invariant: projected forwards discounted on the same curve sum to par."""
    settle = date(2026, 1, 15)
    curve = ZeroCurve.from_tenors(
        "IDX", settle, {"3M": D("0.051"), "1Y": D("0.055"), "3Y": D("0.061"), "10Y": D("0.07")}
    )
    ts = TermSheet(
        bond_id="FRN",
        coupon_type=CouponType.FLOATING,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2031, 1, 15),
        frequency=4,
        day_count=DayCount.ACT_360,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        end_of_month=False,
        index_curve_id="IDX",
    )
    with engine_context():
        _, dirty = BondPricer(ts).curve_dirty_price(settle, curve, index_curve=curve)
    assert abs(dirty - 100) < D("1e-25")
    # A positive quoted margin must price above par, a positive z-spread below.
    with engine_context():
        _, prem = BondPricer(ts.model_copy(update={"quoted_margin": D("0.01")})).curve_dirty_price(
            settle, curve, index_curve=curve
        )
        _, disc = BondPricer(ts).curve_dirty_price(settle, curve, z_spread=D("0.01"), index_curve=curve)
    assert prem > 100 > disc


def test_curve_price_and_implied_yield_are_consistent() -> None:
    settle = date(2026, 12, 7)
    curve = ZeroCurve.from_tenors("C", settle, {"1Y": D("0.06"), "10Y": D("0.07")})
    p = BondPricer(make_ts())
    r = p.from_curve(settle, curve, z_spread=D("0.004"))
    back = p.from_yield(settle, r.ytm)
    assert abs(back.dirty_price - r.dirty_price) <= D("2e-10")


def test_pricing_is_deterministic() -> None:
    ts = make_ts(day_count=DayCount.ACT_ACT_ISDA)
    a = BondPricer(ts).from_clean_price(date(2027, 5, 5), D("97.125"))
    b = BondPricer(ts).from_clean_price(date(2027, 5, 5), D("97.125"))
    assert a == b
