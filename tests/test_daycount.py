"""Day-count fractions are exact rationals: tests assert EQUALITY, never tolerance."""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bond_pricing.daycount import DayCount, DayCountError, day_count_days, year_fraction

from .conftest import dates

D = date


class TestKnownValues:
    """Reference values from the 2006 ISDA Definitions §4.16 and the ISDA
    'EMU and market conventions' ACT/ACT memo (2003-11-01 -> 2004-05-01)."""

    def test_act_act_isda_spanning_leap_year(self) -> None:
        got = year_fraction(DayCount.ACT_ACT_ISDA, D(2003, 11, 1), D(2004, 5, 1))
        assert got == Fraction(61, 365) + Fraction(121, 366)

    def test_act_act_icma_regular_period_is_exactly_one_over_f(self) -> None:
        got = year_fraction(
            DayCount.ACT_ACT_ICMA,
            D(2003, 11, 1),
            D(2004, 5, 1),
            ref_start=D(2003, 11, 1),
            ref_end=D(2004, 5, 1),
            frequency=2,
        )
        assert got == Fraction(1, 2)

    def test_act_360_and_act_365f(self) -> None:
        assert year_fraction(DayCount.ACT_360, D(2024, 1, 1), D(2024, 7, 1)) == Fraction(182, 360)
        assert year_fraction(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == Fraction(366, 365)

    @pytest.mark.parametrize(
        ("dc", "start", "end", "days"),
        [
            # 30/360 Bond Basis: D1=31->30; D2=31->30 only if D1 in {30,31}
            (DayCount.THIRTY_360_US, D(2007, 1, 31), D(2007, 2, 28), 28),
            (DayCount.THIRTY_360_US, D(2007, 1, 31), D(2007, 3, 31), 60),
            (DayCount.THIRTY_360_US, D(2007, 1, 15), D(2007, 3, 31), 76),
            # 30E/360 Eurobond: both 31s -> 30, February untouched
            (DayCount.THIRTY_E_360, D(2007, 2, 28), D(2007, 3, 31), 32),
            (DayCount.THIRTY_E_360, D(2007, 1, 15), D(2007, 3, 31), 75),
            # 30E/360 ISDA: any month-end (incl. Feb 28/29) -> 30
            (DayCount.THIRTY_E_360_ISDA, D(2007, 2, 28), D(2007, 3, 31), 30),
            (DayCount.THIRTY_E_360_ISDA, D(2008, 2, 29), D(2008, 8, 31), 180),
        ],
    )
    def test_thirty_360_family(self, dc: DayCount, start: date, end: date, days: int) -> None:
        assert day_count_days(dc, start, end) == days
        assert year_fraction(dc, start, end) == Fraction(days, 360)

    def test_30e_360_isda_february_termination_exception(self) -> None:
        start, end = D(2007, 8, 31), D(2008, 2, 29)
        assert day_count_days(DayCount.THIRTY_E_360_ISDA, start, end) == 180
        assert day_count_days(DayCount.THIRTY_E_360_ISDA, start, end, termination=end) == 179


class TestLeapYears:
    def test_feb29_counts_under_actual_conventions(self) -> None:
        assert year_fraction(DayCount.ACT_365F, D(2024, 2, 28), D(2024, 3, 1)) == Fraction(2, 365)
        assert year_fraction(DayCount.ACT_ACT_ISDA, D(2024, 2, 28), D(2024, 3, 1)) == Fraction(2, 366)
        assert year_fraction(DayCount.ACT_ACT_ISDA, D(2023, 2, 28), D(2023, 3, 1)) == Fraction(1, 365)

    @given(st.integers(min_value=1900, max_value=2200))
    def test_isda_whole_calendar_year_is_exactly_one(self, year: int) -> None:
        assert year_fraction(DayCount.ACT_ACT_ISDA, D(year, 1, 1), D(year + 1, 1, 1)) == 1


class TestInvariants:
    @given(dates, st.integers(0, 4000), st.integers(0, 4000))
    def test_actual_conventions_are_additive(self, a: date, d1: int, d2: int) -> None:
        b, c = a + timedelta(days=d1), a + timedelta(days=d1 + d2)
        for dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
            assert year_fraction(dc, a, b) + year_fraction(dc, b, c) == year_fraction(dc, a, c)

    @given(
        dates, st.integers(0, 20000), st.sampled_from([d for d in DayCount if d is not DayCount.ACT_ACT_ICMA])
    )
    def test_non_negative_and_zero_on_same_day(self, a: date, n: int, dc: DayCount) -> None:
        assert year_fraction(dc, a, a) == 0
        assert year_fraction(dc, a, a + timedelta(days=n)) >= 0

    def test_reversed_dates_rejected(self) -> None:
        with pytest.raises(DayCountError):
            year_fraction(DayCount.ACT_360, D(2024, 2, 1), D(2024, 1, 1))

    def test_icma_requires_reference_period(self) -> None:
        with pytest.raises(DayCountError):
            year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 1, 1), D(2024, 2, 1))
        with pytest.raises(DayCountError):  # outside the reference period
            year_fraction(
                DayCount.ACT_ACT_ICMA,
                D(2023, 1, 1),
                D(2024, 2, 1),
                ref_start=D(2024, 1, 1),
                ref_end=D(2024, 7, 1),
                frequency=2,
            )
