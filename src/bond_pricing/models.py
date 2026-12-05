"""Validated domain inputs (pydantic v2).

Design rules:
  * models are frozen and reject unknown fields (`extra="forbid"`): a typo in a
    term sheet is an error, not a silently ignored key;
  * money/rate fields are `Decimal` and REJECT Python floats: a float has already
    lost precision before we see it (0.1 + 0.2 -> 0.30000000000000004). JSON is
    parsed with `parse_float=Decimal` (see `io.py`) so this never fires on files;
  * NaN / +-Infinity are rejected everywhere.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

from .bizdays import BusinessDayConvention
from .daycount import DayCount

VALID_FREQUENCIES = (1, 2, 4, 12)


def _reject_float(value: Any) -> Any:
    if isinstance(value, float):
        raise ValueError(
            "binary float rejected for a decimal field; pass a string or Decimal "
            "(JSON is parsed with parse_float=Decimal)"
        )
    if isinstance(value, bool):
        raise ValueError("boolean is not a number")
    return value


def _finite(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError("value must be finite")
    return value


StrictDecimal = Annotated[
    Decimal, BeforeValidator(_reject_float), AfterValidator(_finite), Field(allow_inf_nan=False)
]


class CouponType(StrEnum):
    FIXED = "FIXED"
    FLOATING = "FLOATING"
    ZERO = "ZERO"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class TermSheet(_Frozen):
    bond_id: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.\-]+$")]
    coupon_type: CouponType
    issue_date: date
    maturity_date: date
    face_value: Annotated[StrictDecimal, Field(gt=0)] = Decimal(100)
    redemption_pct: Annotated[StrictDecimal, Field(gt=0, le=1000)] = Decimal(100)
    coupon_rate: Annotated[StrictDecimal, Field(ge=0, lt=1)] = Decimal(0)
    frequency: int = 2
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    end_of_month: bool = True
    first_coupon_date: date | None = None
    holidays: tuple[date, ...] = ()
    settlement_days: Annotated[int, Field(ge=0, le=10)] = 1
    # Floating-rate fields.
    index_curve_id: str | None = None
    quoted_margin: Annotated[StrictDecimal, Field(gt=-1, lt=1)] = Decimal(0)
    # Curve-based valuation (used when no yield/price quote is available).
    discount_curve_id: str | None = None
    z_spread: Annotated[StrictDecimal, Field(gt=-1, lt=1)] = Decimal(0)

    @model_validator(mode="after")
    def _check_consistency(self) -> TermSheet:
        if self.frequency not in VALID_FREQUENCIES:
            raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}, got {self.frequency}")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise ValueError("first_coupon_date must lie in (issue_date, maturity_date]")
        if self.coupon_type is CouponType.ZERO:
            if self.coupon_rate != 0:
                raise ValueError("ZERO coupon bonds must have coupon_rate == 0")
            if self.first_coupon_date is not None:
                raise ValueError("ZERO coupon bonds cannot have a first_coupon_date")
        if self.coupon_type is CouponType.FIXED and self.coupon_rate == 0:
            raise ValueError("FIXED bonds need coupon_rate > 0 (use ZERO for zero-coupon)")
        if self.coupon_type is CouponType.FLOATING and not self.index_curve_id:
            raise ValueError("FLOATING bonds require index_curve_id")
        if self.coupon_type is not CouponType.FLOATING and self.index_curve_id:
            raise ValueError("index_curve_id is only valid for FLOATING bonds")
        return self

    @property
    def months_per_period(self) -> int:
        return 12 // self.frequency


class TickKind(StrEnum):
    ZERO_RATE = "ZERO_RATE"  # key = "<curve_id>:<tenor>", continuously-compounded, ACT/365F
    BOND_YIELD = "BOND_YIELD"  # key = bond_id, yield to maturity (decimal fraction)
    BOND_CLEAN_PRICE = "BOND_CLEAN_PRICE"  # key = bond_id, clean price per 100 face
    INDEX_FIXING = "INDEX_FIXING"  # key = curve_id, current-period floating fixing


class MarketTick(_Frozen):
    kind: TickKind
    key: Annotated[str, Field(min_length=1, max_length=96)]
    value: StrictDecimal
    timestamp: AwareDatetime
    seq: Annotated[int, Field(ge=0)] = 0
    source: str = "feed"

    @model_validator(mode="after")
    def _check_value(self) -> MarketTick:
        if self.kind is TickKind.BOND_CLEAN_PRICE and self.value <= 0:
            raise ValueError("clean price must be positive")
        if self.kind in (TickKind.ZERO_RATE, TickKind.BOND_YIELD, TickKind.INDEX_FIXING) and not (
            Decimal("-0.5") < self.value < Decimal("5")
        ):
            raise ValueError("rate outside sane bounds (-50%, 500%)")
        if self.kind is TickKind.ZERO_RATE and ":" not in self.key:
            raise ValueError("ZERO_RATE key must be '<curve_id>:<tenor>' e.g. 'INR-GSEC:5Y'")
        return self


class PricingRequest(_Frozen):
    """Explicit single-bond request (used by the API/tests; the batch CLI derives these)."""

    term_sheet: TermSheet
    settlement_date: date
    quote_type: Literal["YIELD", "CLEAN_PRICE"]
    quote: StrictDecimal


class Portfolio(_Frozen):
    as_of: AwareDatetime
    bonds: tuple[TermSheet, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> Portfolio:
        ids = [b.bond_id for b in self.bonds]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate bond_id(s): {dupes}")
        return self


def as_of_date(ts: datetime) -> date:
    return ts.date()
