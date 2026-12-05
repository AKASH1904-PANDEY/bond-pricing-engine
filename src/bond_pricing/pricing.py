"""Public pricing API: yield -> price, clean price -> yield, curve (+z-spread) -> price."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from .analytics import YieldModel
from .cashflows import ProjectedBond, project
from .curve import ZeroCurve
from .elasticity import point_price_yield_elasticity
from .models import CouponType, TermSheet
from .precision import (
    PRICE_QUANTUM,
    RISK_QUANTUM,
    YIELD_QUANTUM,
    ZERO,
    engine_context,
    quantize,
)
from .schedule import Schedule, generate_schedule

BP = Decimal("0.0001")


@dataclass(frozen=True, slots=True)
class PricingResult:
    bond_id: str
    settlement_date: date
    source: str
    clean_price: Decimal
    accrued_interest: Decimal
    dirty_price: Decimal
    ytm: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal  # price change per 100 face for a 1bp fall in yield
    price_yield_elasticity: Decimal
    next_coupon_date: date
    remaining_cash_flows: int
    solver_iterations: int
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for k, v in out.items():
            if isinstance(v, Decimal):
                out[k] = format(v, "f")  # fixed-point: never '0E-10'
            elif isinstance(v, date):
                out[k] = v.isoformat()
            elif isinstance(v, tuple):
                out[k] = list(v)
        return out


def _result(
    bond: ProjectedBond,
    model: YieldModel,
    y: Decimal,
    *,
    source: str,
    iterations: int,
    extra_warnings: tuple[str, ...] = (),
) -> PricingResult:
    ev = model.evaluate(y)
    f = model.fdec
    dirty, accrued = ev.dirty, bond.accrued
    mac = ev.s1 / (f * dirty)
    mod = mac / ev.base
    conv = ev.d2 / dirty
    # Parity is enforced at the REPORTING boundary: quantize dirty and accrued, then
    # derive clean by exact subtraction (quantizing all three independently breaks
    # clean + accrued == dirty by one quantum in a measurable fraction of cases).
    dirty_q = quantize(dirty, PRICE_QUANTUM)
    accrued_q = quantize(accrued, PRICE_QUANTUM)
    return PricingResult(
        bond_id=bond.bond_id,
        settlement_date=bond.settlement,
        source=source,
        clean_price=dirty_q - accrued_q,
        accrued_interest=accrued_q,
        dirty_price=dirty_q,
        ytm=quantize(y, YIELD_QUANTUM),
        macaulay_duration=quantize(mac, RISK_QUANTUM),
        modified_duration=quantize(mod, RISK_QUANTUM),
        convexity=quantize(conv, RISK_QUANTUM),
        dv01=quantize(mod * dirty * BP, RISK_QUANTUM),
        price_yield_elasticity=quantize(point_price_yield_elasticity(mod, y), RISK_QUANTUM),
        next_coupon_date=bond.next_coupon_date,
        remaining_cash_flows=len(bond.flows),
        solver_iterations=iterations,
        warnings=bond.warnings + extra_warnings,
    )


class BondPricer:
    """Caches the (immutable) schedule of one term sheet; all methods are pure."""

    def __init__(self, term_sheet: TermSheet, schedule: Schedule | None = None) -> None:
        self.ts = term_sheet
        self.schedule = schedule or generate_schedule(term_sheet)

    def project(
        self,
        settlement: date,
        *,
        index_curve: ZeroCurve | None = None,
        fixing: Decimal | None = None,
    ) -> ProjectedBond:
        return project(self.ts, self.schedule, settlement, index_curve=index_curve, fixing=fixing)

    def from_yield(
        self,
        settlement: date,
        y: Decimal,
        *,
        index_curve: ZeroCurve | None = None,
        fixing: Decimal | None = None,
    ) -> PricingResult:
        with engine_context():
            bond = self.project(settlement, index_curve=index_curve, fixing=fixing)
            return _result(bond, YieldModel(bond), +y, source="YIELD_QUOTE", iterations=0)

    def from_clean_price(
        self,
        settlement: date,
        clean: Decimal,
        *,
        index_curve: ZeroCurve | None = None,
        fixing: Decimal | None = None,
    ) -> PricingResult:
        if clean <= 0:
            # Defense in depth: the tick model rejects this, but the API must too —
            # otherwise a negative clean price plus accrued is still a positive dirty
            # price and the solver happily returns a meaningless yield.
            raise ValueError(f"clean price must be positive, got {clean}")
        with engine_context():
            bond = self.project(settlement, index_curve=index_curve, fixing=fixing)
            model = YieldModel(bond)
            guess = self.ts.coupon_rate if self.ts.coupon_type is CouponType.FIXED else None
            y, its = model.solve_yield(clean + bond.accrued, guess=guess)
            return _result(bond, model, y, source="PRICE_QUOTE", iterations=its)

    def curve_dirty_price(
        self,
        settlement: date,
        discount_curve: ZeroCurve,
        *,
        z_spread: Decimal = ZERO,
        index_curve: ZeroCurve | None = None,
        fixing: Decimal | None = None,
    ) -> tuple[ProjectedBond, Decimal]:
        """PV at settlement = sum CF_i * DF(t_i) / DF(settlement), all with the same z-spread."""
        bond = self.project(settlement, index_curve=index_curve, fixing=fixing)
        df_settle = discount_curve.discount_factor(settlement, z_spread)
        pv = ZERO
        for cf in bond.flows:
            pv += cf.amount * discount_curve.discount_factor(cf.payment_date, z_spread)
        return bond, pv / df_settle

    def from_curve(
        self,
        settlement: date,
        discount_curve: ZeroCurve,
        *,
        z_spread: Decimal = ZERO,
        index_curve: ZeroCurve | None = None,
        fixing: Decimal | None = None,
    ) -> PricingResult:
        with engine_context():
            bond, dirty = self.curve_dirty_price(
                settlement, discount_curve, z_spread=z_spread, index_curve=index_curve, fixing=fixing
            )
            model = YieldModel(bond)
            y, its = model.solve_yield(dirty)
            return _result(bond, model, y, source="CURVE", iterations=its)
