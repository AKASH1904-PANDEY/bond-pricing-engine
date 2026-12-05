"""Elasticities.

1. Price-yield elasticity of the bond (analytic and arc):
       e_Py = (dP/dy) * (y / P) = -ModifiedDuration * y
   It is the % change in price per 1% (relative) change in yield. Properties
   (all property-tested): sign(e) = -sign(y); e = 0 at y = 0; the arc elasticity
   converges to the point value as the shock -> 0.

2. Price elasticity of DEMAND for a bond, estimated from observed (price, quantity)
   trade/order-flow pairs with a constant-elasticity model  Q = A * P^e  via OLS on
   ln Q = ln A + e ln P. Chain rule gives the yield elasticity of demand:
       dlnQ/dlny = e_demand * e_Py
   i.e. how investor demand responds to a relative change in yield.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from .analytics import YieldModel
from .precision import ONE, ZERO

TWO = Decimal(2)


class ElasticityError(ValueError):
    pass


def point_price_yield_elasticity(modified_duration: Decimal, y: Decimal) -> Decimal:
    return -modified_duration * y


def arc_price_yield_elasticity(model: YieldModel, y: Decimal, shock: Decimal) -> Decimal:
    """Midpoint (arc) elasticity between y - shock and y + shock.

    Defined only for y != 0 (the midpoint relative yield change divides by y).
    """
    if shock <= 0:
        raise ElasticityError("shock must be positive")
    if y == 0:
        raise ElasticityError("arc elasticity undefined at y = 0 (relative yield change)")
    y1, y2 = y - shock, y + shock
    p1, p2 = model.dirty_price(y1), model.dirty_price(y2)
    pct_p = (p2 - p1) / ((p2 + p1) / TWO)
    pct_y = (y2 - y1) / ((y2 + y1) / TWO)
    return pct_p / pct_y


@dataclass(frozen=True, slots=True)
class DemandElasticity:
    elasticity: Decimal
    intercept: Decimal  # ln A
    observations: int
    r_squared: Decimal


def estimate_demand_elasticity(
    observations: Sequence[tuple[Decimal, Decimal]],
) -> DemandElasticity:
    """OLS of ln(quantity) on ln(price) under the current decimal context."""
    pts = [(p, q) for p, q in observations]
    if len(pts) < 2:
        raise ElasticityError("need at least two observations")
    if any(p <= 0 or q <= 0 for p, q in pts):
        raise ElasticityError("prices and quantities must be positive")
    xs = [p.ln() for p, _ in pts]
    ys = [q.ln() for _, q in pts]
    n = Decimal(len(pts))
    mx = sum(xs, ZERO) / n
    my = sum(ys, ZERO) / n
    sxx = sum(((x - mx) ** 2 for x in xs), ZERO)
    if sxx == 0:
        raise ElasticityError("all observed prices identical: elasticity not identifiable")
    sxy = sum(((x - mx) * (yv - my) for x, yv in zip(xs, ys, strict=True)), ZERO)
    syy = sum(((yv - my) ** 2 for yv in ys), ZERO)
    slope = sxy / sxx
    r2 = ONE if syy == 0 else (sxy * sxy) / (sxx * syy)
    return DemandElasticity(slope, my - slope * mx, len(pts), r2)
