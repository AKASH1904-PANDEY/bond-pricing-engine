"""Yield-based valuation, risk measures and a safeguarded Newton YTM solver.

Street (ICMA) convention with periodic compounding at the coupon frequency f:

    P(y) = sum_i CF_i * (1 + y/f)^(-n_i)

where n_i is the EXACT fractional number of coupon periods from settlement to the
i-th cash flow. In one pass we accumulate

    S0 = sum PV_i,  S1 = sum n_i PV_i,  S2 = sum n_i (n_i + 1) PV_i

which give every risk measure analytically:

    dP/dy   = -S1 / (f * b)                b = 1 + y/f
    d2P/dy2 =  S2 / (f^2 * b^2)
    Macaulay D = S1 / (f * S0)     Modified D = S1 / (f * b * S0)
    Convexity  = S2 / (f^2 * b^2 * S0)
    Price-yield elasticity  e = (dP/dy) * y / P = -ModD * y

Performance: for regular schedules n_i = n_0 + j with integer j, so
(1+y/f)^(-n_i) = v^(n_0) * v^j with v = 1/b: ONE transcendental power per
evaluation, the rest are exact-context multiplications.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from .cashflows import ProjectedBond
from .precision import ONE, ZERO, to_decimal


class YieldDomainError(ValueError):
    """Yield at or below -f makes (1 + y/f) non-positive: price undefined."""


class SolverError(ArithmeticError):
    pass


@dataclass(frozen=True, slots=True)
class YieldEval:
    dirty: Decimal
    d1: Decimal  # dP/dy
    d2: Decimal  # d2P/dy2
    s1: Decimal
    s2: Decimal
    base: Decimal


class YieldModel:
    """Pre-processed cash flows for fast repeated evaluation at different yields."""

    __slots__ = ("amounts", "fdec", "frac0", "frac0_int", "freq", "n_dec", "steps")

    def __init__(self, bond: ProjectedBond) -> None:
        if not bond.flows:
            raise ValueError("no remaining cash flows")
        self.freq = bond.frequency
        self.fdec = Decimal(bond.frequency)
        self.amounts = tuple(cf.amount for cf in bond.flows)
        n0: Fraction = bond.flows[0].periods
        self.frac0 = to_decimal(n0)
        self.frac0_int = n0.denominator == 1
        self.n_dec = tuple(to_decimal(cf.periods) for cf in bond.flows)
        # Integer step between consecutive exponents, or None if irregular (exotic schedules).
        steps: list[int | None] = []
        prev = n0
        for cf in bond.flows[1:]:
            delta = cf.periods - prev
            steps.append(int(delta) if delta.denominator == 1 else None)
            prev = cf.periods
        self.steps = tuple(steps)

    def evaluate(self, y: Decimal, *, second_order: bool = True) -> YieldEval:
        f = self.fdec
        base = ONE + y / f
        if base <= ZERO:
            raise YieldDomainError(f"yield {y} <= -{self.freq} (1 + y/f must be > 0)")
        v = ONE / base
        disc = v ** int(self.frac0) if self.frac0_int else v**self.frac0
        s0 = s1 = s2 = ZERO
        n_dec = self.n_dec
        for i, amount in enumerate(self.amounts):
            if i:
                step = self.steps[i - 1]
                if step == 1:  # the common case: one multiplication
                    disc = disc * v
                elif step is not None:
                    disc = disc * (v**step)
                else:
                    disc = v ** n_dec[i]
            pv = amount * disc
            n = n_dec[i]
            s0 += pv
            s1 += n * pv
            if second_order:
                s2 += n * (n + ONE) * pv
        return YieldEval(
            dirty=s0,
            d1=-s1 / (f * base),
            d2=s2 / (f * f * base * base),
            s1=s1,
            s2=s2,
            base=base,
        )

    def dirty_price(self, y: Decimal) -> Decimal:
        return self.evaluate(y).dirty

    # ---- YTM solver ------------------------------------------------------------------------

    def solve_yield(
        self, target_dirty: Decimal, *, guess: Decimal | None = None, max_iter: int = 200
    ) -> tuple[Decimal, int]:
        """Unique y with P(y) = target. P is strictly decreasing on (-f, inf) when all
        cash flows are positive, so a bracket always exists for target > 0.

        Newton steps are taken only while they stay inside the current bracket;
        otherwise we bisect. Returns (yield, iterations).
        """
        if target_dirty <= 0:
            raise SolverError("target price must be positive")
        if any(a <= 0 for a in self.amounts):
            raise SolverError("non-positive cash flow: price-yield map not monotone")
        f = self.fdec
        tol = Decimal("1e-26") * max(ONE, target_dirty)
        # Lazy bracket: lo starts at the domain edge -f (P -> +inf there), hi unbounded
        # (P -> 0). Every evaluation tightens it. Because P is CONVEX and decreasing,
        # a Newton step from either side lands on the left of the root, after which the
        # iterates increase monotonically to y*; bisection only rescues steps that leave
        # the domain/bracket. No up-front bracketing evaluations are needed.
        lo: Decimal = -f
        hi: Decimal | None = None
        y = guess if guess is not None and guess > -f else Decimal("0.05")
        for it in range(1, max_iter + 1):
            ev = self.evaluate(y, second_order=False)
            err = ev.dirty - target_dirty
            if abs(err) <= tol:
                return y, it
            if err > 0:
                lo = y
            else:
                hi = y
            nxt = y - err / ev.d1 if ev.d1 != 0 else y
            if nxt <= lo or (hi is not None and nxt >= hi) or nxt == y:
                if hi is None:  # cannot happen for convex P; defensive upward expansion
                    nxt = y + max(ONE, abs(y))
                else:
                    nxt = (lo + hi) / 2
            if nxt == y or (hi is not None and hi - lo <= Decimal("1e-30")):
                return nxt, it
            y = nxt
        raise SolverError(f"YTM did not converge in {max_iter} iterations")
