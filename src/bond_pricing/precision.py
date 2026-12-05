"""Decimal precision policy.

All financial arithmetic runs inside ONE explicit decimal context:
  * 34 significant digits (IEEE-754 decimal128 precision),
  * ROUND_HALF_EVEN (banker's rounding, no systematic bias),
  * traps on InvalidOperation / DivisionByZero / Overflow so that silent
    NaN/Infinity can never leak into a price.

Day-count fractions are kept as exact `fractions.Fraction` values and are only
converted to Decimal at the pricing boundary (see `to_decimal`).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from fractions import Fraction

PRECISION = 34

ENGINE_CONTEXT = Context(
    prec=PRECISION,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[InvalidOperation, DivisionByZero, Overflow],
)

# Reporting quanta (applied ONLY to outputs, never to intermediate values).
PRICE_QUANTUM = Decimal("1e-10")  # price per 100 face
YIELD_QUANTUM = Decimal("1e-12")  # yield as a decimal fraction
RISK_QUANTUM = Decimal("1e-10")  # duration, convexity, elasticity, dv01

ZERO = Decimal(0)
ONE = Decimal(1)
HUNDRED = Decimal(100)


@contextmanager
def engine_context() -> Iterator[Context]:
    """Run a block under the engine's decimal context (thread-local, re-entrant)."""
    with localcontext(ENGINE_CONTEXT) as ctx:
        yield ctx


def to_decimal(value: Fraction | int | Decimal) -> Decimal:
    """Convert an exact rational to Decimal under the *current* context."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    return Decimal(value.numerator) / Decimal(value.denominator)


def quantize(value: Decimal, quantum: Decimal) -> Decimal:
    """Round a reporting value half-even to `quantum`."""
    return value.quantize(quantum, rounding=ROUND_HALF_EVEN)
