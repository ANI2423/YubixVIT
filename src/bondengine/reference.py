"""Independent high-precision reference pricer (60-digit Decimal, exact rationals).

Used only to *prove* the float engine: same strip (exact Fractions), different
arithmetic. Parity is asserted in tests/test_invariants.py."""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

from .strip import Strip

PREC = 60


def _d(x: Fraction) -> Decimal:
    return Decimal(x.numerator) / Decimal(x.denominator)


def dirty_price_decimal(s: Strip, y: float | Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC
        yy, f = Decimal(y), Decimal(s.freq)
        total = Decimal(0)
        for a, t in zip(s.amounts_exact, s.times_exact):
            if s.simple:
                total += _d(a) / (1 + _d(t) / f * yy)
            else:
                total += _d(a) * (1 + yy / f) ** (-_d(t))
        return total


def clean_price_decimal(s: Strip, y: float | Decimal) -> Decimal:
    return dirty_price_decimal(s, y) - _d(s.accrued_exact)
