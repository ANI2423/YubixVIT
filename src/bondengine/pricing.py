"""Scalar pricing kernel: price <-> yield, accrued, and analytic risk."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from .bond import FixedRateBond
from .solver import SolverError, monotone_solve
from .strip import Strip, make_strip

Y_LO, Y_HI = -0.5, 10.0      # yield search bracket (decimal), valid for freq >= 1


def _df3(y: float, t: float, f: int, simple: bool):
    """Discount factor and its first two derivatives w.r.t. y."""
    if simple:                                   # DF = 1/(1 + a*y), a = t/f
        a = t / f
        u = 1.0 + a * y
        return 1.0 / u, -a / (u * u), 2.0 * a * a / (u ** 3)
    u = 1.0 + y / f                              # DF = u^-t
    p = u ** (-t)
    return p, -(t / f) * p / u, (t * (t + 1.0) / (f * f)) * p / (u * u)


def dirty_price(s: Strip, y: float) -> float:
    return math.fsum(a * _df3(y, t, s.freq, s.simple)[0] for a, t in zip(s.amounts, s.times))


def _dirty_and_slope(s: Strip, y: float):
    p = d1 = 0.0
    for a, t in zip(s.amounts, s.times):
        d0, e1, _ = _df3(y, t, s.freq, s.simple)
        p += a * d0
        d1 += a * e1
    return p, d1


def clean_price(s: Strip, y: float) -> float:
    return dirty_price(s, y) - s.accrued


def yield_from_dirty(s: Strip, dirty: float, guess: float = 0.05) -> float:
    if dirty <= 0:
        raise SolverError("price must be positive")
    return monotone_solve(lambda y: dirty_price(s, y), lambda y: _dirty_and_slope(s, y)[1],
                          dirty, Y_LO, Y_HI, guess)


def yield_from_clean(s: Strip, clean: float, guess: float = 0.05) -> float:
    return yield_from_dirty(s, clean + s.accrued, guess)


@dataclass(frozen=True)
class Risk:
    yield_: float
    dirty: float
    clean: float
    accrued: float
    macaulay: float        # years
    modified: float        # years
    convexity: float       # years^2
    dv01: float            # price change per +1bp, per 100 face


def risk(s: Strip, y: float) -> Risk:
    p = d1 = d2 = 0.0
    for a, t in zip(s.amounts, s.times):
        d0, e1, e2 = _df3(y, t, s.freq, s.simple)
        p += a * d0
        d1 += a * e1
        d2 += a * e2
    mod = -d1 / p
    mac = mod * (1.0 if s.simple else (1.0 + y / s.freq))
    if s.simple:                     # Macaulay = time-weighted PV / PV, in years
        mac = sum(a * _df3(y, t, s.freq, True)[0] * t / s.freq for a, t in zip(s.amounts, s.times)) / p
    return Risk(y, p, p - s.accrued, s.accrued, mac, mod, d2 / p, -d1 * 1e-4)


# ---------------------------------------------------------- convenience API
def price(bond: FixedRateBond, settle: date, ytm: float) -> Risk:
    s = make_strip(bond, settle)
    return risk(s, ytm)


def ytm_from_clean(bond: FixedRateBond, settle: date, clean: float) -> Risk:
    s = make_strip(bond, settle)
    return risk(s, yield_from_clean(s, clean))
