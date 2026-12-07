"""Zero curve (market data) and curve-based pricing with Z-spread."""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from datetime import date

from .bond import FixedRateBond
from .daycount import DayCount, year_fraction
from .solver import monotone_solve
from .strip import make_strip


@dataclass(frozen=True)
class ZeroCurve:
    """Continuously-compounded zero rates, log-linear in discount factor
    (= piecewise-linear in t * r(t)); flat-rate extrapolation at both ends."""
    tenors: tuple[float, ...]
    rates: tuple[float, ...]

    def __post_init__(self):
        if len(self.tenors) != len(self.rates) or not self.tenors:
            raise ValueError("tenors and rates must be same non-zero length")
        if any(b <= a for a, b in zip(self.tenors, self.tenors[1:])) or self.tenors[0] <= 0:
            raise ValueError("tenors must be positive and strictly increasing")

    def zero(self, t: float) -> float:
        return -math.log(self.df(t)) / t if t > 0 else self.rates[0]

    def df(self, t: float) -> float:
        if t <= 0:
            return 1.0
        T, R = self.tenors, self.rates
        if t <= T[0]:
            return math.exp(-R[0] * t)
        if t >= T[-1]:
            return math.exp(-R[-1] * t)
        i = bisect.bisect_right(T, t)
        l0, l1 = -R[i - 1] * T[i - 1], -R[i] * T[i]
        return math.exp(l0 + (l1 - l0) * (t - T[i - 1]) / (T[i] - T[i - 1]))

    def forward(self, t1: float, t2: float) -> float:
        return math.log(self.df(t1) / self.df(t2)) / (t2 - t1)


def _flows(bond: FixedRateBond, settle: date):
    s = make_strip(bond, settle)
    ts = [year_fraction(settle, d, DayCount.ACT_365F) for d in s.pay_dates]
    return s, ts


def dirty_from_curve(bond: FixedRateBond, settle: date, curve: ZeroCurve, z: float = 0.0) -> float:
    s, ts = _flows(bond, settle)
    return math.fsum(a * curve.df(t) * math.exp(-z * t) for a, t in zip(s.amounts, ts))


def clean_from_curve(bond: FixedRateBond, settle: date, curve: ZeroCurve, z: float = 0.0) -> float:
    return dirty_from_curve(bond, settle, curve, z) - make_strip(bond, settle).accrued


def z_spread(bond: FixedRateBond, settle: date, curve: ZeroCurve, clean: float) -> float:
    """Constant continuously-compounded spread over the curve that reprices the bond."""
    s, ts = _flows(bond, settle)
    price = lambda z: math.fsum(a * curve.df(t) * math.exp(-z * t) for a, t in zip(s.amounts, ts))
    slope = lambda z: -math.fsum(a * t * curve.df(t) * math.exp(-z * t) for a, t in zip(s.amounts, ts))
    return monotone_solve(price, slope, clean + s.accrued, -0.5, 5.0, 0.0)
