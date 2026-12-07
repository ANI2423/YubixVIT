"""Price elasticity of demand for a bond issue / dealer inventory, linked to the
bond's own price-yield sensitivity.

Two demand laws:
  * constant elasticity   Q(P) = q0 (P/p0)^-eps
  * logit                 Q(P) = qmax / (1 + exp(a (P - m)))

and the pricing decisions they imply (profit-maximising quote, yield elasticity).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ConstantElasticityDemand:
    q0: float
    p0: float
    eps: float            # > 0 ; elasticity = -dlnQ/dlnP

    def quantity(self, p: float) -> float:
        return self.q0 * (p / self.p0) ** (-self.eps)

    def elasticity(self, p: float) -> float:
        return self.eps

    def optimal_price(self, unit_cost: float) -> float:
        """argmax (P - c) Q(P)  =>  P* = c * eps / (eps - 1); requires eps > 1."""
        if self.eps <= 1.0:
            raise ValueError("profit-maximising price is unbounded for eps <= 1 (inelastic demand)")
        return unit_cost * self.eps / (self.eps - 1.0)


@dataclass(frozen=True)
class LogitDemand:
    qmax: float
    a: float              # price sensitivity per price point (> 0)
    m: float              # price at which half the maximum quantity is demanded

    def quantity(self, p: float) -> float:
        z = self.a * (p - self.m)
        return self.qmax / (1.0 + math.exp(z)) if z < 700 else 0.0

    def elasticity(self, p: float) -> float:
        share = self.quantity(p) / self.qmax
        return self.a * p * (1.0 - share)

    def optimal_price(self, unit_cost: float, lo: float | None = None, hi: float | None = None) -> float:
        """Golden-section maximisation of (P - c) Q(P) on [lo, hi] (profit is unimodal)."""
        lo = unit_cost if lo is None else lo
        hi = (self.m + 20.0 / self.a + unit_cost) if hi is None else hi
        g = (math.sqrt(5.0) - 1.0) / 2.0
        c, d = hi - g * (hi - lo), lo + g * (hi - lo)
        prof = lambda p: (p - unit_cost) * self.quantity(p)
        for _ in range(200):
            if prof(c) > prof(d):
                hi, d = d, c
                c = hi - g * (hi - lo)
            else:
                lo, c = c, d
                d = lo + g * (hi - lo)
            if hi - lo < 1e-12:
                break
        return 0.5 * (lo + hi)


@dataclass(frozen=True)
class ElasticityFit:
    eps: float
    stderr: float
    ci95: tuple[float, float]
    r2: float
    n: int


def fit_constant_elasticity(prices: Sequence[float], quantities: Sequence[float]) -> ElasticityFit:
    """OLS on ln Q = ln k - eps ln P. 95% CI uses the normal quantile 1.96 (use n >= 30)."""
    n = len(prices)
    if n < 3 or n != len(quantities) or min(prices) <= 0 or min(quantities) <= 0:
        raise ValueError("need >= 3 positive (price, quantity) pairs of equal length")
    x = [math.log(p) for p in prices]
    y = [math.log(q) for q in quantities]
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        raise ValueError("prices have no variation; elasticity unidentified")
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    icpt = my - slope * mx
    sse = sum((b - (icpt + slope * a)) ** 2 for a, b in zip(x, y))
    sst = sum((b - my) ** 2 for b in y)
    se = math.sqrt(sse / (n - 2) / sxx)
    eps = -slope
    return ElasticityFit(eps, se, (eps - 1.96 * se, eps + 1.96 * se), 1.0 - sse / sst if sst else 1.0, n)


def yield_elasticity(price_elasticity: float, modified_duration: float, ytm: float) -> float:
    """d lnQ / d ln y  =  eps * D_mod * y   (chain rule through dP/dy = -D_mod * P).
    Positive: demand rises as the quoted yield rises (price falls)."""
    return price_elasticity * modified_duration * ytm
