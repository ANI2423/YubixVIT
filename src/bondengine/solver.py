"""Safeguarded Newton-bisection for monotone scalar equations f(x) = target.

Newton for speed, bisection inside a maintained bracket for a hard convergence
guarantee: the iterate can never leave [lo, hi], so it cannot diverge or jump
to an unphysical root (e.g. 1 + y/f <= 0)."""
from __future__ import annotations

from typing import Callable


class SolverError(ValueError):
    pass


def monotone_solve(fn: Callable[[float], float], dfn: Callable[[float], float], target: float,
                   lo: float, hi: float, x0: float, tol: float = 1e-13, max_iter: int = 200) -> float:
    flo, fhi = fn(lo) - target, fn(hi) - target
    if flo == 0.0:
        return lo
    if fhi == 0.0:
        return hi
    if flo * fhi > 0:
        raise SolverError(f"target {target!r} not bracketed by [{lo}, {hi}] (f(lo)-t={flo:.6g}, f(hi)-t={fhi:.6g})")
    increasing = fhi > flo
    x = min(max(x0, lo), hi)
    for _ in range(max_iter):
        err = fn(x) - target
        if abs(err) <= tol * max(1.0, abs(target)):
            return x
        if (err > 0) == increasing:
            hi = x
        else:
            lo = x
        d = dfn(x)
        xn = x - err / d if d != 0.0 else float("nan")
        if not (lo < xn < hi):
            xn = 0.5 * (lo + hi)
        if abs(xn - x) <= 1e-16 * max(1.0, abs(x)):
            return xn
        x = xn
    raise SolverError("solver did not converge")  # pragma: no cover
