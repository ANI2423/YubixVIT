"""A *strip* is the pricing-ready view of a bond at a settlement date: the future
cash flows plus their discount exponents in coupon periods (street convention)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction

from .bond import FixedRateBond
from .daycount import DayCount, year_fraction_exact


@dataclass(frozen=True)
class Strip:
    amounts: tuple[float, ...]            # per 100 face
    times: tuple[float, ...]              # exponent, in compounding periods
    freq: int                             # yield compounding frequency
    simple: bool                          # single remaining flow -> simple-interest discounting
    accrued: float
    amounts_exact: tuple[Fraction, ...]
    times_exact: tuple[Fraction, ...]
    accrued_exact: Fraction
    pay_dates: tuple[date, ...]
    settle: date


def make_strip(bond: FixedRateBond, settle: date) -> Strip:
    if settle < bond.issue_date:
        raise ValueError("settlement before issue date")
    sched = bond.schedule()
    flows = bond.cashflows()
    idx = [i for i, c in enumerate(flows) if c.pay_date > settle]
    if not idx:
        raise ValueError("bond has matured (no cash flow after settlement)")
    f = bond.comp_freq
    if bond.is_zero:
        conv = DayCount.ACT_ACT_ISDA if bond.day_count is DayCount.ACT_ACT_ICMA else bond.day_count
        t0 = year_fraction_exact(settle, sched[-1].end, conv) * f
        times = [t0]
    else:
        w = sched[idx[0]].remaining_periods(settle)
        times = [w + k for k in range(len(idx))]
    ex = [flows[i].amount_exact for i in idx]
    simple = bool(bond.last_period_simple and len(idx) == 1 and not bond.is_zero)
    ai = bond.accrued_exact(settle)
    return Strip(tuple(float(a) for a in ex), tuple(float(t) for t in times), f, simple, float(ai),
                 tuple(ex), tuple(times), ai, tuple(flows[i].pay_date for i in idx), settle)
