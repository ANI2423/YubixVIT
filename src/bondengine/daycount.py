"""Day-count conventions and calendar-date arithmetic.

All year fractions are computed *exactly* as ``fractions.Fraction`` (integer day
counts over integer denominators) and only converted to ``float`` at the edge.
That is what lets the Decimal reference pricer in ``reference.py`` agree with the
float engine to ~1e-12 instead of inheriting accumulated float error.
"""
from __future__ import annotations

import calendar as _cal
from datetime import date, timedelta
from enum import Enum
from fractions import Fraction


class DayCount(str, Enum):
    THIRTY_360_US = "30/360 US"        # NASD, with end-of-February rule
    THIRTY_360_BB = "30/360 BB"        # ISDA "Bond Basis"
    THIRTY_E_360 = "30E/360"           # Eurobond basis
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"      # needs the coupon schedule (see icma_fraction)

    @property
    def is_30_360(self) -> bool:
        return self in (DayCount.THIRTY_360_US, DayCount.THIRTY_360_BB, DayCount.THIRTY_E_360)


_ALIASES = {
    "30/360": DayCount.THIRTY_360_US, "30U/360": DayCount.THIRTY_360_US,
    "30/360 US": DayCount.THIRTY_360_US, "BB": DayCount.THIRTY_360_BB,
    "30/360 BB": DayCount.THIRTY_360_BB, "30E/360": DayCount.THIRTY_E_360,
    "ACT/360": DayCount.ACT_360, "ACT/365": DayCount.ACT_365F, "ACT/365F": DayCount.ACT_365F,
    "ACT/ACT": DayCount.ACT_ACT_ICMA, "ACT/ACT ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT ISDA": DayCount.ACT_ACT_ISDA,
}


def parse_day_count(name: str | DayCount) -> DayCount:
    if isinstance(name, DayCount):
        return name
    try:
        return _ALIASES[name.strip().upper()]
    except KeyError:
        raise ValueError(f"unknown day-count convention {name!r}") from None


# ----------------------------------------------------------------- date maths
def is_eom(d: date) -> bool:
    return d.day == _cal.monthrange(d.year, d.month)[1]


def add_months(d: date, n: int, eom: bool = False) -> date:
    """d + n months. Day is clamped to month length; with ``eom`` an end-of-month
    anchor stays end-of-month (30 Apr + 1m -> 31 May rather than 30 May)."""
    y, m = divmod(d.year * 12 + (d.month - 1) + n, 12)
    m += 1
    last = _cal.monthrange(y, m)[1]
    day = last if (eom and is_eom(d)) else min(d.day, last)
    return date(y, m, day)


def _days_in_year(y: int) -> int:
    return 366 if _cal.isleap(y) else 365


# ------------------------------------------------------------ 30/360 variants
def days_30_360(d1: date, d2: date, conv: DayCount) -> int:
    y1, m1, a = d1.year, d1.month, d1.day
    y2, m2, b = d2.year, d2.month, d2.day
    if conv is DayCount.THIRTY_360_US:
        feb1 = d1.month == 2 and is_eom(d1)
        feb2 = d2.month == 2 and is_eom(d2)
        if feb1 and feb2:
            b = 30
        if feb1:
            a = 30
        if b == 31 and a >= 30:
            b = 30
        if a == 31:
            a = 30
    elif conv is DayCount.THIRTY_360_BB:
        if a == 31:
            a = 30
        if b == 31 and a == 30:
            b = 30
    elif conv is DayCount.THIRTY_E_360:
        a = min(a, 30)
        b = min(b, 30)
    else:  # pragma: no cover
        raise ValueError(conv)
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (b - a)


# ---------------------------------------------------------------- ACT/ACT
def _isda_fraction(d1: date, d2: date) -> Fraction:
    if d1.year == d2.year:
        return Fraction((d2 - d1).days, _days_in_year(d1.year))
    jan1_next = date(d1.year + 1, 1, 1)
    jan1_last = date(d2.year, 1, 1)
    return (Fraction((jan1_next - d1).days, _days_in_year(d1.year))
            + (d2.year - d1.year - 1)
            + Fraction((d2 - jan1_last).days, _days_in_year(d2.year)))


def icma_fraction(a: date, b: date, freq: int, anchor: date, eom: bool = False) -> Fraction:
    """ACT/ACT ICMA (ISMA-99 Rule 251) year fraction of [a, b].

    Notional regular periods are laid backwards from ``anchor`` (a period end)
    in steps of 12/freq months. Each overlap contributes days / (freq * days in
    that notional period). This handles regular periods (=1/freq), short stubs
    and long stubs (quasi-coupon periods) with one formula.
    """
    if b <= a:
        return Fraction(0)
    step = 12 // freq
    total = Fraction(0)
    k = 0
    q_hi = add_months(anchor, 0)
    # notional periods lying entirely after b contribute nothing; skip them
    while True:
        q_lo = add_months(anchor, -(k + 1) * step, eom)
        lo, hi = max(q_lo, a), min(q_hi, b)
        if hi > lo:
            total += Fraction((hi - lo).days, freq * (q_hi - q_lo).days)
        if q_lo <= a:
            break
        q_hi = q_lo
        k += 1
    return total


def year_fraction_exact(d1: date, d2: date, conv: DayCount, *, freq: int | None = None,
                        anchor: date | None = None, eom: bool = False) -> Fraction:
    """Exact year fraction between d1 and d2 (d2 >= d1 expected; negative allowed
    for the simple conventions via antisymmetry)."""
    if d2 < d1:
        return -year_fraction_exact(d2, d1, conv, freq=freq, anchor=anchor, eom=eom)
    if conv.is_30_360:
        return Fraction(days_30_360(d1, d2, conv), 360)
    days = (d2 - d1).days
    if conv is DayCount.ACT_360:
        return Fraction(days, 360)
    if conv is DayCount.ACT_365F:
        return Fraction(days, 365)
    if conv is DayCount.ACT_ACT_ISDA:
        return _isda_fraction(d1, d2)
    if conv is DayCount.ACT_ACT_ICMA:
        if not freq or anchor is None:
            raise ValueError("ACT/ACT ICMA needs freq and a period-end anchor")
        return icma_fraction(d1, d2, freq, anchor, eom)
    raise ValueError(conv)  # pragma: no cover


def year_fraction(d1: date, d2: date, conv: DayCount, **kw) -> float:
    return float(year_fraction_exact(d1, d2, conv, **kw))


__all__ = ["DayCount", "parse_day_count", "add_months", "is_eom", "year_fraction",
           "year_fraction_exact", "icma_fraction", "days_30_360", "timedelta"]
