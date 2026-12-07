"""Term-sheet model: schedule generation, cash flows and accrued interest."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from typing import Optional

from .calendars import BusinessDayConvention, Calendar, WEEKENDS_ONLY
from .daycount import (DayCount, add_months, is_eom, parse_day_count, year_fraction_exact)


@dataclass(frozen=True)
class Period:
    start: date            # unadjusted accrual start
    end: date              # unadjusted accrual end
    pay: date              # business-day adjusted payment date
    freq: int
    conv: DayCount
    eom: bool

    def yf(self, a: date, b: date) -> Fraction:
        """Accrual fraction of [a,b] inside this period under the bond's convention."""
        return year_fraction_exact(a, b, self.conv, freq=self.freq, anchor=self.end, eom=self.eom)

    def remaining_periods(self, settle: date) -> Fraction:
        """Regular-coupon-periods between settlement and period end (street-convention
        exponent of the first remaining flow). 30/360 family counts 30/360 days;
        every ACT convention uses actual days inside the (quasi-)coupon periods."""
        if settle >= self.end:
            return Fraction(0)
        if self.conv.is_30_360:
            return self.yf(settle, self.end) * self.freq
        return year_fraction_exact(settle, self.end, DayCount.ACT_ACT_ICMA,
                                   freq=self.freq, anchor=self.end, eom=self.eom) * self.freq


@dataclass(frozen=True)
class Cashflow:
    pay_date: date
    amount: float                # per 100 face
    amount_exact: Fraction       # per 100 face, exact rational
    is_final: bool


@dataclass(frozen=True)
class FixedRateBond:
    """Fixed coupon (or zero coupon when ``frequency == 0``) bullet bond.

    ``coupon_rate`` is a decimal (0.0575 = 5.75%). Cash flows are expressed per
    100 of face value; ``notional`` only scales the reported money amounts.
    """
    issue_date: date
    maturity: date
    coupon_rate: float
    frequency: int = 2
    day_count: DayCount | str = DayCount.THIRTY_360_US
    first_coupon_date: Optional[date] = None
    calendar: Calendar = WEEKENDS_ONLY
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    eom: bool = False
    redemption: float = 100.0
    yield_frequency: Optional[int] = None        # compounding of quoted yield; default = frequency (1 if zero)
    last_period_simple: bool = True               # street convention: simple interest in final period
    bond_id: str = ""

    def __post_init__(self):
        object.__setattr__(self, "day_count", parse_day_count(self.day_count))
        if self.frequency not in (0, 1, 2, 3, 4, 6, 12):
            raise ValueError("frequency must be one of 0,1,2,3,4,6,12")
        if self.maturity <= self.issue_date:
            raise ValueError("maturity must be after issue date")
        if self.frequency == 0 and self.coupon_rate != 0:
            raise ValueError("zero-coupon bond (frequency 0) must have coupon_rate 0")
        if self.first_coupon_date is not None and not (self.issue_date < self.first_coupon_date <= self.maturity):
            raise ValueError("first_coupon_date must lie in (issue_date, maturity]")
        if self.redemption <= 0:
            raise ValueError("redemption must be positive")

    @property
    def is_zero(self) -> bool:
        return self.frequency == 0

    @property
    def comp_freq(self) -> int:
        return self.yield_frequency or (self.frequency if self.frequency else 1)

    # ---------------------------------------------------------------- schedule
    def boundaries(self) -> list[date]:
        """Unadjusted accrual boundaries, generated *backwards from maturity* so the
        stub (if any) is always the first period."""
        if self.is_zero:
            return [self.issue_date, self.maturity]
        step = 12 // self.frequency
        eom = self.eom and is_eom(self.maturity)
        floor = self.first_coupon_date or self.issue_date
        grid, k = [self.maturity], 1
        while True:
            d = add_months(self.maturity, -k * step, eom)
            if d <= floor:
                break
            grid.append(d)
            k += 1
        grid.reverse()
        if self.first_coupon_date is not None and grid[0] != self.first_coupon_date:
            grid.insert(0, self.first_coupon_date)
        return [self.issue_date] + grid if grid[0] != self.issue_date else grid

    def schedule(self) -> tuple[Period, ...]:
        if "_sched" in self.__dict__:               # frozen dataclass: memoise via __dict__
            return self.__dict__["_sched"]
        b = self.boundaries()
        eom = self.eom and is_eom(self.maturity)
        freq = self.frequency or 1
        conv = DayCount.ACT_ACT_ISDA if self.is_zero and self.day_count is DayCount.ACT_ACT_ICMA else self.day_count
        res = tuple(Period(b[i], b[i + 1], self.calendar.adjust(b[i + 1], self.bdc), freq, conv, eom)
                    for i in range(len(b) - 1))
        self.__dict__["_sched"] = res
        return res

    # --------------------------------------------------------------- cash flows
    def cashflows(self) -> tuple[Cashflow, ...]:
        if "_flows" in self.__dict__:
            return self.__dict__["_flows"]
        rate = Fraction(Decimal(repr(self.coupon_rate)))
        red = Fraction(Decimal(repr(self.redemption)))
        per = self.schedule()
        out = []
        for i, p in enumerate(per):
            last = i == len(per) - 1
            amt = 100 * rate * p.yf(p.start, p.end)
            if last:
                amt += red
            out.append(Cashflow(p.pay, float(amt), amt, last))
        self.__dict__["_flows"] = tuple(out)
        return self.__dict__["_flows"]

    # ---------------------------------------------------------------- accrued
    def accrued_interest(self, settle: date) -> float:
        return float(self.accrued_exact(settle))

    def accrued_exact(self, settle: date) -> Fraction:
        """Accrued per 100 face. Zero inside the (rare) gap between an unadjusted
        accrual end and a later adjusted pay date."""
        rate = Fraction(Decimal(repr(self.coupon_rate)))
        for p in self.schedule():
            if p.start <= settle < p.end:
                return 100 * rate * p.yf(p.start, settle)
        return Fraction(0)
