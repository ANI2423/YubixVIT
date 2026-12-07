"""Business-day calendars and date-roll conventions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"


@dataclass(frozen=True)
class Calendar:
    """Weekend + explicit holiday set. Holidays are *data*, never hard-coded."""
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: tuple[int, ...] = (5, 6)          # Mon=0 ... Sun=6

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        step = -1 if bdc is BusinessDayConvention.PRECEDING else 1
        r = d
        while not self.is_business_day(r):
            r += timedelta(days=step)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING and r.month != d.month:
            r = d
            while not self.is_business_day(r):
                r -= timedelta(days=1)
        return r

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        left = abs(n)
        while left:
            d += timedelta(days=step)
            if self.is_business_day(d):
                left -= 1
        return d


WEEKENDS_ONLY = Calendar()
