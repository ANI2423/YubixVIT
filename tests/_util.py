import random
from datetime import date, timedelta
from bondengine import FixedRateBond, DayCount

CONVS = [DayCount.THIRTY_360_US, DayCount.THIRTY_360_BB, DayCount.THIRTY_E_360, DayCount.ACT_360,
         DayCount.ACT_365F, DayCount.ACT_ACT_ISDA, DayCount.ACT_ACT_ICMA]


def random_bond(rng: random.Random, zero_ok=True) -> FixedRateBond:
    freq = rng.choice([1, 2, 4, 12] + ([0] if zero_ok else []))
    issue = date(2015, 1, 1) + timedelta(days=rng.randrange(0, 3000))
    maturity = issue + timedelta(days=rng.randrange(200, 365 * 25))
    fc = None
    if freq and rng.random() < 0.3:
        fc = issue + timedelta(days=rng.randrange(20, 400))
        if fc >= maturity:
            fc = None
    return FixedRateBond(issue, maturity, 0.0 if freq == 0 else round(rng.uniform(0, 0.12), 4), freq,
                         rng.choice(CONVS), first_coupon_date=fc, eom=rng.random() < 0.5)


def random_settle(rng: random.Random, b: FixedRateBond) -> date:
    span = (b.maturity - b.issue_date).days
    return b.issue_date + timedelta(days=rng.randrange(0, span - 1))
