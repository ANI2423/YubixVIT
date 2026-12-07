import random
import unittest
from datetime import date

from bondengine import Calendar, DayCount, FixedRateBond, make_strip, price, ytm_from_clean
from bondengine.pricing import clean_price, dirty_price, risk, yield_from_clean
from bondengine.solver import SolverError
from tests._util import CONVS, random_bond, random_settle


class TestReferenceValues(unittest.TestCase):
    """Published reference values (Microsoft Excel PRICE / YIELD documentation examples)."""

    def test_excel_price_example(self):
        b = FixedRateBond(date(2007, 11, 15), date(2017, 11, 15), 0.0575, 2, DayCount.THIRTY_360_US)
        r = price(b, date(2008, 2, 15), 0.065)
        self.assertAlmostEqual(r.clean, 94.63436162, 7)
        self.assertAlmostEqual(r.accrued, 1.4375, 10)

    def test_excel_yield_example(self):
        b = FixedRateBond(date(2006, 11, 15), date(2016, 11, 15), 0.0575, 2, DayCount.THIRTY_360_US)
        r = ytm_from_clean(b, date(2008, 2, 15), 95.04287)
        self.assertAlmostEqual(r.yield_, 0.065, 6)


class TestInvariants(unittest.TestCase):
    def test_par_bond_prices_at_par_on_coupon_dates(self):
        # holds when a regular period is exactly 1/freq years: 30/360 family and ACT/ACT ICMA
        for conv in (DayCount.THIRTY_360_US, DayCount.THIRTY_360_BB, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ICMA):
            for freq in (1, 2, 4):
                b = FixedRateBond(date(2024, 3, 15), date(2034, 3, 15), 0.06, freq, conv,
                                  calendar=Calendar(weekend=()))
                for per in b.schedule()[:-1]:
                    s = make_strip(b, per.start)
                    self.assertAlmostEqual(clean_price(s, 0.06), 100.0, 9, msg=f"{conv} f={freq}")

    def test_act360_annual_coupon_is_larger_than_rate_so_price_above_par(self):
        b = FixedRateBond(date(2024, 3, 15), date(2034, 3, 15), 0.06, 1, DayCount.ACT_360,
                          calendar=Calendar(weekend=()))
        self.assertGreater(clean_price(make_strip(b, date(2025, 3, 15)), 0.06), 100.0)

    def test_dirty_equals_clean_on_coupon_date(self):
        b = FixedRateBond(date(2024, 3, 15), date(2034, 3, 15), 0.06, 2, DayCount.ACT_ACT_ICMA,
                          calendar=Calendar(weekend=()))
        s = make_strip(b, date(2025, 3, 15))
        self.assertEqual(s.accrued, 0.0)

    def test_roundtrip_price_yield_price(self):
        rng = random.Random(10)
        for _ in range(1500):
            b = random_bond(rng)
            st = random_settle(rng, b)
            s = make_strip(b, st)
            y = rng.uniform(-0.02, 0.4)
            c = clean_price(s, y)
            if c + s.accrued <= 0:
                continue
            y2 = yield_from_clean(s, c)
            self.assertAlmostEqual(clean_price(s, y2), c, 8)
            self.assertAlmostEqual(y2, y, 6)

    def test_price_strictly_decreasing_and_convex_in_yield(self):
        rng = random.Random(11)
        for _ in range(300):
            b = random_bond(rng)
            s = make_strip(b, random_settle(rng, b))
            ys = [-0.01 + 0.01 * k for k in range(20)]
            ps = [dirty_price(s, y) for y in ys]
            self.assertTrue(all(a > c for a, c in zip(ps, ps[1:])))
            self.assertTrue(all(a - 2 * c + d >= -1e-9 for a, c, d in zip(ps, ps[1:], ps[2:])))

    def test_analytic_risk_matches_finite_differences(self):
        rng = random.Random(12)
        h = 1e-5
        for _ in range(300):
            b = random_bond(rng)
            s = make_strip(b, random_settle(rng, b))
            y = rng.uniform(0.0, 0.15)
            r = risk(s, y)
            p0, pu, pd = dirty_price(s, y), dirty_price(s, y + h), dirty_price(s, y - h)
            self.assertAlmostEqual(r.modified, -(pu - pd) / (2 * h) / p0, 5)
            self.assertAlmostEqual(r.convexity, (pu - 2 * p0 + pd) / h ** 2 / p0, 2)
            self.assertAlmostEqual(r.dv01, -(pu - pd) / (2 * h) * 1e-4, 8)
            self.assertGreater(r.convexity, 0)
            self.assertGreater(r.macaulay, 0)

    def test_zero_coupon_macaulay_equals_maturity(self):
        b = FixedRateBond(date(2024, 1, 1), date(2029, 1, 1), 0.0, 0, DayCount.ACT_ACT_ISDA, yield_frequency=2)
        r = price(b, date(2024, 1, 1), 0.05)
        self.assertAlmostEqual(r.macaulay, 5.0, 3)
        self.assertAlmostEqual(r.clean, 100 / 1.025 ** 10, 9)

    def test_deterministic_bitwise(self):
        b = FixedRateBond(date(2024, 3, 15), date(2034, 3, 15), 0.06, 2, DayCount.ACT_ACT_ICMA)
        out = {price(b, date(2025, 1, 10), 0.0723).clean for _ in range(50)}
        self.assertEqual(len(out), 1)


class TestEdgeCases(unittest.TestCase):
    def test_matured_and_pre_issue_rejected(self):
        b = FixedRateBond(date(2024, 3, 15), date(2026, 3, 15), 0.06, 2)
        with self.assertRaises(ValueError):
            make_strip(b, date(2026, 3, 17))         # after the (Monday-adjusted) final payment
        with self.assertRaises(ValueError):
            make_strip(b, date(2024, 3, 14))

    def test_last_period_uses_simple_interest(self):
        b = FixedRateBond(date(2025, 3, 15), date(2026, 3, 15), 0.06, 2, DayCount.THIRTY_360_US)
        s = make_strip(b, date(2025, 12, 15))
        self.assertTrue(s.simple)
        w = 90 / 180
        self.assertAlmostEqual(dirty_price(s, 0.08), 103.0 / (1 + w * 0.08 / 2), 10)

    def test_negative_and_extreme_yields(self):
        b = FixedRateBond(date(2024, 1, 15), date(2044, 1, 15), 0.03, 2, DayCount.ACT_ACT_ICMA)
        s = make_strip(b, date(2025, 1, 15))
        for y in (-0.02, 0.0, 0.5, 3.0):
            c = clean_price(s, y)
            self.assertAlmostEqual(yield_from_clean(s, c), y, 7)

    def test_zero_yield_price_is_sum_of_cashflows(self):
        b = FixedRateBond(date(2024, 1, 15), date(2034, 1, 15), 0.05, 2, DayCount.ACT_ACT_ICMA)
        s = make_strip(b, date(2025, 1, 15))
        self.assertAlmostEqual(dirty_price(s, 0.0), sum(s.amounts), 10)

    def test_unreachable_price_raises_not_garbage(self):
        b = FixedRateBond(date(2024, 1, 15), date(2034, 1, 15), 0.05, 2)
        s = make_strip(b, date(2025, 1, 15))
        with self.assertRaises(SolverError):
            yield_from_clean(s, 1e7)            # above price at the -50% bracket edge
        with self.assertRaises(SolverError):
            yield_from_clean(s, -5.0)

    def test_leap_day_and_settlement_on_adjusted_pay_date(self):
        b = FixedRateBond(date(2024, 2, 29), date(2028, 2, 29), 0.0525, 2, DayCount.ACT_ACT_ICMA, eom=True)
        s = make_strip(b, date(2024, 2, 29))
        self.assertAlmostEqual(clean_price(s, 0.0525), 100.0, 9)
        # settle in the gap between an unadjusted accrual end (Sat) and its Monday pay date
        b2 = FixedRateBond(date(2024, 1, 15), date(2026, 8, 15), 0.05, 2, DayCount.THIRTY_360_US)
        p = [q for q in b2.schedule() if q.end.weekday() == 5][0]
        s2 = make_strip(b2, p.end)
        self.assertEqual(s2.accrued, 0.0)
        self.assertEqual(s2.times[0], 0.0)


if __name__ == "__main__":
    unittest.main()
