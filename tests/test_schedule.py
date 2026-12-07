import random
import unittest
from datetime import date

from bondengine import BusinessDayConvention as B, Calendar, DayCount, FixedRateBond
from bondengine.daycount import add_months
from tests._util import random_bond


class TestCalendar(unittest.TestCase):
    cal = Calendar(holidays=frozenset({date(2025, 5, 1), date(2025, 5, 2)}))

    def test_conventions(self):
        sat = date(2025, 8, 30)
        self.assertEqual(self.cal.adjust(sat, B.FOLLOWING), date(2025, 9, 1))
        self.assertEqual(self.cal.adjust(sat, B.MODIFIED_FOLLOWING), date(2025, 8, 29))   # would cross month
        self.assertEqual(self.cal.adjust(sat, B.PRECEDING), date(2025, 8, 29))
        self.assertEqual(self.cal.adjust(sat, B.UNADJUSTED), sat)

    def test_holidays_are_skipped(self):
        self.assertEqual(self.cal.adjust(date(2025, 5, 1), B.FOLLOWING), date(2025, 5, 5))
        self.assertEqual(self.cal.add_business_days(date(2025, 4, 30), 1), date(2025, 5, 5))


class TestSchedule(unittest.TestCase):
    def test_regular_schedule(self):
        b = FixedRateBond(date(2024, 1, 15), date(2027, 1, 15), 0.05, 2, DayCount.THIRTY_360_US)
        ends = [p.end for p in b.schedule()]
        self.assertEqual(ends, [add_months(date(2024, 1, 15), 6 * k) for k in range(1, 7)])

    def test_short_first_stub_generated_backwards(self):
        b = FixedRateBond(date(2024, 3, 1), date(2026, 1, 15), 0.05, 2, DayCount.ACT_ACT_ICMA)
        s = b.schedule()
        self.assertEqual(s[0].start, date(2024, 3, 1))
        self.assertEqual(s[0].end, date(2024, 7, 15))
        self.assertEqual(s[-1].end, date(2026, 1, 15))

    def test_long_first_coupon(self):
        b = FixedRateBond(date(2025, 1, 10), date(2032, 6, 30), 0.07, 2, DayCount.ACT_ACT_ICMA,
                          first_coupon_date=date(2025, 12, 30))
        s = b.schedule()
        self.assertEqual(s[0].end, date(2025, 12, 30))
        self.assertEqual(s[1].end, date(2026, 6, 30))
        # first coupon is ~11.7 months -> more than one regular coupon, less than two
        c0 = b.cashflows()[0].amount
        self.assertGreater(c0, 3.5)
        self.assertLess(c0, 7.0)

    def test_eom_schedule(self):
        b = FixedRateBond(date(2024, 2, 29), date(2028, 2, 29), 0.05, 2, DayCount.THIRTY_360_US, eom=True)
        ends = [p.end for p in b.schedule()]
        self.assertIn(date(2027, 8, 31), ends)
        self.assertIn(date(2026, 2, 28), ends)

    def test_random_schedules_are_contiguous_and_end_at_maturity(self):
        rng = random.Random(5)
        for _ in range(500):
            b = random_bond(rng)
            s = b.schedule()
            self.assertEqual(s[0].start, b.issue_date)
            self.assertEqual(s[-1].end, b.maturity)
            for p, q in zip(s, s[1:]):
                self.assertEqual(p.end, q.start)
            for p in s:
                self.assertLess(p.start, p.end)
                self.assertNotIn(p.pay.weekday(), (5, 6))

    def test_modified_following_stays_in_month_and_within_a_week(self):
        rng = random.Random(6)
        for _ in range(200):
            b = random_bond(rng)
            for p in b.schedule():
                self.assertLessEqual(abs((p.pay - p.end).days), 4)
                if p.pay > p.end:
                    self.assertEqual(p.pay.month, p.end.month)      # never rolls into the next month

    def test_validation(self):
        with self.assertRaises(ValueError):
            FixedRateBond(date(2025, 1, 1), date(2024, 1, 1), 0.05)
        with self.assertRaises(ValueError):
            FixedRateBond(date(2024, 1, 1), date(2025, 1, 1), 0.05, 5)
        with self.assertRaises(ValueError):
            FixedRateBond(date(2024, 1, 1), date(2025, 1, 1), 0.05, 0)


if __name__ == "__main__":
    unittest.main()
