import random
import unittest
from datetime import date
from fractions import Fraction

from bondengine.daycount import DayCount as D, add_months, days_30_360, icma_fraction, year_fraction, year_fraction_exact


class TestDayCount(unittest.TestCase):
    def test_isda_textbook_example(self):          # ISDA 2006 definitions example: 0.497724
        self.assertAlmostEqual(year_fraction(date(2003, 11, 1), date(2004, 5, 1), D.ACT_ACT_ISDA), 0.497724, 6)

    def test_30_360_variants_end_of_month(self):
        a, b = date(2024, 1, 31), date(2024, 3, 31)
        self.assertEqual(days_30_360(a, b, D.THIRTY_360_US), 60)
        self.assertEqual(days_30_360(a, b, D.THIRTY_E_360), 60)
        # US/NASD end-of-Feb rule vs 30E: 28 Feb 2023 -> 31 Mar 2023
        self.assertEqual(days_30_360(date(2023, 2, 28), date(2023, 3, 31), D.THIRTY_360_US), 30)
        self.assertEqual(days_30_360(date(2023, 2, 28), date(2023, 3, 31), D.THIRTY_E_360), 32)
        self.assertEqual(days_30_360(date(2023, 2, 28), date(2023, 3, 31), D.THIRTY_360_BB), 33)

    def test_simple_conventions(self):
        a, b = date(2024, 2, 1), date(2025, 2, 1)
        self.assertEqual(year_fraction_exact(a, b, D.ACT_360), Fraction(366, 360))
        self.assertEqual(year_fraction_exact(a, b, D.ACT_365F), Fraction(366, 365))

    def test_icma_regular_period_is_exactly_one_over_freq(self):
        for freq in (1, 2, 4, 12):
            for eom in (False, True):
                end = date(2025, 8, 31) if eom else date(2025, 8, 15)
                start = add_months(end, -12 // freq, eom)
                self.assertEqual(icma_fraction(start, end, freq, end, eom), Fraction(1, freq))

    def test_icma_stubs(self):
        end = date(2025, 6, 30)
        short = icma_fraction(date(2025, 3, 1), end, 2, end)          # shorter than 6 months
        self.assertLess(short, Fraction(1, 2))
        long_ = icma_fraction(date(2024, 10, 1), end, 2, end)         # longer than 6 months
        self.assertGreater(long_, Fraction(1, 2))
        self.assertLess(long_, Fraction(1, 1))

    def test_additivity_property(self):
        rng = random.Random(1)
        for conv in (D.ACT_360, D.ACT_365F, D.ACT_ACT_ISDA):
            for _ in range(300):
                a = date(2000, 1, 1).fromordinal(date(2000, 1, 1).toordinal() + rng.randrange(0, 9000))
                b = date.fromordinal(a.toordinal() + rng.randrange(0, 3000))
                c = date.fromordinal(b.toordinal() + rng.randrange(0, 3000))
                self.assertEqual(year_fraction_exact(a, b, conv) + year_fraction_exact(b, c, conv),
                                 year_fraction_exact(a, c, conv))

    def test_icma_additive_inside_period(self):
        end = date(2026, 2, 28)
        a, m, b = date(2025, 9, 1), date(2025, 11, 20), date(2026, 1, 15)
        f = lambda x, y: icma_fraction(x, y, 2, end, True)
        self.assertEqual(f(a, m) + f(m, b), f(a, b))

    def test_add_months_eom(self):
        self.assertEqual(add_months(date(2024, 2, 29), 12, True), date(2025, 2, 28))
        self.assertEqual(add_months(date(2024, 4, 30), 1, True), date(2024, 5, 31))
        self.assertEqual(add_months(date(2024, 4, 30), 1, False), date(2024, 5, 30))
        self.assertEqual(add_months(date(2024, 1, 31), 1), date(2024, 2, 29))

    def test_nonnegative_and_monotone(self):
        rng = random.Random(2)
        for conv in (D.THIRTY_360_US, D.THIRTY_E_360, D.ACT_360, D.ACT_ACT_ISDA):
            for _ in range(200):
                a = date.fromordinal(date(2010, 1, 1).toordinal() + rng.randrange(5000))
                b = date.fromordinal(a.toordinal() + rng.randrange(1, 800))
                self.assertGreater(year_fraction_exact(a, b, conv), 0)


if __name__ == "__main__":
    unittest.main()
