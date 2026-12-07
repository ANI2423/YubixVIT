import math
import unittest
from datetime import date

import numpy as np

from bondengine import Calendar, DayCount, FixedRateBond, make_strip
from bondengine.curve import ZeroCurve, clean_from_curve, dirty_from_curve, z_spread
from bondengine.daycount import year_fraction
from bondengine.demand import (ConstantElasticityDemand, LogitDemand, fit_constant_elasticity, yield_elasticity)
from bondengine.pricing import risk


class TestCurve(unittest.TestCase):
    curve = ZeroCurve((0.5, 1, 2, 5, 10), (0.05, 0.055, 0.06, 0.065, 0.07))
    bond = FixedRateBond(date(2024, 6, 1), date(2031, 6, 1), 0.06, 2, DayCount.ACT_ACT_ICMA, calendar=Calendar(weekend=()))

    def test_knots_are_reproduced_and_df_monotone(self):
        for t, r in zip(self.curve.tenors, self.curve.rates):
            self.assertAlmostEqual(self.curve.zero(t), r, 12)
        ts = np.linspace(0.01, 15, 400)
        dfs = [self.curve.df(t) for t in ts]
        self.assertTrue(all(a > b for a, b in zip(dfs, dfs[1:])))

    def test_flat_curve_equals_sum_of_exp(self):
        flat = ZeroCurve((1.0, 30.0), (0.05, 0.05))
        st = date(2025, 6, 1)
        s = make_strip(self.bond, st)
        expect = sum(a * math.exp(-0.05 * year_fraction(st, d, DayCount.ACT_365F)) for a, d in zip(s.amounts, s.pay_dates))
        self.assertAlmostEqual(dirty_from_curve(self.bond, st, flat), expect, 10)

    def test_z_spread_roundtrip(self):
        st = date(2025, 6, 1)
        for z in (-0.01, 0.0, 0.0123, 0.08):
            c = clean_from_curve(self.bond, st, self.curve, z)
            self.assertAlmostEqual(z_spread(self.bond, st, self.curve, c), z, 9)

    def test_bad_curve_rejected(self):
        with self.assertRaises(ValueError):
            ZeroCurve((1, 1), (0.05, 0.05))


class TestDemand(unittest.TestCase):
    def test_constant_elasticity_optimal_price_maximises_profit(self):
        d = ConstantElasticityDemand(100.0, 100.0, 4.0)
        c = 95.0
        p = d.optimal_price(c)
        self.assertAlmostEqual(p, c * 4 / 3, 12)
        prof = lambda x: (x - c) * d.quantity(x)
        for dx in (-0.5, -0.01, 0.01, 0.5):
            self.assertGreater(prof(p), prof(p + dx))
        with self.assertRaises(ValueError):
            ConstantElasticityDemand(1, 1, 0.9).optimal_price(1.0)

    def test_logit_elasticity_matches_numeric_and_optimum_is_stationary(self):
        d = LogitDemand(100.0, 0.8, 101.0)
        p, h = 100.3, 1e-6
        num = -(d.quantity(p + h) - d.quantity(p - h)) / (2 * h) * p / d.quantity(p)
        self.assertAlmostEqual(d.elasticity(p), num, 5)
        c = 99.0
        star = d.optimal_price(c)
        prof = lambda x: (x - c) * d.quantity(x)
        self.assertGreater(prof(star), prof(star - 0.05))
        self.assertGreater(prof(star), prof(star + 0.05))
        # first-order condition  P* = c + P*/eps(P*)  <=>  eps(P*) (P* - c) = P*   (Lerner rule)
        self.assertAlmostEqual(d.elasticity(star) * (star - c), star, 4)

    def test_fit_recovers_true_elasticity_inside_ci(self):
        rng = np.random.default_rng(5)
        p = 100 * np.exp(rng.normal(0, 0.02, 200))
        q = 10 * (p / 100) ** -12.0 * np.exp(rng.normal(0, 0.1, 200))
        fit = fit_constant_elasticity(p, q)
        self.assertLess(fit.ci95[0], 12.0)
        self.assertGreater(fit.ci95[1], 12.0)
        self.assertGreater(fit.r2, 0.5)
        with self.assertRaises(ValueError):
            fit_constant_elasticity([100, 100, 100], [1, 2, 3])

    def test_yield_elasticity_matches_finite_difference(self):
        bond = FixedRateBond(date(2024, 6, 1), date(2034, 6, 1), 0.05, 2, DayCount.ACT_ACT_ICMA, calendar=Calendar(weekend=()))
        s = make_strip(bond, date(2025, 6, 1))
        y, eps = 0.05, 20.0
        from bondengine.pricing import clean_price
        q = lambda yy: (clean_price(s, yy) / 100.0) ** -eps          # Q(P(y)) with P = clean price
        h = 1e-6
        num = (math.log(q(y + h)) - math.log(q(y - h))) / (math.log(y + h) - math.log(y - h))
        r = risk(s, y)
        # exact link uses dirty-price duration; clean differs by accrued/clean -> tolerance
        self.assertAlmostEqual(yield_elasticity(eps, r.modified, y), num, delta=0.02 * abs(num) + 1e-6)


if __name__ == "__main__":
    unittest.main()
