"""Cross-implementation parity and batch invariants (the 'empirical proof' suite)."""
import random
import unittest
from datetime import date
from decimal import Decimal

import numpy as np

from bondengine import batch, make_strip
from bondengine.pricing import clean_price, dirty_price, yield_from_clean
from bondengine.reference import clean_price_decimal, dirty_price_decimal
from tests._util import random_bond, random_settle


class TestDecimalParity(unittest.TestCase):
    def test_float_engine_matches_60_digit_decimal_reference(self):
        rng = random.Random(21)
        worst = 0.0
        for _ in range(2000):
            b = random_bond(rng)
            s = make_strip(b, random_settle(rng, b))
            y = rng.uniform(-0.02, 0.35)
            ref = dirty_price_decimal(s, y)
            rel = abs(Decimal(dirty_price(s, y)) - ref) / ref
            worst = max(worst, float(rel))
            self.assertLess(rel, Decimal("1e-13"))
            self.assertLess(abs(Decimal(clean_price(s, y)) - clean_price_decimal(s, y)), Decimal("1e-10"))
        print(f"\n   worst relative error vs Decimal reference over 2000 bonds: {worst:.2e}")


class TestBatchParity(unittest.TestCase):
    def setUp(self):
        rng = random.Random(22)
        self.bonds, self.settles, self.ys = [], [], []
        for _ in range(400):
            b = random_bond(rng)
            self.bonds.append(b)
            self.settles.append(random_settle(rng, b))
            self.ys.append(rng.uniform(-0.01, 0.3))
        self.book = batch.book_from_bonds(self.bonds, self.settles)
        self.y = np.array(self.ys)

    def test_batch_equals_scalar(self):
        px = batch.clean_price(self.book, self.y)
        for i, (b, st, y) in enumerate(zip(self.bonds, self.settles, self.ys)):
            self.assertAlmostEqual(px[i], clean_price(make_strip(b, st), y), 9)

    def test_batch_yield_solver_equals_scalar(self):
        px = batch.clean_price(self.book, self.y)
        ys = batch.solve_yield(self.book, px)
        for i, (b, st) in enumerate(zip(self.bonds, self.settles)):
            self.assertAlmostEqual(ys[i], yield_from_clean(make_strip(b, st), px[i]), 7)

    def test_row_independence_under_permutation_and_chunking(self):
        px = batch.clean_price(self.book, self.y)
        perm = np.random.default_rng(0).permutation(self.book.n)
        px_perm = batch.clean_price(self.book.take(perm), self.y[perm])
        self.assertTrue(np.array_equal(px[perm], px_perm))             # bit-identical
        for chunk in (1, 7, 64, 1000):
            self.assertTrue(np.array_equal(px, batch.chunked(batch.clean_price, self.book, self.y, chunk)))

    def test_padding_does_not_change_prices(self):
        wide = batch.Book(np.pad(self.book.amounts, ((0, 0), (0, 25))), np.pad(self.book.times, ((0, 0), (0, 25))),
                          self.book.freq, self.book.simple, self.book.accrued)
        self.assertTrue(np.array_equal(batch.clean_price(self.book, self.y), batch.clean_price(wide, self.y)))

    def test_zero_percent_coupon_periodic_bond_keeps_redemption_when_trimmed(self):
        # regression: trim() once sized columns by count of non-zeros and dropped the final 100
        from datetime import date as d
        from bondengine import FixedRateBond, DayCount
        bonds = [FixedRateBond(d(2024, 1, 15), d(2034, 1, 15), 0.0, 2, DayCount.ACT_ACT_ICMA),
                 FixedRateBond(d(2024, 1, 15), d(2026, 1, 15), 0.05, 2, DayCount.ACT_ACT_ICMA)]
        bk = batch.book_from_bonds(bonds, d(2025, 1, 15))
        y = np.array([0.05, 0.05])
        full = batch.clean_price(bk, y)
        self.assertTrue(np.array_equal(full, batch.chunked(batch.clean_price, bk, y, 1)))
        self.assertAlmostEqual(full[0], 100 / 1.025 ** 18, 9)

    def test_risk_matches_scalar(self):
        from bondengine.pricing import risk
        p, mod, dv01 = batch.risk(self.book, self.y)
        for i in range(0, 400, 7):
            r = risk(make_strip(self.bonds[i], self.settles[i]), self.ys[i])
            self.assertAlmostEqual(mod[i], r.modified, 9)
            self.assertAlmostEqual(dv01[i], r.dv01, 9)

    def test_unsolvable_rows_become_nan_not_garbage(self):
        px = batch.clean_price(self.book, self.y)
        px[3] = 1e9
        px[5] = -10.0
        ys = batch.solve_yield(self.book, px)
        self.assertTrue(np.isnan(ys[3]) and np.isnan(ys[5]))
        self.assertTrue(np.isfinite(np.delete(ys, [3, 5])).all())

    def test_synthetic_stress_roundtrip(self):
        book, y = batch.synthetic_book(20000, seed=3)
        px = batch.chunked(batch.clean_price, book, y, 5000)
        ys = batch.chunked(batch.solve_yield, book, px, 5000)
        self.assertLess(np.nanmax(np.abs(ys - y)), 1e-8)
        self.assertFalse(np.isnan(ys).any())


if __name__ == "__main__":
    unittest.main()
