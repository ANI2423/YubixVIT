"""Vectorised (NumPy) pricing of large bond books.

Cash-flow strips are padded to a rectangular (N, M) layout; padded cells have
amount 0 so they contribute exactly nothing. Rows are independent, so results
do not depend on batch composition or order (asserted in tests)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .bond import FixedRateBond
from .strip import make_strip

Y_LO, Y_HI = -0.5, 10.0


@dataclass
class Book:
    amounts: np.ndarray    # (N, M) per 100 face, zero padded
    times: np.ndarray      # (N, M) exponent in compounding periods
    freq: np.ndarray       # (N,)
    simple: np.ndarray     # (N,) bool
    accrued: np.ndarray    # (N,)

    @property
    def n(self) -> int:
        return self.amounts.shape[0]

    def take(self, sl) -> "Book":
        return Book(self.amounts[sl], self.times[sl], self.freq[sl], self.simple[sl], self.accrued[sl])

    def n_flows(self) -> np.ndarray:
        """Row length up to the last non-zero cash flow (NOT the count of non-zeros:
        a 0% coupon bond has zeros followed by a final redemption)."""
        nz = self.amounts != 0
        if nz.shape[1] == 0:
            return np.zeros(self.n, dtype=int)
        return np.where(nz.any(axis=1), nz.shape[1] - np.argmax(nz[:, ::-1], axis=1), 0)

    def trim(self) -> "Book":
        """Drop trailing all-padding columns (valid because padding is always trailing)."""
        m = int(self.n_flows().max()) if self.n else 0
        return Book(self.amounts[:, :m], self.times[:, :m], self.freq, self.simple, self.accrued)


def book_from_bonds(bonds: Sequence[FixedRateBond], settle: date | Sequence[date]) -> Book:
    settles = [settle] * len(bonds) if isinstance(settle, date) else list(settle)
    strips = [make_strip(b, d) for b, d in zip(bonds, settles)]
    m = max(len(s.amounts) for s in strips)
    n = len(strips)
    A, T = np.zeros((n, m)), np.zeros((n, m))
    for i, s in enumerate(strips):
        k = len(s.amounts)
        A[i, :k], T[i, :k] = s.amounts, s.times
    return Book(A, T, np.array([s.freq for s in strips], float),
                np.array([s.simple for s in strips]), np.array([s.accrued for s in strips]))


def _df(y, T, f, simple):
    """(N,M) discount factors and d/dy. y,f: (N,1); simple: (N,1) bool.
    The simple-interest branch (single remaining flow) is evaluated only on the
    few rows that need it; the compound branch costs one pow per cell."""
    u = 1.0 + y / f
    with np.errstate(all="ignore"):
        d = u ** (-T)
        dd = -(T / f) * d / u
    rows = np.nonzero(simple[:, 0])[0]
    if rows.size:
        a = T[rows] / f[rows]
        us = 1.0 + a * y[rows]
        d[rows], dd[rows] = 1.0 / us, -a / (us * us)
    return d, dd


def _rowsum(x: np.ndarray) -> np.ndarray:
    """Left-to-right row sum. np.sum(axis=1) uses pairwise blocking whose order depends
    on the row width, so zero padding would perturb results at the last ulp; a sequential
    cumulative sum is invariant to trailing zeros, making each bond's price independent
    of batch composition, padding and chunking (bit-for-bit)."""
    return np.cumsum(x, axis=1)[:, -1] if x.shape[1] else np.zeros(x.shape[0])


def dirty_price(book: Book, y: np.ndarray) -> np.ndarray:
    d, _ = _df(y[:, None], book.times, book.freq[:, None], book.simple[:, None])
    return _rowsum(book.amounts * d)


def clean_price(book: Book, y: np.ndarray) -> np.ndarray:
    return dirty_price(book, y) - book.accrued


def risk(book: Book, y: np.ndarray):
    """Returns dirty, modified duration, DV01 (per 100 face, per bp)."""
    d, dd = _df(y[:, None], book.times, book.freq[:, None], book.simple[:, None])
    p = _rowsum(book.amounts * d)
    slope = _rowsum(book.amounts * dd)
    return p, -slope / p, -slope * 1e-4


def solve_yield(book: Book, clean: np.ndarray, tol: float = 1e-12, max_iter: int = 100) -> np.ndarray:
    """Vectorised safeguarded Newton/bisection. Rows whose target is not bracketed
    by [Y_LO, Y_HI] return NaN instead of a wrong number."""
    target = np.asarray(clean, float) + book.accrued
    n = book.n
    lo, hi = np.full(n, Y_LO), np.full(n, Y_HI)
    ok = (dirty_price(book, lo) >= target) & (dirty_price(book, hi) <= target) & (target > 0)
    y = np.clip(np.full(n, 0.05), lo, hi)
    done = ~ok
    for _ in range(max_iter):
        d, dd = _df(y[:, None], book.times, book.freq[:, None], book.simple[:, None])
        p = _rowsum(book.amounts * d)
        slope = _rowsum(book.amounts * dd)
        err = p - target
        done |= np.abs(err) <= tol * np.maximum(1.0, np.abs(target))
        if done.all():
            break
        hi = np.where(err < 0, np.minimum(hi, y), hi)      # price too low -> yield too high
        lo = np.where(err > 0, np.maximum(lo, y), lo)
        with np.errstate(all="ignore"):
            yn = y - err / slope
        bad = ~((yn > lo) & (yn < hi))
        yn = np.where(bad, 0.5 * (lo + hi), yn)
        y = np.where(done, y, yn)
    y = np.where(ok, y, np.nan)
    return y


def chunked(fn, book: Book, arg: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """Apply fn(book_slice, arg_slice) over chunks to bound peak memory. Rows are
    sorted by cash-flow count first so each chunk's padding is minimal; results are
    returned in the caller's original order (rows are independent, so the sort is
    invisible to the maths)."""
    order = np.argsort(book.n_flows(), kind="stable")
    sb, sa = book.take(order), np.asarray(arg)[order]
    out = [fn(sb.take(slice(i, i + chunk)).trim(), sa[i:i + chunk]) for i in range(0, book.n, chunk)]
    res = np.empty(book.n)
    res[order] = np.concatenate(out)
    return res


def synthetic_book(n: int, seed: int = 7) -> tuple[Book, np.ndarray]:
    """Deterministic random book of regular-coupon bonds (no calendar logic) used for
    throughput measurement and stress tests. Returns (book, yields)."""
    rng = np.random.default_rng(seed)
    freq = rng.choice(np.array([1, 2, 4]), size=n).astype(float)
    years = rng.uniform(0.5, 30.0, size=n)
    coupon = rng.uniform(0.0, 0.12, size=n)
    ncf = np.maximum(1, np.ceil(years * freq)).astype(int)
    m = int(ncf.max())
    k = np.arange(m)[None, :]
    live = k < ncf[:, None]
    w = rng.uniform(0.05, 1.0, size=n)
    T = np.where(live, w[:, None] + k, 0.0)
    A = np.where(live, (100.0 * coupon / freq)[:, None], 0.0)
    A[np.arange(n), ncf - 1] += 100.0
    simple = ncf == 1
    y = rng.uniform(-0.005, 0.15, size=n)
    return Book(A, T, freq, simple, np.zeros(n)), y
