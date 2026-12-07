# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Aniruddha Thorat
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11060
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Price fixed-rate and zero-coupon bonds deterministically and at high throughput from term sheets (day counts, schedules, stubs, calendars) and market data (yield, zero curve), return risk, and model how demand responds to price.

## 2. Solution Approach with Use Case
A desk loads a term sheet and a settlement date, then:
1. `FixedRateBond` builds the schedule backwards from maturity (short/long first stub, EOM rolls, business-day-adjusted pay dates).
2. `make_strip` yields future cash flows with street-convention exponents and accrued interest.
3. Price from yield or yield from price; get Macaulay/modified duration, convexity, DV01.
4. Price off a zero curve; solve Z-spread.
5. Book-level repricing runs through the NumPy batch kernel.
6. `demand.py` fits price elasticity from order flow, returns the profit-maximising quote, and converts it to yield elasticity.

Trade-offs: exact `Fraction` arithmetic for dates and cash flows with float64 only in the discounting hot loop; Newton with a bisection bracket (cannot diverge); NumPy rather than Cython/Rust (portable, one pinned dependency).

## 3. User Interface
CLI (`python -m bondengine`) reading `data/sample_bonds.csv` and `data/sample_curve.csv`; writes `outputs/results.json`. No GUI.

## 4. System Architecture & Technical Approach
Dirty price: P(y) = Σ CFᵢ·(1+y/f)^(−tᵢ), t₁ = remaining fraction of the current coupon period, tᵢ₊₁ = tᵢ+1. With one cash flow left, discounting is simple-interest, 1/(1+t·y/f) (Excel/Bloomberg convention). Clean = dirty − accrued. Derivatives are analytic, so modified duration = −P′/P and convexity = P″/P. ACT/ACT ICMA uses quasi-coupon periods, so regular coupons are exactly rate/f and stubs follow one formula. Z-spread solves Σ CFᵢ·DF(tᵢ)·e^(−z·tᵢ) = P. Demand: Q = q₀(P/p₀)^−ε, optimum P* = cε/(ε−1) (Lerner rule); yield elasticity = ε·D_mod·y by the chain rule through dP/dy = −D·P; ε is estimated by log-log OLS with a 95% CI.

Batch: padded (N, M) arrays, one `pow` per cell, vectorised Newton/bisection, rows sorted by length to limit padding, chunked to bound memory.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed and tested (51 tests):
- **Parity:** float engine vs independent 60-digit Decimal pricer: worst relative error 1.7e−14 over 2,000 random bonds; batch = scalar.
- **Round trip:** price→yield→price to 1e−8, including negative and extreme yields.
- **Par:** a bond priced at its coupon yield on a coupon date is exactly 100 (30/360 family, ACT/ACT ICMA).
- **Shape:** price strictly decreasing and convex in yield; analytic risk matches finite differences.
- **Batch composition independence:** bit-identical under permutation, padding and chunk size.
- **Reference:** reproduces Excel's published PRICE/YIELD examples.
- **Failure mode:** unreachable prices raise or return NaN, never a wrong yield.
- **Edge cases:** leap day, EOM, long/short stubs, zero coupon, matured or pre-issue settlement, weekend/holiday roll, settlement in the accrual/pay-date gap.


## 6. Empirical Benchmarks & Performance Metrics
Environment: sandbox, 1 vCPU, Python 3.12.3, NumPy 2.5.4, 1M synthetic bonds (1–30y, f∈{1,2,4}, yields −0.5%–15%), seeded, single thread.

| Metric | Result |
|---|---|
| Batch clean price | 446k bonds/s (2.24 s per 1M) |
| Batch yield solve | 95k bonds/s, max round-trip error 1.6e−11 |
| Single-bond call latency | p50 11 µs, p99 36 µs |
| Pure-Python scalar baseline | 35k bonds/s (so ≈13× vectorised speedup) |
| Term sheet → strip | 2.2k/s cold, 20k/s with cached schedule |

Synthetic books exercise discounting only; term-sheet expansion is reported separately.

## 7. Trade-Off Analysis & Scalability Limits
At 10× (10M bonds):
- **Yield solve** (~105 s) dominates, since each Newton pass costs a full `pow`. Remedy: shard across processes, warm-start from the prior yield, or use a compiled kernel (Numba/Rust).
- **Term-sheet expansion** at ~2k/s cold becomes the real bottleneck. Remedy: persist strips, price only on market ticks, and parallelise expansion.
- **Padded memory** is O(N·M). Remedy: ragged/CSR layout.

Out of scope: callable, floating-rate, amortising bonds; ex-coupon periods.

## 8. AI Assistance Audit Log
Tools: **Claude (Anthropic)** generated the code and tests; I reviewed, ran and own them.

Flaws found and fixed in this build:
1. **Padding-dependent floats.** `np.sum(axis=1)` uses pairwise blocking tied to row width, so zero padding changed prices by 1 ulp. My bit-identity test caught it; row sums are now sequential `cumsum`.
2. **Truncated redemption.** `trim()` sized columns by the *count* of non-zero flows, which would cut off the 100 on a 0%-coupon periodic bond. Fixed to the last non-zero index, with a regression test.
3. **Invalid invariants.** The AI asserted par pricing at the coupon yield for every convention; this is false for ACT/360 (annual coupon = 6·365/360). It also supplied an Excel reference value I could not verify; I deleted it.
