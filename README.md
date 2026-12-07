# Yubi Challenge - Problem 1: High-Precision Bond Pricing Engine

Deterministic, vectorised pricing of fixed-rate and zero-coupon bonds with real term-sheet
mechanics (day counts, EOM rolls, stubs, business-day adjustment), analytic risk, curve /
Z-spread pricing, and a price-elasticity-of-demand module.

## Run (one command, ~15 s)

    make run            # or:  docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
    make test           # 50+ tests: unit, edge-case, invariants, Decimal parity

Pure Python 3.12 + NumPy (pinned in `requirements.txt`). No network access needed at run time.

## Execution flow

    data/sample_bonds.csv ──► FixedRateBond ──► schedule() ──► cashflows()   (exact Fractions)
                                                   │
                       settlement date ───────►  make_strip()  ── amounts, exponents, accrued
                                                   │
          ┌────────────────────────┬───────────────┴──────────────┬───────────────────────┐
     pricing.py (scalar)     batch.py (NumPy, N bonds)     curve.py (zero curve,     reference.py
     price<->yield, risk     padded (N,M) strips,          Z-spread)                 60-digit Decimal
                             vector Newton/bisection                                  parity oracle
                                                   │
                                        demand.py: elasticity fit, profit-max quote,
                                        yield elasticity  Q(P(y))

| Module | Role |
|---|---|
| `daycount.py` | 30/360 US, BB, 30E, ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA (exact `Fraction`s) |
| `calendars.py` | weekends + data-driven holidays; following / modified following / preceding |
| `bond.py` | term sheet, backwards-from-maturity schedule (short/long first stub, EOM), cash flows, accrued |
| `strip.py` | future flows + street-convention exponents for a settlement date |
| `pricing.py` | price from yield, yield from price (safeguarded Newton), Macaulay/modified duration, convexity, DV01 |
| `batch.py` | vectorised book pricing, risk and yield solve; order/padding/chunk invariant |
| `curve.py` | log-linear-DF zero curve, curve pricing, Z-spread |
| `demand.py` | constant-elasticity and logit demand, OLS elasticity fit + CI, profit-max price, yield elasticity |
| `reference.py` | independent Decimal pricer used to prove float accuracy |

## Conventions (be explicit - they matter)

* Prices are per 100 face; `coupon_rate` is a decimal (0.0575 = 5.75%).
* Yield is the street convention: periodic compounding at `yield_frequency`, fractional first
  period `w = remaining days / period days`; **simple-interest discounting when exactly one
  cash flow remains** (Excel/Bloomberg behaviour, switchable with `last_period_simple=False`).
* Coupons of ACT/ACT ICMA bonds are exactly `rate/freq` per regular period; stubs use quasi-coupon periods.
* Accrual dates are unadjusted; payment dates are business-day adjusted. Settlement must be a
  business day. If a settlement date falls between an unadjusted accrual end and its adjusted
  pay date, the coupon is treated as unpaid with zero accrued interest.
* Zero curve: continuously compounded, ACT/365F times, log-linear in discount factor.
