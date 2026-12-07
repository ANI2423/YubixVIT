# 💹 High-Precision Bond Pricing Engine

### A deterministic, vectorised fixed-income pricing engine built with Python and NumPy.

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized-013243?logo=numpy)](https://numpy.org/)
[![Testing](https://img.shields.io/badge/Tests-50%2B-success)](#-testing)
[![Precision](https://img.shields.io/badge/Precision-60--Digit%20Decimal-purple)](#-precision--validation)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://www.docker.com/)

---

## 🚀 Overview

Bond pricing isn't just about discounting cash flows. Real-world fixed-income instruments involve complex conventions, irregular coupon schedules, settlement rules, accrued interest, and risk calculations.

This project implements a **high-precision bond pricing engine** designed to handle these mechanics deterministically and efficiently.

Built as part of the **Yubi Challenge – Problem 1**, the engine supports fixed-rate and zero-coupon bonds, vectorised portfolio pricing, yield and risk analytics, zero-curve valuation, Z-spread calculations, and price-elasticity-based demand modelling.

**The goal:** Bring institutional-style bond pricing mechanics into a clean, reproducible Python implementation.

## ✨ Key Highlights

- ⚡ **Vectorised Pricing:** Price large bond portfolios efficiently using NumPy.
- 🎯 **High Precision:** Exact rational arithmetic for cash-flow construction and a 60-digit Decimal reference pricer.
- 📅 **Real-World Conventions:** Multiple day-count conventions, EOM schedules, stubs, and business-day adjustments.
- 📊 **Complete Risk Analytics:** Duration, convexity, and DV01.
- 📈 **Yield Analytics:** Price-to-yield and yield-to-price calculations with safeguarded numerical solving.
- 🏦 **Curve-Based Valuation:** Zero-curve pricing and Z-spread computation.
- 🧠 **Demand Modelling:** Constant-elasticity demand, logit demand, elasticity estimation, and profit-maximising quotes.
- 🐳 **Docker Ready:** Reproducible execution with a single command.

---

## 🏗️ System Architecture

```text
              sample_bonds.csv
                     |
                     ▼
                FixedRateBond
                     |
                     ▼
                  Schedule
                     |
                     ▼
                 Cash Flows
               (Exact Fractions)
                     |
                     ▼
                make_strip()
                     |
          ┌──────────┼───────────┐
          ▼          ▼           ▼
       Pricing     Batch       Curve
       Engine      Engine      Engine
          |          |           |
          ▼          ▼           ▼
      Yield &     Portfolio    Zero Curve
       Risk        Pricing     & Z-Spread
          |          |           |
          └──────────┼───────────┘
                     |
                     ▼
                Demand Model
                     |
                     ▼
            Elasticity & Optimal
                  Pricing
```

## 🧩 Core Modules

| Module | Responsibility |
|---|---|
| `daycount.py` | 30/360 US, BB, 30E, ACT/360, ACT/365F, ACT/ACT ISDA and ICMA |
| `calendars.py` | Weekend and holiday calendars with Following, Modified Following and Preceding adjustments |
| `bond.py` | Bond term sheets, backward schedule generation, EOM rules, stubs, cash flows and accrued interest |
| `strip.py` | Settlement-aware future cash flows and street-convention discounting exponents |
| `pricing.py` | Price/yield conversion, duration, convexity and DV01 |
| `batch.py` | NumPy vectorised portfolio pricing, risk and yield solving |
| `curve.py` | Log-linear discount-factor interpolation and Z-spread |
| `demand.py` | Elasticity estimation, confidence intervals, logit demand and profit optimisation |
| `reference.py` | Independent 60-digit Decimal pricing reference for numerical validation |

---

## ⚙️ Getting Started

### Prerequisites

- Python 3.12+
- NumPy (version pinned in `requirements.txt`)
- Docker (optional)

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

### 2. Install dependencies

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

Install requirements:

```bash
pip install -r requirements.txt
```

### 3. Run the engine

```bash
make run
```

### 4. Run the test suite

```bash
make test
```

**Alternative: Docker**

Build and execute without manually configuring Python:

```bash
docker build -t yubi-bond-engine .
docker run --rm yubi-bond-engine
```

---

## 📐 Supported Financial Mechanics

### 1. Day-Count Conventions

Supports:

- 30/360 US
- 30/360 Bond Basis
- 30E/360
- ACT/360
- ACT/365F
- ACT/ACT ISDA
- ACT/ACT ICMA

Day-count fractions are calculated using exact `Fraction` arithmetic.

### 2. Coupon Schedule Generation

- Backward generation from maturity.
- End-of-month (EOM) handling.
- Short and long first stubs.
- Regular and irregular coupon periods.
- Unadjusted accrual dates.
- Business-day-adjusted payment dates.

### 3. Bond Pricing

Supports:

- Fixed-rate coupon bonds.
- Zero-coupon bonds.
- Price per 100 face value.
- Periodic yield compounding.
- Fractional first-period discounting.
- Simple-interest discounting for the final remaining cash flow.

### 4. Risk Analytics

Calculates:

- Macaulay Duration
- Modified Duration
- Convexity
- DV01

### 5. Curve-Based Pricing

- Continuously compounded zero rates.
- ACT/365F time calculations.
- Log-linear discount-factor interpolation.
- Curve-based bond valuation.
- Z-spread calculation.

### 6. Demand and Price Optimisation

The demand module extends the pricing engine into economic decision-making.

It supports:

- Constant-elasticity demand.
- Logit demand.
- OLS elasticity estimation.
- Confidence intervals.
- Profit-maximising price quotations.
- Yield elasticity through the price-demand relationship.

---

## 🔬 Precision & Validation

Financial calculations require more than approximate numerical correctness.

This implementation uses multiple layers of numerical validation:

| Component | Approach |
|---|---|
| Coupon accrual | Exact rational arithmetic |
| Cash-flow construction | `Fraction` |
| Portfolio pricing | NumPy vectorisation |
| Reference valuation | 60-digit Decimal |
| Numerical solving | Safeguarded Newton / Bisection |
| Validation | Unit tests, edge cases and invariants |

An independent Decimal-based pricing implementation acts as a reference oracle to verify floating-point pricing accuracy.

---

## 🧪 Testing

The project includes **50+ tests** covering:

- Day-count convention edge cases.
- Coupon schedule generation.
- Stub and EOM behaviour.
- Business-day adjustments.
- Accrued interest.
- Price/yield round trips.
- Duration and convexity.
- Vectorised versus scalar pricing.
- Batch ordering and padding invariance.
- Chunking invariance.
- Decimal parity.
- Curve and Z-spread calculations.
- Demand estimation and optimisation.

Run all tests:

```bash
make test
```

---

## 📌 Important Pricing Conventions

To ensure reproducibility, the engine explicitly defines its financial conventions.

| Parameter | Convention |
|---|---|
| Price | Per 100 face value |
| Coupon rate | Decimal (e.g. `0.0575` = 5.75%) |
| Yield | Periodic street-convention compounding |
| Fractional period | Remaining days / period days |
| Final cash flow | Simple-interest discounting when one flow remains |
| Accrual dates | Unadjusted |
| Payment dates | Business-day adjusted |
| Settlement | Must be a business day |
| Zero curve | Continuously compounded |
| Curve time basis | ACT/365F |

**Important edge case:** If settlement falls between an unadjusted accrual end date and its adjusted payment date, the coupon is treated as unpaid and accrued interest is zero.

The final-period simple-interest behaviour can be switched using `last_period_simple=False`.

---

## 🎯 Why This Project Matters

This project combines several important areas of financial engineering and software development:

- Fixed-income mathematics and bond valuation.
- Numerical methods and root-finding algorithms.
- Financial market conventions.
- High-performance vectorised computing.
- Statistical modelling and demand optimisation.
- Precision engineering and automated testing.

Rather than implementing only a basic present-value formula, the engine focuses on the details that make financial software reliable in realistic scenarios.

---

## 🛠️ Technology Stack

| Technology | Usage |
|---|---|
| Python 3.12 | Core implementation |
| NumPy | Vectorised numerical computation |
| Fraction | Exact rational arithmetic |
| Decimal | High-precision reference calculations |
| Pytest | Automated testing |
| Docker | Containerised execution |
| Make | Simplified project commands |

---

## 👨‍💻 Built For

**Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine**

A financial engineering implementation focused on deterministic calculations, real-world bond conventions, numerical accuracy, and scalable portfolio analytics.

---

⭐ If you find this project interesting, consider giving the repository a star!

**Built with Python, financial mathematics, and precision in mind.**
