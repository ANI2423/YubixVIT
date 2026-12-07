"""End-to-end demo + benchmark:  python -m bondengine [--settle YYYY-MM-DD] [--bench-n N]"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from datetime import date
from pathlib import Path

import numpy as np

from . import batch
from .bond import FixedRateBond
from .curve import ZeroCurve, clean_from_curve, z_spread
from .daycount import parse_day_count
from .demand import ConstantElasticityDemand, fit_constant_elasticity, yield_elasticity
from .pricing import ytm_from_clean, price
from .strip import make_strip

ROOT = Path(__file__).resolve().parents[2]


def load_bonds(path: Path):
    rows = list(csv.DictReader(path.open()))
    bonds, quotes = [], []
    for r in rows:
        bonds.append(FixedRateBond(
            issue_date=date.fromisoformat(r["issue"]), maturity=date.fromisoformat(r["maturity"]),
            coupon_rate=float(r["coupon"]), frequency=int(r["freq"]), day_count=parse_day_count(r["daycount"]),
            first_coupon_date=date.fromisoformat(r["first_coupon"]) if r["first_coupon"] else None,
            eom=r["eom"].lower() == "true", bond_id=r["id"]))
        quotes.append(float(r["clean_price"]))
    return bonds, quotes


def load_curve(path: Path) -> ZeroCurve:
    rows = list(csv.DictReader(path.open()))
    return ZeroCurve(tuple(float(r["tenor_years"]) for r in rows), tuple(float(r["zero_rate"]) for r in rows))


def demo(settle: date, out: Path) -> dict:
    bonds, quotes = load_bonds(ROOT / "data" / "sample_bonds.csv")
    curve = load_curve(ROOT / "data" / "sample_curve.csv")
    print(f"\n=== Pricing sample book, settlement {settle} ===")
    print(f"{'id':<20}{'YTM %':>8}{'clean':>10}{'accrued':>10}{'ModDur':>8}{'Convex':>9}{'DV01':>9}{'Z-sprd bp':>11}")
    results = []
    for b, q in zip(bonds, quotes):
        try:
            s = make_strip(b, settle)
        except ValueError as e:
            print(f"{b.bond_id:<20} skipped: {e}")
            continue
        r = ytm_from_clean(b, settle, q)
        z = z_spread(b, settle, curve, q) * 1e4
        print(f"{b.bond_id:<20}{r.yield_*100:>8.4f}{r.clean:>10.4f}{r.accrued:>10.4f}"
              f"{r.modified:>8.3f}{r.convexity:>9.2f}{r.dv01:>9.5f}{z:>11.1f}")
        back = price(b, settle, r.yield_).clean
        assert abs(back - q) < 1e-9, "price->yield->price round trip broken"
        results.append(dict(id=b.bond_id, ytm=r.yield_, clean=r.clean, accrued=r.accrued, dirty=r.dirty,
                            macaulay=r.macaulay, modified=r.modified, convexity=r.convexity, dv01=r.dv01,
                            z_spread_bp=z, curve_clean=clean_from_curve(b, settle, curve)))

    # --- price elasticity of demand on the first bond
    b0, q0 = bonds[0], quotes[0]
    r0 = ytm_from_clean(b0, settle, q0)
    rng = np.random.default_rng(11)
    prices = q0 * np.exp(rng.normal(0, 0.01, 60))
    qty = 50.0 * (prices / q0) ** -45.0 * np.exp(rng.normal(0, 0.05, 60))  # ground truth eps = 45
    fit = fit_constant_elasticity(prices, qty)
    dm = ConstantElasticityDemand(50.0, q0, fit.eps)
    print(f"\n=== Demand elasticity ({b0.bond_id}, synthetic order flow) ===")
    print(f"estimated price elasticity {fit.eps:.3f} (95% CI {fit.ci95[0]:.3f}..{fit.ci95[1]:.3f}, R2 {fit.r2:.3f})")
    cost = q0 - 0.25
    print(f"monopoly profit-max clean price at dealer cost {cost:.3f}: {dm.optimal_price(cost):.4f}")
    print(f"yield elasticity of demand: {yield_elasticity(fit.eps, r0.modified, r0.yield_):.3f}")
    demand = dict(eps=fit.eps, ci95=fit.ci95, optimal_price=dm.optimal_price(cost),
                  yield_elasticity=yield_elasticity(fit.eps, r0.modified, r0.yield_))
    out.mkdir(exist_ok=True)
    return dict(settle=str(settle), bonds=results, demand=demand)


def bench(n: int, batch_size: int = 100_000, sub: int = 10_000) -> dict:
    """Streams n synthetic bonds in batches (peak memory stays ~O(batch_size * 120))."""
    print(f"\n=== Throughput benchmark: {n:,} synthetic bonds (1 thread) ===")
    price_fn = lambda bk, yy: batch.clean_price(bk, yy)
    yield_fn = lambda bk, c: batch.solve_yield(bk, c)
    bk, yy = batch.synthetic_book(batch_size, seed=0)
    batch.chunked(price_fn, bk, yy, sub)                                       # warm-up
    t_price = t_yield = 0.0
    err, done, i = 0.0, 0, 0
    while done < n:
        m = min(batch_size, n - done)
        bk, yy = batch.synthetic_book(m, seed=1000 + i)
        t0 = time.perf_counter()
        px = batch.chunked(price_fn, bk, yy, sub)
        t_price += time.perf_counter() - t0
        t0 = time.perf_counter()
        ys = batch.chunked(yield_fn, bk, px, sub)
        t_yield += time.perf_counter() - t0
        err = max(err, float(np.nanmax(np.abs(ys - yy))))
        done, i = done + m, i + 1
    lat = []
    for j in range(1000):                                    # latency of a single-bond request
        one = bk.take(slice(j, j + 1)).trim()
        t0 = time.perf_counter()
        batch.clean_price(one, yy[j:j + 1])
        lat.append((time.perf_counter() - t0) * 1e6)
    p50, p99 = np.percentile(lat, [50, 99])
    res = dict(n=n, price_bonds_per_s=n / t_price, yield_bonds_per_s=n / t_yield, price_seconds=t_price,
               yield_seconds=t_yield, max_abs_yield_roundtrip_err=err,
               single_call_p50_us=float(p50), single_call_p99_us=float(p99),
               env=dict(python=platform.python_version(), numpy=np.__version__, machine=platform.machine()))
    print(f"price : {n / t_price:>12,.0f} bonds/s  ({t_price:.2f}s)")
    print(f"yield : {n / t_yield:>12,.0f} bonds/s  ({t_yield:.2f}s), max |y - y_roundtrip| = {err:.2e}")
    print(f"single-bond call latency: p50 {p50:.0f}us  p99 {p99:.0f}us (numpy call overhead dominated)")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bondengine")
    ap.add_argument("--settle", default="2026-12-07")
    ap.add_argument("--bench-n", type=int, default=1_000_000)
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    result = demo(date.fromisoformat(a.settle), out)
    result["benchmark"] = bench(a.bench_n)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(f"\nresults written to {out / 'results.json'}")


if __name__ == "__main__":
    main()
