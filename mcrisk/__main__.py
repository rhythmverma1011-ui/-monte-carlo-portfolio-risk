"""Command line entry point:  python -m mcrisk [options]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import backtest, report, risk, stress
from .data import get_prices, log_returns
from .simulate import MODELS, fit_t_dof, portfolio_paths, simulate

DEFAULT_WEIGHTS = {"US_Equity": 0.35, "Intl_Equity": 0.15, "EM_Equity": 0.10,
                   "US_Treasury": 0.20, "Corp_Bond": 0.10, "Gold": 0.10}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Monte Carlo portfolio risk simulation")
    p.add_argument("--prices", help="CSV with Date + one price column per asset (default: synthetic sample)")
    p.add_argument("--weights", help='JSON dict, e.g. \'{"SPY":0.6,"TLT":0.4}\' (default: equal or sample mix)')
    p.add_argument("--value", type=float, default=1_000_000)
    p.add_argument("--horizon", type=int, default=10, help="trading days")
    p.add_argument("--sims", type=int, default=20_000)
    p.add_argument("--alpha", type=float, default=0.99)
    p.add_argument("--window", type=int, default=500, help="backtest estimation window (days)")
    p.add_argument("--bt-sims", type=int, default=5_000, help="simulations per backtest day")
    p.add_argument("--no-backtest", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="reports")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    t0 = time.time()
    prices = get_prices(a.prices)
    rets = log_returns(prices)
    assets = list(prices.columns)

    if a.weights:
        wmap = json.loads(a.weights)
    elif set(DEFAULT_WEIGHTS) == set(assets):
        wmap = DEFAULT_WEIGHTS
    else:
        wmap = {k: 1 / len(assets) for k in assets}
    missing = set(wmap) - set(assets)
    if missing:
        raise SystemExit(f"weights reference unknown assets: {missing}")
    w = np.array([wmap.get(k, 0.0) for k in assets])
    if not np.isclose(w.sum(), 1.0):
        raise SystemExit(f"weights must sum to 1 (got {w.sum():.4f})")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dof = fit_t_dof(rets.values, w)
    print(f"{len(rets)} daily returns, {len(assets)} assets; fitted Student-t dof = {dof:.1f}")

    summaries, pnls, var_es = {}, {}, {}
    for m in MODELS:
        sims = simulate(m, rets, w, a.horizon, a.sims, seed=a.seed, dof=dof)
        paths = portfolio_paths(sims, w, a.value)
        summaries[m] = risk.summarize(paths, a.value)
        pnls[m] = paths[:, -1] - a.value
        var_es[m] = (risk.var(pnls[m], a.alpha), risk.expected_shortfall(pnls[m], a.alpha))
        if m == "normal":
            report.fan_chart(paths, a.value, out / "fan_chart.png", m)
            ci = risk.var_ci(pnls[m], a.alpha)
        if m == "student_t":
            contrib = dict(zip(assets, risk.risk_contributions(sims, w, a.value, a.alpha)))
        print(f"  {m:<10} VaR {var_es[m][0]:>12,.0f}   ES {var_es[m][1]:>12,.0f}")
    report.pnl_distribution(pnls, var_es, out / "pnl_distribution.png", a.alpha)
    param = risk.parametric_var(rets.values, w, a.value, a.horizon, a.alpha)

    bt_results = {}
    if not a.no_backtest:
        for m in MODELS:
            bt = backtest.rolling_var(rets, w, m, a.alpha, a.window, a.bt_sims, seed=a.seed)
            bt_results[m] = backtest.evaluate(bt, a.alpha)
            bt.to_csv(out / f"backtest_{m}.csv")
            report.backtest_chart(bt, out / f"backtest_{m}.png", m, a.alpha)
            r = bt_results[m]
            print(f"  backtest {m:<10} exceptions {r['exceptions']} vs {r['expected_exceptions']:.1f} expected; "
                  f"Kupiec p={r['kupiec_p']:.3f}, Christoffersen p={r['christoffersen_p']:.3f}")

    st = stress.run_scenarios(rets, w, a.value, a.horizon, a.sims, a.alpha, a.seed)
    report.stress_chart(st, out / "stress.png")
    shocks = (stress.instantaneous_shocks(assets, w, a.value, stress.DEFAULT_SHOCKS)
              if set(assets) >= {"US_Equity"} else {})

    cfg = {"value": a.value, "horizon": a.horizon, "n_sims": a.sims, "alpha": a.alpha,
           "window": a.window, "weights": dict(zip(assets, w)),
           "data_desc": a.prices or "synthetic sample (data/sample_prices.csv), "
                                    f"{prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}"}
    report.write_markdown(out / "report.md", cfg, summaries, param, ci, contrib, bt_results, st, shocks)
    json.dump({"summaries": summaries, "backtest": bt_results, "stress": st},
              open(out / "results.json", "w"), indent=2, default=float)
    print(f"Report written to {out / 'report.md'} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
