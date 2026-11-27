"""Stress testing: shocked-covariance Monte Carlo scenarios plus instantaneous hypothetical shocks."""
import numpy as np

from .risk import expected_shortfall, var
from .simulate import portfolio_paths, simulate_normal


def shock_cov(cov, vol_mult=1.0, corr_floor=None):
    """Scale volatilities and/or push every pairwise correlation up to at least `corr_floor`
    (sign kept for negative pairs only if the floor is not applied to them)."""
    vol = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vol, vol)
    if corr_floor is not None:
        corr = np.where(corr > 0, np.maximum(corr, corr_floor), corr)
        np.fill_diagonal(corr, 1.0)
        # repair to nearest positive semi-definite matrix (eigenvalue clipping)
        vals, vecs = np.linalg.eigh(corr)
        corr = vecs @ np.diag(np.clip(vals, 1e-8, None)) @ vecs.T
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)
    vol = vol * vol_mult
    return corr * np.outer(vol, vol)


SCENARIOS = {
    "Base": dict(vol_mult=1.0, corr_floor=None, drift_shock=0.0),
    "Vol x2": dict(vol_mult=2.0, corr_floor=None, drift_shock=0.0),
    "Correlation spike (>=0.8)": dict(vol_mult=1.0, corr_floor=0.8, drift_shock=0.0),
    "Crisis (vol x2.5 + corr spike + drift -40%/yr)": dict(vol_mult=2.5, corr_floor=0.8, drift_shock=-0.40),
}


def run_scenarios(returns, weights, value, horizon, n_sims, alpha=0.99, seed=0, risky=None):
    """`risky` masks which assets get the negative drift shock (default: positively-correlated
    with the portfolio, i.e. not hedges)."""
    r = np.asarray(returns)
    w = np.asarray(weights)
    mu, cov = r.mean(axis=0), np.cov(r, rowvar=False)
    if risky is None:
        risky = (cov @ w) > 0
    results = {}
    for name, s in SCENARIOS.items():
        c = shock_cov(cov, s["vol_mult"], s["corr_floor"])
        m = mu + np.where(risky, s["drift_shock"] / 252, 0.0)
        sims = simulate_normal(m, c, horizon, n_sims, np.random.default_rng(seed))
        pnl = portfolio_paths(sims, w, value)[:, -1] - value
        results[name] = {"VaR": var(pnl, alpha), "ES": expected_shortfall(pnl, alpha)}
    return results


def instantaneous_shocks(assets, weights, value, shocks):
    """Deterministic P&L for hypothetical one-off moves. `shocks`: {name: {asset: simple return}}."""
    w = dict(zip(assets, weights))
    return {name: value * sum(w.get(a, 0.0) * mv for a, mv in mv_map.items())
            for name, mv_map in shocks.items()}


# Hypothetical (not historical replays) shocks for the sample asset set.
DEFAULT_SHOCKS = {
    "Equity crash": {"US_Equity": -0.20, "Intl_Equity": -0.22, "EM_Equity": -0.28,
                     "US_Treasury": 0.04, "Corp_Bond": -0.03, "Gold": 0.05},
    "Rates +200bp": {"US_Equity": -0.06, "Intl_Equity": -0.05, "EM_Equity": -0.08,
                     "US_Treasury": -0.12, "Corp_Bond": -0.10, "Gold": -0.04},
    "Stagflation": {"US_Equity": -0.12, "Intl_Equity": -0.12, "EM_Equity": -0.15,
                    "US_Treasury": -0.06, "Corp_Bond": -0.08, "Gold": 0.15},
}
