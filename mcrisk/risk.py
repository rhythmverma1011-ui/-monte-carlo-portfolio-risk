"""Risk measures computed from simulated P&L / value paths. Losses are reported as positive numbers."""
import numpy as np
from scipy import stats


def var(pnl, alpha=0.99):
    """Value at Risk: the loss not exceeded with probability `alpha`."""
    return -np.quantile(pnl, 1 - alpha)


def expected_shortfall(pnl, alpha=0.99):
    """Expected Shortfall (CVaR): average loss in the worst (1 - alpha) tail."""
    pnl = np.asarray(pnl)
    cutoff = np.quantile(pnl, 1 - alpha)
    return -pnl[pnl <= cutoff].mean()


def max_drawdown(paths):
    """Max peak-to-trough decline per path, as a fraction of the running peak."""
    peaks = np.maximum.accumulate(paths, axis=1)
    return ((peaks - paths) / peaks).max(axis=1)


def parametric_var(returns, weights, value, horizon, alpha=0.99):
    """Delta-normal VaR (square-root-of-time) as an analytic benchmark for the simulation."""
    r = np.asarray(returns) @ weights
    mu, sigma = r.mean() * horizon, r.std(ddof=1) * np.sqrt(horizon)
    return -value * (mu + stats.norm.ppf(1 - alpha) * sigma)


def var_ci(pnl, alpha=0.99, level=0.95):
    """Distribution-free confidence interval for the VaR quantile (order statistics)."""
    s = np.sort(np.asarray(pnl))
    n, p = len(s), 1 - alpha
    z = stats.norm.ppf(0.5 + level / 2)
    half = z * np.sqrt(n * p * (1 - p))
    lo, hi = int(max(0, np.floor(n * p - half))), int(min(n - 1, np.ceil(n * p + half)))
    return -s[hi], -s[lo]


def risk_contributions(sim_log_returns, weights, value, alpha=0.99):
    """Component ES: each asset's average P&L in the portfolio's tail scenarios (sums to total ES)."""
    w = np.asarray(weights)
    asset_pnl = value * w * (np.exp(sim_log_returns.sum(axis=1)) - 1)  # (n_sims, n_assets)
    port = asset_pnl.sum(axis=1)
    tail = port <= np.quantile(port, 1 - alpha)
    return -asset_pnl[tail].mean(axis=0)


def summarize(paths, value, alphas=(0.95, 0.99)):
    pnl = paths[:, -1] - value
    out = {
        "mean_pnl": pnl.mean(),
        "std_pnl": pnl.std(ddof=1),
        "prob_loss": (pnl < 0).mean(),
        "median_max_drawdown": np.median(max_drawdown(paths)),
    }
    for a in alphas:
        k = int(round(a * 100))
        out[f"VaR_{k}"] = var(pnl, a)
        out[f"ES_{k}"] = expected_shortfall(pnl, a)
    return out
