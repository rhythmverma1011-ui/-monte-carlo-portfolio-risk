"""Rolling out-of-sample 1-day VaR backtest with standard coverage tests.

For each day t, fit the model on the previous `window` days only, forecast the 1-day VaR,
and record an exception if the realised loss exceeds it. Then test:
  Kupiec POF               - is the exception rate equal to 1 - alpha?
  Christoffersen (indep.)  - are exceptions independent, or do they cluster?
  Conditional coverage     - both jointly (chi-square, 2 df)
  Basel traffic light      - zone from exceptions in the last 250 days (99% VaR)
"""
import numpy as np
import pandas as pd
from scipy import stats

from .simulate import fit_t_dof, simulate_bootstrap, simulate_normal, simulate_student_t


def rolling_var(returns, weights, model="normal", alpha=0.99, window=500, n_sims=5000,
                seed=0, refit_dof_every=20):
    r = returns.values if isinstance(returns, pd.DataFrame) else np.asarray(returns)
    w = np.asarray(weights)
    rng = np.random.default_rng(seed)
    out, dof = [], None
    for i, t in enumerate(range(window, len(r))):
        hist = r[t - window:t]
        mu, cov = hist.mean(axis=0), np.cov(hist, rowvar=False)
        if model == "normal":
            sims = simulate_normal(mu, cov, 1, n_sims, rng)
        elif model == "student_t":
            if dof is None or i % refit_dof_every == 0:
                dof = fit_t_dof(hist, w)
            sims = simulate_student_t(mu, cov, dof, 1, n_sims, rng)
        elif model == "bootstrap":
            sims = simulate_bootstrap(hist, 1, n_sims, rng, mean_block=1)
        else:
            raise ValueError(model)
        port_ret = (np.exp(sims[:, 0, :]) - 1) @ w
        out.append(-np.quantile(port_ret, 1 - alpha))
    idx = returns.index[window:] if isinstance(returns, pd.DataFrame) else None
    realised = (np.exp(r[window:]) - 1) @ w
    df = pd.DataFrame({"return": realised, "VaR": out}, index=idx)
    df["exception"] = df["return"] < -df["VaR"]
    return df


def _xlogy(x, y):
    return 0.0 if x == 0 else x * np.log(y)


def kupiec_pof(n_exc, n_obs, alpha):
    p = 1 - alpha
    phat = n_exc / n_obs
    ll0 = _xlogy(n_obs - n_exc, 1 - p) + _xlogy(n_exc, p)
    ll1 = _xlogy(n_obs - n_exc, 1 - phat) + _xlogy(n_exc, phat)
    lr = -2 * (ll0 - ll1)
    return lr, 1 - stats.chi2.cdf(lr, 1)


def christoffersen_independence(hits):
    h = np.asarray(hits, dtype=int)
    prev, curr = h[:-1], h[1:]
    n00 = np.sum((prev == 0) & (curr == 0)); n01 = np.sum((prev == 0) & (curr == 1))
    n10 = np.sum((prev == 1) & (curr == 0)); n11 = np.sum((prev == 1) & (curr == 1))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(len(curr), 1)
    ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll1 = _xlogy(n00, 1 - pi0) + _xlogy(n01, pi0) + _xlogy(n10, 1 - pi1) + _xlogy(n11, pi1)
    lr = -2 * (ll0 - ll1)
    return lr, 1 - stats.chi2.cdf(lr, 1)


def basel_zone(n_exc_250):
    """Basel traffic light for 99% VaR over 250 days."""
    return "green" if n_exc_250 <= 4 else "yellow" if n_exc_250 <= 9 else "red"


def evaluate(bt, alpha=0.99):
    hits = bt["exception"].values
    n, x = len(hits), int(hits.sum())
    lr_pof, p_pof = kupiec_pof(x, n, alpha)
    lr_ind, p_ind = christoffersen_independence(hits)
    lr_cc = lr_pof + lr_ind
    last250 = int(hits[-250:].sum())
    return {
        "observations": n,
        "exceptions": x,
        "expected_exceptions": n * (1 - alpha),
        "exception_rate": x / n,
        "kupiec_LR": lr_pof, "kupiec_p": p_pof,
        "christoffersen_LR": lr_ind, "christoffersen_p": p_ind,
        "cond_coverage_LR": lr_cc, "cond_coverage_p": 1 - stats.chi2.cdf(lr_cc, 2),
        "exceptions_last_250": last250,
        "basel_zone": basel_zone(last250) if abs(alpha - 0.99) < 1e-9 else "n/a",
    }
