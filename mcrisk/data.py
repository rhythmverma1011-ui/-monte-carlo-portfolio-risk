"""Price data: load from CSV or generate a realistic synthetic sample (runs offline)."""
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_ASSETS = ["US_Equity", "Intl_Equity", "EM_Equity", "US_Treasury", "Corp_Bond", "Gold"]
# Annualised drift and volatility (calm regime), loosely in line with long-run asset-class behaviour.
_MU = np.array([0.08, 0.06, 0.07, 0.03, 0.04, 0.04])
_VOL = np.array([0.16, 0.17, 0.22, 0.05, 0.07, 0.15])
_CORR = np.array([
    [1.00, 0.85, 0.75, -0.30, 0.30, 0.05],
    [0.85, 1.00, 0.80, -0.25, 0.30, 0.10],
    [0.75, 0.80, 1.00, -0.20, 0.30, 0.15],
    [-0.30, -0.25, -0.20, 1.00, 0.60, 0.25],
    [0.30, 0.30, 0.30, 0.60, 1.00, 0.20],
    [0.05, 0.10, 0.15, 0.25, 0.20, 1.00],
])


def generate_sample_prices(n_days=2520, seed=7, start="2016-01-04"):
    """Synthetic daily prices with a calm/stress regime switch and fat-tailed shocks.

    The regime switch (stress: 2.5x vol, equity correlations up, bonds rally) gives the
    data volatility clustering, which is what makes a VaR backtest informative.
    """
    rng = np.random.default_rng(seed)
    n = len(SAMPLE_ASSETS)
    dt = 1 / 252

    stress_corr = _CORR.copy()
    eq = slice(0, 3)
    stress_corr[eq, eq] = np.where(np.eye(3) == 1, 1.0, 0.93)
    chol = {0: np.linalg.cholesky(_CORR), 1: np.linalg.cholesky(stress_corr)}
    vol_mult = {0: 1.0, 1: 2.5}
    mu_shift = {0: np.zeros(n), 1: np.array([-0.30, -0.30, -0.40, 0.08, -0.05, 0.10])}
    p_switch = {0: 1 / 250, 1: 1 / 40}  # calm lasts ~1y, stress ~2 months on average

    dof = 5
    regime, rets = 0, np.empty((n_days, n))
    for t in range(n_days):
        if rng.random() < p_switch[regime]:
            regime = 1 - regime
        z = rng.standard_t(dof, n) * np.sqrt((dof - 2) / dof)  # unit-variance fat tails
        vol = _VOL * vol_mult[regime]
        drift = (_MU + mu_shift[regime] - 0.5 * vol ** 2) * dt
        rets[t] = drift + vol * np.sqrt(dt) * (chol[regime] @ z)

    dates = pd.bdate_range(start, periods=n_days)
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=dates, columns=SAMPLE_ASSETS).rename_axis("Date")


def load_prices(path):
    """CSV with a Date column followed by one column of prices per asset."""
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date").sort_index()
    df = df.dropna(how="all").ffill().dropna()
    if (df <= 0).any().any():
        raise ValueError("Prices must be strictly positive.")
    return df


def log_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()


def get_prices(path=None, cache=Path("data/sample_prices.csv")):
    """Load user prices, or create and cache the synthetic sample."""
    if path:
        return load_prices(path)
    cache = Path(cache)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        generate_sample_prices().round(4).to_csv(cache)
    return load_prices(cache)
