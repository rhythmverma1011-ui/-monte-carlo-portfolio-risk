"""Memory-light Monte Carlo engine for the web app.

Method: stationary block bootstrap of historical daily return *vectors*. Every simulated day
is a real historical day (all stocks together), so cross-stock correlation, fat tails and
crash days are preserved without assuming a distribution. Blocks of ~`mean_block` consecutive
days keep short-run momentum / volatility clustering.

Memory: assets are processed one at a time, so peak use is ~2 arrays of n_sims x horizon
float32 (20,000 x 252 -> ~20 MB each) regardless of how many stocks are in the portfolio.
"""
from dataclasses import dataclass

import numpy as np

from .risk import expected_shortfall, max_drawdown, var


def bootstrap_indices(n_obs, horizon, n_sims, rng, mean_block=5):
    """Row indices for a stationary (Politis-Romano) bootstrap: geometric block lengths."""
    idx = np.empty((n_sims, horizon), dtype=np.int32)
    idx[:, 0] = rng.integers(0, n_obs, n_sims)
    new_block = rng.random((n_sims, horizon)) < 1.0 / mean_block
    jumps = rng.integers(0, n_obs, (n_sims, horizon), dtype=np.int32)
    for t in range(1, horizon):
        idx[:, t] = np.where(new_block[:, t], jumps[:, t], (idx[:, t - 1] + 1) % n_obs)
    return idx


@dataclass
class SimResult:
    paths: np.ndarray          # (n_sims, horizon + 1) portfolio value, float32
    end_by_asset: np.ndarray   # (n_sims, n_assets) end value of each holding, float32
    amounts: np.ndarray        # initial $ per asset
    tickers: list

    @property
    def initial(self):
        return float(self.amounts.sum())

    @property
    def pnl(self):
        return self.paths[:, -1].astype(np.float64) - self.initial


def simulate_portfolio(log_returns, amounts, tickers, horizon=252, n_sims=20_000,
                       seed=42, mean_block=5):
    """Buy-and-hold: each holding grows with its own simulated price path."""
    r = np.asarray(log_returns, dtype=np.float32)
    amounts = np.asarray(amounts, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = bootstrap_indices(len(r), horizon, n_sims, rng, mean_block)

    paths = np.zeros((n_sims, horizon + 1), dtype=np.float32)
    end_by_asset = np.empty((n_sims, r.shape[1]), dtype=np.float32)
    for a in range(r.shape[1]):
        growth = np.exp(np.cumsum(r[:, a][idx], axis=1, dtype=np.float32))
        paths[:, 1:] += amounts[a] * growth
        end_by_asset[:, a] = amounts[a] * growth[:, -1]
        del growth
    paths[:, 0] = amounts.sum()
    return SimResult(paths, end_by_asset, amounts, list(tickers))


def gbm_params(log_returns):
    """Daily GBM parameters from historical log-returns.

    Under GBM, dS/S = mu dt + sigma dW, so daily log-returns are Normal with mean
    (mu - sigma^2/2) dt and covariance Sigma dt. We estimate those directly:
      m     = mean daily log-return (already includes the -sigma^2/2 drag)
      cov   = covariance of daily log-returns (carries the cross-stock correlation)
    Also returns annualised mu (arithmetic drift) and sigma for display.
    """
    r = np.asarray(log_returns, dtype=np.float64)
    m = r.mean(axis=0)
    cov = np.atleast_2d(np.cov(r, rowvar=False))
    sigma_ann = np.sqrt(np.diag(cov) * 252)
    mu_ann = m * 252 + 0.5 * sigma_ann ** 2
    return m, cov, mu_ann, sigma_ann


def simulate_gbm(log_returns, amounts, tickers, horizon=252, n_sims=20_000, seed=42):
    """Correlated multi-asset Geometric Brownian Motion, buy-and-hold.

    Each day: z ~ N(0, I), correlated shocks e = z L^T (L = Cholesky of daily covariance),
    log S_{t+1} = log S_t + m + e. Steps one day at a time so memory is O(n_sims x n_assets).
    """
    m, cov, _, _ = gbm_params(log_returns)
    amounts = np.asarray(amounts, dtype=np.float64)
    n = len(m)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(cov + 1e-12 * np.eye(n))
    rng = np.random.default_rng(seed)

    cum = np.zeros((n_sims, n), dtype=np.float64)
    paths = np.empty((n_sims, horizon + 1), dtype=np.float32)
    paths[:, 0] = amounts.sum()
    for t in range(1, horizon + 1):
        cum += m + rng.standard_normal((n_sims, n)) @ L.T
        paths[:, t] = np.exp(cum) @ amounts
    end_by_asset = (np.exp(cum) * amounts).astype(np.float32)
    return SimResult(paths, end_by_asset, amounts, list(tickers))


def metrics(res: SimResult, alphas=(0.95, 0.99)):
    """Headline 1-year risk/return numbers. Losses are positive dollars."""
    pnl, v0 = res.pnl, res.initial
    end = res.paths[:, -1]
    dd = max_drawdown(res.paths.astype(np.float64))
    out = {
        "initial": v0,
        "median_end": float(np.median(end)),
        "mean_end": float(end.mean()),
        "p05_end": float(np.percentile(end, 5)),
        "p10_end": float(np.percentile(end, 10)),
        "p90_end": float(np.percentile(end, 90)),
        "p95_end": float(np.percentile(end, 95)),
        "prob_loss": float((pnl < 0).mean()),
        "prob_loss_10": float((pnl < -0.10 * v0).mean()),
        "prob_gain_20": float((pnl > 0.20 * v0).mean()),
        "median_drawdown": float(np.median(dd)),
        "p95_drawdown": float(np.percentile(dd, 95)),
        "best_end": float(end.max()),
        "worst_end": float(end.min()),
    }
    for a in alphas:
        k = int(round(a * 100))
        out[f"VaR_{k}"] = float(var(pnl, a))
        out[f"ES_{k}"] = float(expected_shortfall(pnl, a))
    return out


def tail_contributions(res: SimResult, alpha=0.95):
    """Component ES: average $ loss of each holding in the portfolio's worst (1-alpha) years.
    Sums to the portfolio ES."""
    asset_pnl = res.end_by_asset.astype(np.float64) - res.amounts
    tail = res.pnl <= np.quantile(res.pnl, 1 - alpha)
    return -asset_pnl[tail].mean(axis=0)
