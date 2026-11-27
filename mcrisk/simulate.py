"""Monte Carlo return generators and portfolio path construction.

Three models of the joint return distribution:
  normal     - multivariate normal via Cholesky factor of the sample covariance
  student_t  - multivariate Student-t with the same covariance (fat tails, tail dependence)
  bootstrap  - stationary block bootstrap of historical return vectors (no distributional
               assumption; keeps cross-asset correlation and short-run autocorrelation)
All return log-returns shaped (n_sims, horizon, n_assets).
"""
import numpy as np
from scipy import stats

MODELS = ("normal", "student_t", "bootstrap")


def _chol(cov):
    """Cholesky factor, with a tiny ridge if the matrix is only semi-definite."""
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        eps = 1e-10 * np.trace(cov) / len(cov)
        return np.linalg.cholesky(cov + eps * np.eye(len(cov)))


def simulate_normal(mu, cov, horizon, n_sims, rng):
    z = rng.standard_normal((n_sims, horizon, len(mu)))
    return mu + z @ _chol(cov).T


def simulate_student_t(mu, cov, dof, horizon, n_sims, rng):
    """Multivariate t scaled so its covariance equals `cov` (requires dof > 2)."""
    if dof <= 2:
        raise ValueError("dof must be > 2 for finite variance")
    z = rng.standard_normal((n_sims, horizon, len(mu))) @ _chol(cov).T
    w = rng.chisquare(dof, (n_sims, horizon, 1)) / dof  # one mixing variable per day -> tail dependence
    return mu + z * np.sqrt((dof - 2) / dof) / np.sqrt(w)


def simulate_bootstrap(returns, horizon, n_sims, rng, mean_block=5):
    """Stationary bootstrap (Politis-Romano): geometric block lengths with mean `mean_block`."""
    r = np.asarray(returns)
    n_obs = len(r)
    idx = np.empty((n_sims, horizon), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_obs, n_sims)
    new_block = rng.random((n_sims, horizon)) < 1.0 / mean_block
    jumps = rng.integers(0, n_obs, (n_sims, horizon))
    for t in range(1, horizon):
        idx[:, t] = np.where(new_block[:, t], jumps[:, t], (idx[:, t - 1] + 1) % n_obs)
    return r[idx]


def fit_t_dof(returns, weights, bounds=(2.5, 30.0)):
    """MLE degrees of freedom from standardised portfolio returns (loc 0, unit scale held)."""
    port = np.asarray(returns) @ weights
    z = (port - port.mean()) / port.std(ddof=1)

    def nll(dof):
        scale = np.sqrt((dof - 2) / dof)  # unit-variance t
        return -stats.t.logpdf(z, dof, scale=scale).sum()

    from scipy.optimize import minimize_scalar
    return float(minimize_scalar(nll, bounds=bounds, method="bounded").x)


def simulate(model, returns, weights, horizon, n_sims, seed=None, dof=None, mean_block=5):
    """Dispatch to a model. `returns` is a (T, n_assets) array/DataFrame of daily log-returns."""
    rng = np.random.default_rng(seed)
    r = np.asarray(returns)
    mu, cov = r.mean(axis=0), np.cov(r, rowvar=False)
    if model == "normal":
        return simulate_normal(mu, cov, horizon, n_sims, rng)
    if model == "student_t":
        dof = dof or fit_t_dof(r, weights)
        return simulate_student_t(mu, cov, dof, horizon, n_sims, rng)
    if model == "bootstrap":
        return simulate_bootstrap(r, horizon, n_sims, rng, mean_block)
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")


def portfolio_paths(sim_log_returns, weights, value=1.0, rebalance=False):
    """Portfolio value paths, shape (n_sims, horizon + 1), starting at `value`.

    Buy-and-hold by default (weights drift with prices); `rebalance=True` resets to
    target weights every day.
    """
    w = np.asarray(weights, dtype=float)
    if rebalance:
        daily = (np.exp(sim_log_returns) - 1) @ w
        growth = np.cumprod(1 + daily, axis=1)
    else:
        growth = np.exp(np.cumsum(sim_log_returns, axis=1)) @ w
    start = np.ones((growth.shape[0], 1))
    return value * np.hstack([start, growth])
