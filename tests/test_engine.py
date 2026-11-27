import numpy as np
import pytest

from mcrisk.engine import bootstrap_indices, metrics, simulate_portfolio, tail_contributions


def test_indices_in_range_and_blocky():
    idx = bootstrap_indices(100, 252, 500, np.random.default_rng(0), mean_block=5)
    assert idx.min() >= 0 and idx.max() < 100
    consecutive = np.mean(np.diff(idx, axis=1) % 100 == 1)
    assert 0.75 < consecutive < 0.85  # ~ 1 - 1/5 of steps continue a block


def test_buy_and_hold_math_with_constant_returns():
    r = np.tile([np.log(1.001), 0.0], (50, 1))  # asset A +0.1%/day, asset B flat
    res = simulate_portfolio(r, [1000, 500], ["A", "B"], horizon=10, n_sims=20)
    assert res.paths[0, 0] == pytest.approx(1500)
    assert np.allclose(res.paths[:, -1], 1000 * 1.001 ** 10 + 500, rtol=1e-5)


def test_metrics_and_contributions_consistent():
    rng = np.random.default_rng(1)
    r = rng.multivariate_normal([3e-4, 1e-4], [[2e-4, 5e-5], [5e-5, 5e-5]], 2500)
    res = simulate_portfolio(r, [60_000, 40_000], ["X", "Y"], n_sims=5000)
    m = metrics(res)
    assert m["ES_95"] >= m["VaR_95"] and m["ES_99"] >= m["VaR_99"] >= m["VaR_95"]
    assert m["p05_end"] < m["median_end"] < m["p95_end"]
    assert tail_contributions(res, 0.95).sum() == pytest.approx(m["ES_95"], rel=1e-4)


def test_gbm_matches_lognormal_theory():
    from mcrisk.engine import gbm_params, simulate_gbm
    rng = np.random.default_rng(2)
    hist = rng.multivariate_normal([4e-4, 1e-4], [[2e-4, 6e-5], [6e-5, 5e-5]], 2520)
    m, cov, mu_ann, sig_ann = gbm_params(hist)
    res = simulate_gbm(hist, [1.0, 0.0], ["A", "B"], horizon=252, n_sims=40_000, seed=3)
    log_end = np.log(res.paths[:, -1])
    # one-year log return of asset A ~ N(252 m, 252 var)
    assert log_end.mean() == pytest.approx(252 * m[0], abs=0.01)
    assert log_end.std() == pytest.approx(np.sqrt(252 * cov[0, 0]), rel=0.02)
    assert sig_ann[0] == pytest.approx(np.sqrt(cov[0, 0] * 252))


def test_gbm_keeps_correlation():
    from mcrisk.engine import simulate_gbm
    rng = np.random.default_rng(4)
    hist = rng.multivariate_normal([0, 0], [[1e-4, 8e-5], [8e-5, 1e-4]], 3000)
    res = simulate_gbm(hist, [1.0, 1.0], ["A", "B"], horizon=1, n_sims=50_000, seed=5)
    rets = np.log(res.end_by_asset)
    assert np.corrcoef(rets.T)[0, 1] == pytest.approx(np.corrcoef(hist.T)[0, 1], abs=0.02)
