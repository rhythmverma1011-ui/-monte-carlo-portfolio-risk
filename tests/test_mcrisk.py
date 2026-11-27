import numpy as np
import pytest
from scipy import stats

from mcrisk import backtest, risk, stress
from mcrisk.simulate import portfolio_paths, simulate_bootstrap, simulate_normal, simulate_student_t

MU = np.array([0.0004, 0.0002])
COV = np.array([[1e-4, 3e-5], [3e-5, 4e-5]])


def test_normal_reproduces_moments():
    s = simulate_normal(MU, COV, 1, 200_000, np.random.default_rng(1))[:, 0, :]
    assert np.allclose(s.mean(0), MU, atol=1e-4)
    assert np.allclose(np.cov(s, rowvar=False), COV, rtol=0.02)


def test_student_t_matches_covariance_with_fatter_tails():
    rng = np.random.default_rng(2)
    s = simulate_student_t(MU, COV, 5, 1, 400_000, rng)[:, 0, :]
    assert np.allclose(np.cov(s, rowvar=False), COV, rtol=0.05)
    assert stats.kurtosis(s[:, 0]) > 1.0  # normal = 0


def test_var_es_match_analytic_normal():
    pnl = np.random.default_rng(3).standard_normal(1_000_000)
    assert risk.var(pnl, 0.99) == pytest.approx(stats.norm.ppf(0.99), abs=0.01)
    es_true = stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01
    assert risk.expected_shortfall(pnl, 0.99) == pytest.approx(es_true, abs=0.02)


def test_simulated_var_close_to_delta_normal():
    rng = np.random.default_rng(4)
    hist = rng.multivariate_normal(MU, COV, 5000)
    w = np.array([0.6, 0.4])
    sims = simulate_normal(hist.mean(0), np.cov(hist, rowvar=False), 1, 200_000, rng)
    pnl = portfolio_paths(sims, w, 1e6)[:, -1] - 1e6
    assert risk.var(pnl) == pytest.approx(risk.parametric_var(hist, w, 1e6, 1), rel=0.03)


def test_bootstrap_only_uses_observed_rows():
    hist = np.arange(20, dtype=float).reshape(10, 2)
    s = simulate_bootstrap(hist, 7, 50, np.random.default_rng(5))
    assert s.shape == (50, 7, 2)
    assert set(map(tuple, s.reshape(-1, 2))) <= set(map(tuple, hist))


def test_portfolio_paths_start_at_value_and_buy_and_hold():
    lr = np.log(np.array([[[1.10, 1.0], [1.0, 0.5]]]))  # 1 sim, 2 days
    p = portfolio_paths(lr, [0.5, 0.5], 100)
    assert p[0, 0] == 100
    assert p[0, -1] == pytest.approx(100 * (0.5 * 1.10 + 0.5 * 0.5))


def test_component_es_sums_to_total():
    rng = np.random.default_rng(6)
    sims = simulate_normal(MU, COV, 5, 100_000, rng)
    w = np.array([0.7, 0.3])
    contrib = risk.risk_contributions(sims, w, 1e6)
    pnl = 1e6 * ((np.exp(sims.sum(1)) - 1) @ w)
    assert contrib.sum() == pytest.approx(risk.expected_shortfall(pnl), rel=1e-6)


def test_kupiec_accepts_correct_rate_and_rejects_wrong():
    assert backtest.kupiec_pof(5, 500, 0.99)[1] > 0.5
    assert backtest.kupiec_pof(20, 500, 0.99)[1] < 0.001


def test_christoffersen_detects_clustering():
    clustered = np.zeros(1000, int); clustered[100:110] = 1
    spread = np.zeros(1000, int); spread[::100] = 1
    assert backtest.christoffersen_independence(clustered)[1] < 0.01
    assert backtest.christoffersen_independence(spread)[1] > 0.1


def test_basel_zones():
    assert [backtest.basel_zone(x) for x in (4, 5, 9, 10)] == ["green", "yellow", "yellow", "red"]


def test_shocked_cov_is_psd_and_scaled():
    cov = np.array([[0.04, -0.01, 0.006], [-0.01, 0.01, 0.001], [0.006, 0.001, 0.0225]])
    c = stress.shock_cov(cov, vol_mult=2.0, corr_floor=0.8)
    assert np.all(np.linalg.eigvalsh(c) > 0)
    assert np.allclose(np.sqrt(np.diag(c)), 2 * np.sqrt(np.diag(cov)))
