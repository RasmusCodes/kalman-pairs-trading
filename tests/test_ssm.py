"""State-space core: from-scratch filter/smoother/EM/MLE against statsmodels, pykalman and known answers."""
import numpy as np
import pytest

from kpt.ssm import (StateSpaceModel, common_trend, dynreg_filter, em, fit_dynreg, fit_pci, kalman_filter,
                     local_level, local_level_steady_state, pairs_regression, partial_cointegration,
                     riccati_fixed_point, rts_smoother)
from kpt.ssm.fast import chan_q, dynreg_loglik, dynreg_loglik_batch, pci_filter, pci_loglik


def tv_pair(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 0.02, n)) + 4.0
    beta = 1.0 + np.cumsum(rng.normal(0, 0.01, n))
    alpha = 0.2 + np.cumsum(rng.normal(0, 0.002, n))
    y = alpha + beta * x + rng.normal(0, 0.01, n)
    return y, x


def test_fast_filter_matches_generic():
    y, x = tv_pair()
    c = x[0]
    mod = pairs_regression(x, 4e-6, 1e-4, 1e-4, a1=(0.0, 1.0), P1=1e6, center=c)
    g = kalman_filter(mod, y, burn=2)
    f = dynreg_filter(y, x - c, 4e-6, 1e-4, 1e-4, a0=0.0, b0=1.0, P0=(1e6, 0, 1e6), burn=2)
    assert np.max(np.abs(g.a_filt[:, 1] - f.beta_filt)) < 1e-10
    assert np.max(np.abs(g.F[:, 0, 0] - f.F) / f.F) < 1e-10
    assert abs(g.loglik - f.loglik) < 1e-8
    assert abs(dynreg_loglik(y, x - c, 4e-6, 1e-4, 1e-4) - f.loglik) < 1e-8
    b = dynreg_loglik_batch(y, x - c, [4e-6, 4e-6], [1e-4, 1e-4], [1e-4, 1e-4])
    assert np.allclose(b, f.loglik, atol=1e-8)


def test_matches_statsmodels_and_pykalman():
    sm = pytest.importorskip("statsmodels.tsa.statespace.mlemodel")
    pk = pytest.importorskip("pykalman")
    y, x = tv_pair()
    c = x[0]
    xc = x - c
    qa, qb, h = 4e-6, 1e-4, 1e-4
    mod = pairs_regression(x, qa, qb, h, a1=(0.0, 1.0), P1=1e6, center=c)
    res = kalman_filter(mod, y)
    smr = rts_smoother(mod, res)

    class TVReg(sm.MLEModel):
        def __init__(self, endog):
            super().__init__(endog, k_states=2, k_posdef=2)
            design = np.zeros((1, 2, len(endog)))
            design[0, 0], design[0, 1] = 1.0, xc
            self["design"], self["transition"], self["selection"] = design, np.eye(2), np.eye(2)
            self.ssm.initialize_known(np.array([0.0, 1.0]), np.eye(2) * 1e6)

        def update(self, params, **kw):
            self["obs_cov", 0, 0] = params[0]
            self["state_cov"] = np.diag(params[1:3])

    s = TVReg(y).smooth([h, qa, qb])
    assert abs(s.llf - res.loglik) < 1e-5
    assert np.max(np.abs(s.filtered_state[1] - res.a_filt[:, 1])) < 1e-5
    assert np.max(np.abs(s.smoothed_state[1] - smr.a_smooth[:, 1])) < 1e-7
    om = np.zeros((len(y), 1, 2))
    om[:, 0, 0], om[:, 0, 1] = 1.0, xc
    kf = pk.KalmanFilter(transition_matrices=np.eye(2), observation_matrices=om, transition_covariance=np.diag([qa, qb]),
                         observation_covariance=[[h]], initial_state_mean=[0, 1.0], initial_state_covariance=np.eye(2) * 1e6)
    fm, _ = kf.filter(y[:, None])
    smm, smc = kf.smooth(y[:, None])
    assert np.max(np.abs(fm[:, 1] - res.a_filt[:, 1])) < 1e-5
    assert np.max(np.abs(smm[:, 1] - smr.a_smooth[:, 1])) < 1e-7
    assert np.max(np.abs(smc[:, 1, 1] - smr.P_smooth[:, 1, 1])) < 1e-8


def test_em_matches_pykalman_and_is_monotone():
    pk = pytest.importorskip("pykalman")
    y, x = tv_pair(seed=3)
    c = x[0]
    mod0 = pairs_regression(x, 1e-5, 1e-5, 1e-3, a1=(0.0, 1.0), P1=1.0, center=c)
    r = em(mod0, y, n_iter=10, tol=0, diag_Q=False)
    assert np.all(np.diff(r.loglik_path) > -1e-9)
    om = np.zeros((len(y), 1, 2))
    om[:, 0, 0], om[:, 0, 1] = 1.0, x - c
    kf = pk.KalmanFilter(transition_matrices=np.eye(2), observation_matrices=om, transition_covariance=np.diag([1e-5, 1e-5]),
                         observation_covariance=[[1e-3]], initial_state_mean=[0, 1.0], initial_state_covariance=np.eye(2),
                         em_vars=["transition_covariance", "observation_covariance"]).em(y[:, None], n_iter=10)
    assert np.allclose(r.model.Q, kf.transition_covariance, rtol=1e-6, atol=1e-12)
    assert np.allclose(r.model.H, kf.observation_covariance, rtol=1e-6)


def test_centering_fixes_conditioning():
    """Log prices near 4 make [1, x_t] nearly collinear: a 1e6 prior loses precision unless x is centred."""
    y, x = tv_pair()
    raw = [dynreg_filter(y, x, 1e-6, 1e-6, 1e-4, P0=(k, 0, k)).beta_filt for k in (1e3, 1e6)]
    cen = [dynreg_filter(y, x - x[0], 1e-6, 1e-6, 1e-4, a0=y[0], P0=(k, 0, k)).beta_filt for k in (1e3, 1e6)]
    assert np.max(np.abs(raw[0][10:] - raw[1][10:])) > 1e-3        # uncentred: depends on an arbitrary prior scale
    assert np.max(np.abs(cen[0][10:] - cen[1][10:])) < 1e-4        # centred: stable


def test_chan_transform_is_exact():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 0.02, 300)) + 4.0
    y = 0.3 + 1.1 * x + rng.normal(0, 0.01, 300)
    c = x[0]
    qa, qb, qab = chan_q(1e-5, 1e-5, c)
    A = np.array([[1, c], [0, 1]])
    P1c = A @ (10 * np.eye(2)) @ A.T
    f = dynreg_filter(y, x - c, qa, qb, 1e-4, a0=c, b0=1.0, P0=(P1c[0, 0], P1c[0, 1], P1c[1, 1]), burn=0, q_ab=qab)
    g = kalman_filter(pairs_regression(x, 1e-5, 1e-5, 1e-4, a1=(0.0, 1.0), P1=10.0), y)
    assert abs(g.loglik - f.loglik) < 1e-7
    assert np.max(np.abs(g.a_filt[:, 1] - f.beta_filt)) < 1e-9


def test_pci_fast_matches_generic():
    y, x = tv_pair(seed=5)
    c = x[0]
    kw = dict(phi=0.9, q_beta=2.5e-7, q_level=1e-6, q_m=1e-4, h=4e-6, beta0=1.2, level0=0.1 + 1.2 * c, P_beta0=0.25, P_level0=0.25)
    g = kalman_filter(partial_cointegration(x - c, **kw), y)
    f = pci_filter(y, x - c, **kw)
    assert abs(g.loglik - f.loglik) < 1e-8
    assert np.max(np.abs(g.a_filt - f.state_filt)) < 1e-10
    assert abs(pci_loglik(y, x - c, 0.9, 2.5e-7, 1e-6, 1e-4, 4e-6, 1.2, 0.1 + 1.2 * c, 0.25, 0.25) - f.loglik) < 1e-8


def test_missing_observations_skip_update():
    y, x = tv_pair()
    y2 = y.copy()
    y2[100:105] = np.nan
    mod = pairs_regression(x, 1e-6, 1e-5, 1e-4, center=x[0])
    r = kalman_filter(mod, y2)
    assert np.all(np.isnan(r.v[100:105]))
    assert np.allclose(r.a_filt[100], r.a_pred[100])
    assert np.isfinite(r.loglik)


def test_local_level_steady_state_closed_form():
    for q in (0.01, 0.5, 4.0):
        cf = local_level_steady_state(q, 1.0)
        it = riccati_fixed_point([[1.0]], [[1.0]], [[1.0]], [[q]])
        assert abs(cf["P_pred"] - it["P_pred"][0, 0]) < 1e-8
        assert abs(cf["K"] - it["K"][0, 0]) < 1e-8


def test_local_level_filter_converges_to_ewma():
    rng = np.random.default_rng(2)
    y = np.cumsum(rng.normal(0, 0.1, 400)) + rng.normal(0, 1.0, 400)
    q = 0.01
    r = kalman_filter(local_level(q, 1.0, a1=y[0], P1=1e6), y)
    K = local_level_steady_state(q)["K"]
    assert abs(r.K[-1, 0, 0] - K) < 1e-6


def test_mle_recovers_noise_ratio_on_long_series():
    rng = np.random.default_rng(11)
    n = 3000
    x = np.cumsum(rng.normal(0, 0.02, n)) + 4.0
    c = x[0]
    qa, qb, h = 1e-6, 4e-5, 1e-4
    alpha = 0.1 + np.cumsum(rng.normal(0, np.sqrt(qa), n))
    beta = 1.0 + np.cumsum(rng.normal(0, np.sqrt(qb), n))
    y = alpha + beta * (x - c) + rng.normal(0, np.sqrt(h), n)
    r = fit_dynreg(y, x)
    est = r.as_dict()
    assert 0.5 < est["h"] / h < 1.5
    assert 0.3 < est["q_beta"] / qb < 3.0


def test_pci_mle_recovers_ar_coefficient():
    rng = np.random.default_rng(4)
    n = 2500
    x = np.cumsum(rng.normal(0, 0.015, n)) + 4.0
    m = np.zeros(n)
    for t in range(1, n):
        m[t] = 0.95 * m[t - 1] + rng.normal(0, 0.006)
    level = np.cumsum(rng.normal(0, 0.0005, n))
    y = 1.0 * (x - x[0]) + level + m
    r = fit_pci(y, x, beta0=1.0, level0=-x[0], fix_q_beta=0.0)
    p = dict(zip(r.names, r.params))
    assert abs(p["phi"] - 0.95) < 0.04


def test_common_trend_likelihood_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.tsa.statespace.mlemodel")
    mod = common_trend(3, loadings=[1.0, 0.8, 1.2], mu=[0.0, 0.1, -0.1], phi=[0.9, 0.8, 0.95], q_trend=1e-4,
                       q_idio=[2e-5, 3e-5, 1e-5], h=[1e-6, 1e-6, 1e-6], P_trend0=10.0)
    y, _ = mod.simulate(300, rng=3)
    ours = kalman_filter(mod, y).loglik

    class CT(sm.MLEModel):
        def __init__(self, endog):
            super().__init__(endog, k_states=4, k_posdef=4)
            self["design"], self["obs_intercept"] = mod.Z, mod.d[:, None]
            self["obs_cov"], self["transition"], self["selection"], self["state_cov"] = mod.H, mod.T, np.eye(4), mod.Q
            self.ssm.initialize_known(mod.a1, mod.P1)

    s = CT(y).smooth([])
    assert abs(s.llf - ours) < 1e-5 * max(1.0, abs(ours)) * 1e-3   # ~1e-8 relative


def test_simulate_shapes():
    m = StateSpaceModel(Z=[[1.0]], H=[[0.1]], T=[[0.9]], Q=[[0.2]], a1=[0.0], P1=[[1.0]])
    y, s = m.simulate(50, rng=0)
    assert y.shape == (50, 1) and s.shape == (50, 1)
