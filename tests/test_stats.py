"""Statistics from scratch vs statsmodels, Monte Carlo and exact references."""
import numpy as np
import pytest

from kpt.stats import (adf, arch_lm, benjamini_hochberg, binary_segmentation, cusum, cusum_squares,
                       daily_exit_probabilities, engle_granger, expected_exit_time_continuous, fit_ou, holm, jarque_bera,
                       ljung_box, mackinnon_crit, mackinnon_p, ols, optimal_partition, p_converge, pelt,
                       recursive_ls, rolling_ols, rolling_ols_naive, sharpe_diff_test, simulate_daily_exit)
from kpt.stats.breaks import _supf_null


def coint_pair(n=500, seed=3, phi=0.9):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(size=n))
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = phi * e[t - 1] + rng.normal()
    return 2 + 0.8 * x + e, x


def test_ols_matches_lstsq():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = X @ [1.0, -2.0, 0.5] + rng.normal(size=200)
    r = ols(y, X, add_const=True)
    ref = np.linalg.lstsq(np.column_stack([np.ones(200), X]), y, rcond=None)[0]
    assert np.allclose(r.params, ref)


def test_rolling_ols_matches_naive():
    y, x = coint_pair()
    r = rolling_ols(y, x, 60)
    n = rolling_ols_naive(y, x, 60)
    assert np.nanmax(np.abs(r["beta"] - n[:, 1])) < 1e-10
    assert np.nanmax(np.abs(r["resid_sd"] - n[:, 2])) < 1e-10


@pytest.mark.parametrize("reg", ["c", "ct", "n"])
def test_adf_matches_statsmodels(reg):
    st = pytest.importorskip("statsmodels.tsa.stattools")
    for seed in (1, 2, 3):
        y, x = coint_pair(seed=seed)
        s = y - 0.8 * x if reg == "n" else y
        a = adf(s, regression=reg)
        r = st.adfuller(s, regression=reg, autolag="AIC")
        assert abs(a.stat - r[0]) < 1e-8 and abs(a.pvalue - r[1]) < 1e-8 and a.usedlag == r[2]
        assert abs(a.crit["5%"] - r[4]["5%"]) < 1e-8


def test_engle_granger_matches_statsmodels():
    st = pytest.importorskip("statsmodels.tsa.stattools")
    for seed in (4, 5, 6):
        y, x = coint_pair(seed=seed, phi=0.97)
        g = engle_granger(y, x)
        c = st.coint(y, x)
        assert abs(g.stat - c[0]) < 1e-8 and abs(g.pvalue - c[1]) < 1e-8
        assert abs(g.crit["5%"] - c[2][1]) < 1e-8


def test_mackinnon_tables():
    av = pytest.importorskip("statsmodels.tsa.adfvalues")
    for reg in ("n", "c", "ct"):
        for N in (1, 2, 3, 4):
            for s in np.linspace(-6, 2, 17):
                assert abs(mackinnon_p(s, reg, N) - av.mackinnonp(s, reg, N)) < 1e-12
            if reg != "n" or N == 1:
                ref = av.mackinnoncrit(N, reg, 300)
                ours = mackinnon_crit(N, reg, 300)
                assert np.allclose([ours["1%"], ours["5%"], ours["10%"]], ref)


def test_diagnostics_match_statsmodels():
    diag = pytest.importorskip("statsmodels.stats.diagnostic")
    sst = pytest.importorskip("statsmodels.stats.stattools")
    z = np.random.default_rng(1).standard_t(5, size=800)
    lb = diag.acorr_ljungbox(z, lags=[10])
    assert abs(ljung_box(z, 10)["stat"] - float(lb["lb_stat"].iloc[0])) < 1e-8
    assert abs(jarque_bera(z)["stat"] - sst.jarque_bera(z)[0]) < 1e-8
    assert abs(arch_lm(z, 5)["stat"] - diag.het_arch(z, nlags=5)[0]) < 1e-6


def test_recursive_residuals_and_cusum_match_statsmodels():
    rls_mod = pytest.importorskip("statsmodels.regression.recursive_ls")
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.normal(0, 0.02, 400)) + 4
    y = 0.5 + x + rng.normal(0, 0.01, 400)
    y[250:] += 0.03
    X = np.column_stack([np.ones(400), x])
    ref = rls_mod.RecursiveLS(y, X).fit()
    c = cusum(y, x)
    q = cusum_squares(y, x)
    assert np.nanmax(np.abs(c.path[2:] - ref.cusum)) < 1e-6
    assert np.nanmax(np.abs(q.path[2:] - ref.cusum_squares)) < 1e-9
    lo, up = ref._cusum_significance_bounds(alpha=0.05)
    assert abs(c.upper[-1] - up[-1]) < 1e-9
    assert c.reject
    w = recursive_ls(y, x).rec_resid
    assert np.nanmax(np.abs(w[2:] - ref.resid_recursive[2:])) < 1e-6


def test_pelt_equals_exact_segmentation():
    for seed in range(4):
        r = np.random.default_rng(seed)
        x = np.concatenate([r.normal(0, 1, 120), r.normal(1.5, 1, 80), r.normal(0, 3, 100)])
        assert pelt(x) == optimal_partition(x)
        cps = binary_segmentation(x)
        assert any(abs(c - 120) <= 8 for c in cps) and any(abs(c - 200) <= 8 for c in cps)


def test_supf_critical_values_near_andrews():
    """Andrews (1993/2003), trimming 15%: k=1 7.12/8.68/12.16, k=2 10.00/11.72/15.56 (10/5/1%)."""
    for k, ref in ((1, (7.12, 8.68, 12.16)), (2, (10.00, 11.72, 15.56))):
        q = np.quantile(_supf_null(k, 0.15), [0.90, 0.95, 0.99])
        assert np.all(np.abs(q - ref) < np.array([0.4, 0.5, 0.9]))


def test_ou_fit_recovers_phi():
    rng = np.random.default_rng(0)
    s = np.zeros(20000)
    for t in range(1, len(s)):
        s[t] = 0.96 * s[t - 1] + rng.normal(0, 0.01)
    f = fit_ou(s)
    assert abs(f.phi - 0.96) < 0.005
    assert abs(f.half_life - np.log(2) / -np.log(0.96)) < 2.0


def test_convergence_probability_closed_form_vs_fine_monte_carlo():
    rng = np.random.default_rng(1)
    kappa, dt, npath = 1.0, 0.002, 4000
    z = np.full(npath, 2.0)
    done = np.zeros(npath, int)
    for _ in range(40000):
        alive = done == 0
        if not alive.any():
            break
        z[alive] += -kappa * z[alive] * dt + np.sqrt(2 * kappa * dt) * rng.standard_normal(alive.sum())
        done[alive & (z <= 0.5)] = 1
        done[alive & (z >= 4.0)] = 2
    mc = np.mean(done == 1)
    assert abs(mc - p_converge(2.0, 0.5, 4.0)) < 0.02


def test_daily_exit_grid_vs_monte_carlo():
    for args in [(2.0, 0.5, 4.0, 0.95, 60), (2.5, 0.0, 5.0, 0.99, 120)]:
        g = daily_exit_probabilities(*args)
        m = simulate_daily_exit(*args, n_paths=60000, rng=3)
        assert abs(g.p_exit - m.p_exit) < 0.01
        assert abs(g.expected_days - m.expected_days) < 1.5
        assert abs(g.expected_z_close - m.expected_z_close) < 0.03


def test_expected_exit_time_vs_daily_limit():
    """Daily monitoring misses crossings between closes; shifting the continuous barriers outward by
    0.5826 x (daily s.d.) (Broadie, Glasserman & Kou 1997) reconciles the two."""
    kappa = 0.01
    phi = np.exp(-kappa)
    daily = daily_exit_probabilities(2.0, 0.5, 4.0, phi, 5000, ngrid=1201).expected_days
    raw = expected_exit_time_continuous(2.0, 0.5, 4.0, kappa)
    c = 0.5826 * np.sqrt(1 - phi * phi)
    corr = expected_exit_time_continuous(2.0, 0.5 - c, 4.0 + c, kappa)
    assert daily > raw                                   # discrete monitoring makes exits later
    assert abs(daily - corr) / daily < 0.03


def test_inference_helpers():
    r = np.random.default_rng(0).normal(0.0005, 0.01, 1500)
    t = sharpe_diff_test(r, r.copy(), B=200)
    assert abs(t["diff"]) < 1e-12 and t["pvalue"] > 0.9
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(benjamini_hochberg([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])
