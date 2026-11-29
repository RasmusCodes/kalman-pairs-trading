"""Maximum-likelihood estimation of state-space parameters.

The Kalman filter turns any parameter vector theta into an exact Gaussian log-likelihood log L(theta) (prediction
error decomposition), so estimation is numerical optimisation of that function:

    theta_hat = argmax_theta  -1/2 sum_t [ log|F_t(theta)| + v_t(theta)' F_t(theta)^{-1} v_t(theta) ]

Constraints are handled by optimising an unconstrained vector u and mapping it to the natural parameters:
    variances        sigma^2 = exp(u)              (always positive)
    AR coefficients  phi     = tanh(u)             (inside (-1, 1): stationary)
    probabilities    p       = 1 / (1 + exp(-u))
Standard errors come from the inverse Hessian of -log L in u-space, mapped to the natural scale with the delta
method: Cov(theta) = J Cov(u) J', J = d theta / d u. Near a boundary (a variance -> 0) the Hessian-based standard
error is unreliable, and the result says so.

``concentrated_loglik`` implements the scale-concentration trick (Harvey 1989, s.3.4): if every variance in the
model is proportional to a common sigma^2, the filter run with sigma^2 = 1 gives v_t and F*_t, and

    sigma_hat^2 = (1/N) sum v_t^2 / F*_t,       log L_c = -N/2 [log(2 pi) + 1 + log sigma_hat^2] - 1/2 sum log F*_t

so one fewer parameter is searched numerically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy import optimize

from .filter import LOG2PI, kalman_filter
from .model import StateSpaceModel

TRANSFORMS = {
    "log": (np.exp, np.log, np.exp),                                     # natural, inverse, derivative
    "tanh": (np.tanh, np.arctanh, lambda u: 1.0 - np.tanh(u) ** 2),
    "logit": (lambda u: 1.0 / (1.0 + np.exp(-u)), lambda p: np.log(p / (1.0 - p)),
              lambda u: np.exp(-u) / (1.0 + np.exp(-u)) ** 2),
    "none": (lambda u: u, lambda x: x, lambda u: np.ones_like(u)),
}


@dataclass
class Param:
    name: str
    init: float
    transform: str = "none"


@dataclass
class MLEResult:
    names: list[str]
    params: np.ndarray            # natural scale
    se: np.ndarray                # delta-method standard errors (NaN when the Hessian is not usable)
    u: np.ndarray                 # unconstrained optimum
    loglik: float
    nobs: int
    converged: bool
    message: str
    n_eval: int
    starts: list[dict] = field(default_factory=list)

    @property
    def k(self) -> int:
        return len(self.params)

    @property
    def aic(self) -> float:
        return -2.0 * self.loglik + 2.0 * self.k

    @property
    def bic(self) -> float:
        return -2.0 * self.loglik + np.log(self.nobs) * self.k

    def as_dict(self) -> dict:
        return {n: float(v) for n, v in zip(self.names, self.params)}

    def table(self) -> list[dict]:
        return [{"param": n, "estimate": float(v), "se": float(s)} for n, v, s in zip(self.names, self.params, self.se)]


def to_natural(u: np.ndarray, specs: Sequence[Param]) -> np.ndarray:
    return np.array([TRANSFORMS[s.transform][0](ui) for ui, s in zip(u, specs)], dtype=float)


def to_unconstrained(theta: np.ndarray, specs: Sequence[Param]) -> np.ndarray:
    return np.array([TRANSFORMS[s.transform][1](ti) for ti, s in zip(theta, specs)], dtype=float)


def numerical_hessian(f: Callable[[np.ndarray], float], x: np.ndarray, rel_step: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian (f evaluated 1 + 2k + 2k(k-1) times)."""
    x = np.asarray(x, dtype=float)
    k = len(x)
    h = rel_step * np.maximum(1.0, np.abs(x))
    H = np.empty((k, k))
    f0 = f(x)
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = h[i]
        fp, fm = f(x + ei), f(x - ei)
        H[i, i] = (fp - 2.0 * f0 + fm) / h[i] ** 2
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def fit(negloglik_u: Callable[[np.ndarray], float], specs: Sequence[Param], nobs: int, *,
        extra_starts: Sequence[Sequence[float]] = (), method: str = "L-BFGS-B", maxiter: int = 500,
        hessian: bool = True) -> MLEResult:
    """Minimise a negative log-likelihood written in unconstrained coordinates, from several starting points."""
    starts = [np.array([s.init for s in specs], dtype=float)] + [np.asarray(s, float) for s in extra_starts]
    best = None
    log = []
    n_eval = 0
    for theta0 in starts:
        u0 = to_unconstrained(theta0, specs)

        def obj(u):
            val = negloglik_u(u)
            return val if np.isfinite(val) else 1e300

        r = optimize.minimize(obj, u0, method=method, options={"maxiter": maxiter})
        n_eval += int(r.nfev)
        log.append({"start": theta0.tolist(), "negloglik": float(r.fun), "converged": bool(r.success)})
        if best is None or r.fun < best.fun:
            best = r
    u_hat = np.asarray(best.x, dtype=float)
    theta = to_natural(u_hat, specs)
    se = np.full(len(specs), np.nan)
    if hessian:
        try:
            Hu = numerical_hessian(negloglik_u, u_hat)
            cov_u = np.linalg.inv(Hu)
            if np.all(np.diag(cov_u) > 0):
                J = np.array([TRANSFORMS[s.transform][2](ui) for ui, s in zip(u_hat, specs)])
                se = np.sqrt(np.diag(cov_u)) * np.abs(J)
        except np.linalg.LinAlgError:
            pass
    return MLEResult([s.name for s in specs], theta, se, u_hat, -float(best.fun), nobs, bool(best.success),
                     str(best.message), n_eval, log)


def fit_model(build: Callable[[dict], StateSpaceModel], y, specs: Sequence[Param], *, burn: int = 0,
              **kw) -> MLEResult:
    """Generic MLE: ``build`` maps a dict of natural parameters to a StateSpaceModel; the generic filter scores it."""
    y = np.asarray(y, dtype=float)
    names = [s.name for s in specs]

    def nll(u):
        theta = to_natural(u, specs)
        try:
            res = kalman_filter(build(dict(zip(names, theta))), y, burn=burn)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return np.inf
        return -res.loglik

    nobs = int(np.sum(np.isfinite(y if y.ndim == 1 else y[:, 0]))) - burn
    return fit(nll, specs, nobs, **kw)


def concentrated_loglik(v: np.ndarray, F_star: np.ndarray, mask=None) -> tuple[float, float]:
    """Scale-concentrated log-likelihood from a filter run with sigma^2 = 1. Returns (loglik_c, sigma2_hat)."""
    v = np.asarray(v, float).ravel()
    F_star = np.asarray(F_star, float).ravel()
    ok = np.isfinite(v) & np.isfinite(F_star) & (F_star > 0)
    if mask is not None:
        ok &= mask
    N = int(ok.sum())
    s2 = float(np.sum(v[ok] ** 2 / F_star[ok]) / N)
    ll = -0.5 * N * (LOG2PI + 1.0 + np.log(s2)) - 0.5 * float(np.sum(np.log(F_star[ok])))
    return ll, s2
