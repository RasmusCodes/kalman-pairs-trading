"""Linear Gaussian state-space model container.

Notation (Durbin & Koopman, *Time Series Analysis by State Space Methods*, 2nd ed., 2012):

    measurement   y_t     = d_t + Z_t a_t + eps_t,        eps_t ~ N(0, H_t)      (p observations)
    transition    a_{t+1} = c_t + T_t a_t + R_t eta_t,    eta_t ~ N(0, Q_t)      (m states, r shocks)
    initial       a_1     ~ N(a1, P1)

Every system matrix may be time-invariant (2-D array) or time-varying (3-D array whose FIRST axis is time).
A time-varying design matrix Z_t is what turns a state-space model into a *time-varying regression*: in the
pairs model Z_t = [1, x_t] carries the price of the hedge leg and the state a_t = [alpha_t, beta_t]' holds the
intercept and hedge ratio.

What each matrix means:
    Z_t (p x m)  how the hidden state maps into what we observe (design / loading matrix)
    d_t (p)      known observation offset
    H_t (p x p)  measurement-noise covariance: how noisy one observation is around the model's prediction
    T_t (m x m)  how the state evolves from one period to the next (identity = random walk)
    c_t (m)      known state drift
    R_t (m x r)  how the r shocks load on the m states (selection matrix; identity when r = m)
    Q_t (r x r)  process-noise covariance: how much the hidden state is allowed to move per period
    a1, P1       mean and covariance of the state before the first observation (the prior)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np


def _as_matrix(x, name: str, ndim_static: int) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim < 2:  # scalar -> 1x1, vector -> one row (e.g. Z = [1, x] for a single observation)
        a = np.atleast_2d(a)
    if a.ndim not in (ndim_static, ndim_static + 1):
        raise ValueError(f"{name}: expected {ndim_static}-D (time-invariant) or {ndim_static + 1}-D (time-varying), got shape {a.shape}")
    return a


def _as_vector(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim not in (1, 2):
        raise ValueError(f"{name}: expected 1-D (time-invariant) or 2-D (time-varying), got shape {a.shape}")
    return a


@dataclass
class StateSpaceModel:
    """Container for the system matrices of a linear Gaussian state-space model.

    Parameters are stored as given; ``at(t)`` returns the matrices that apply at time t (0-based).
    """

    Z: np.ndarray
    H: np.ndarray
    T: np.ndarray
    Q: np.ndarray
    R: np.ndarray | None = None
    d: np.ndarray | None = None
    c: np.ndarray | None = None
    a1: np.ndarray | None = None
    P1: np.ndarray | None = None
    state_names: Sequence[str] | None = None
    obs_names: Sequence[str] | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.Z = _as_matrix(self.Z, "Z", 2)
        self.H = _as_matrix(self.H, "H", 2)
        self.T = _as_matrix(self.T, "T", 2)
        self.Q = _as_matrix(self.Q, "Q", 2)
        m = self.m
        if self.R is None:
            r = self.Q.shape[-1]
            if r != m:
                raise ValueError("R must be given when Q is not m x m")
            self.R = np.eye(m)
        else:
            self.R = _as_matrix(self.R, "R", 2)
        p = self.p
        self.d = np.zeros(p) if self.d is None else _as_vector(self.d, "d")
        self.c = np.zeros(m) if self.c is None else _as_vector(self.c, "c")
        self.a1 = np.zeros(m) if self.a1 is None else np.asarray(self.a1, dtype=float).reshape(m)
        self.P1 = np.eye(m) * 1e6 if self.P1 is None else np.asarray(self.P1, dtype=float).reshape(m, m)
        self._check()

    # ------------------------------------------------------------------ dimensions
    @property
    def p(self) -> int:
        return self.Z.shape[-2]

    @property
    def m(self) -> int:
        return self.Z.shape[-1]

    @property
    def r(self) -> int:
        return self.Q.shape[-1]

    @property
    def nobs_required(self) -> int | None:
        """Length of the time axis of time-varying matrices (None if every matrix is time-invariant)."""
        lens = set()
        for name, nd in (("Z", 3), ("H", 3), ("T", 3), ("Q", 3), ("R", 3)):
            a = getattr(self, name)
            if a.ndim == nd:
                lens.add(a.shape[0])
        for name in ("d", "c"):
            a = getattr(self, name)
            if a.ndim == 2:
                lens.add(a.shape[0])
        if len(lens) > 1:
            raise ValueError(f"time-varying matrices have different lengths: {sorted(lens)}")
        return lens.pop() if lens else None

    def _check(self) -> None:
        p, m, r = self.p, self.m, self.r
        if self.H.shape[-2:] != (p, p):
            raise ValueError(f"H must be {p}x{p}, got {self.H.shape}")
        if self.T.shape[-2:] != (m, m):
            raise ValueError(f"T must be {m}x{m}, got {self.T.shape}")
        if self.R.shape[-2:] != (m, r):
            raise ValueError(f"R must be {m}x{r}, got {self.R.shape}")
        if self.Q.shape[-2:] != (r, r):
            raise ValueError(f"Q must be {r}x{r}, got {self.Q.shape}")
        if self.d.shape[-1] != p or self.c.shape[-1] != m:
            raise ValueError("d / c have the wrong length")
        self.nobs_required  # raises if inconsistent

    # ------------------------------------------------------------------ access
    @staticmethod
    def _pick(a: np.ndarray, t: int, static_ndim: int) -> np.ndarray:
        return a[t] if a.ndim == static_ndim + 1 else a

    def at(self, t: int):
        """System matrices at time t: (Z, H, T, RQR', d, c)."""
        Z = self._pick(self.Z, t, 2)
        H = self._pick(self.H, t, 2)
        T = self._pick(self.T, t, 2)
        R = self._pick(self.R, t, 2)
        Q = self._pick(self.Q, t, 2)
        d = self._pick(self.d, t, 1)
        c = self._pick(self.c, t, 1)
        return Z, H, T, R @ Q @ R.T, d, c

    def with_(self, **kw) -> "StateSpaceModel":
        """Copy with some fields replaced (handy for likelihood surfaces and parameter sweeps)."""
        return replace(self, **kw)

    # ------------------------------------------------------------------ simulation
    def simulate(self, n: int, rng: np.random.Generator | int | None = None, a1_draw: bool = True):
        """Draw (y, states) from the model. With ``a1_draw=False`` the first state is fixed at a1."""
        rng = np.random.default_rng(rng)
        need = self.nobs_required
        if need is not None and need < n:
            raise ValueError(f"time-varying matrices cover {need} periods, asked for {n}")
        m, p = self.m, self.p
        a = rng.multivariate_normal(self.a1, self.P1) if a1_draw else self.a1.copy()
        ys = np.empty((n, p))
        states = np.empty((n, m))
        for t in range(n):
            Z, H, T, _, d, c = self.at(t)
            R = self._pick(self.R, t, 2)
            Q = self._pick(self.Q, t, 2)
            states[t] = a
            eps = rng.multivariate_normal(np.zeros(p), H) if np.any(H) else np.zeros(p)
            ys[t] = d + Z @ a + eps
            eta = rng.multivariate_normal(np.zeros(self.r), Q) if np.any(Q) else np.zeros(self.r)
            a = c + T @ a + R @ eta
        return ys, states
