# 03 Likelihood, maximum likelihood, smoother and EM

## Prediction-error decomposition

Any joint density factorises as $p(y_1,\dots,y_n) = \prod_t p(y_t\mid Y_{t-1})$. In a linear Gaussian state-space model
each factor is $N(d_t + Z_ta_{t|t-1},\ F_t)$ - exactly what the filter computes - so

$$\log L(\theta) = -\frac12\sum_{t=1}^n\Big[p\log 2\pi + \log|F_t| + v_t'F_t^{-1}v_t\Big].$$

One filter pass evaluates the exact likelihood of any parameter vector $\theta$ (noise variances, AR coefficients...).

## Maximum likelihood in practice

- **Constraints by transformation.** Optimise an unconstrained $u$: variances $\sigma^2 = e^u$, AR coefficients
  $\phi = \tanh u$ (stationarity), probabilities $\mathrm{logit}^{-1}u$. L-BFGS-B, several starting points.
- **Standard errors.** Invert the numerical Hessian of $-\log L$ in $u$ space and map with the delta method,
  $\operatorname{Cov}(\hat\theta) \approx J\,\operatorname{Cov}(\hat u)\,J'$, $J = \mathrm{diag}(d\theta/du)$. Near a boundary
  (a variance going to 0 or to infinity) these are unreliable and the result says so.
- **Concentrating out a scale.** If every variance is $\sigma^2$ times a known pattern, running the filter with
  $\sigma^2 = 1$ gives $v_t$ and $F^*_t$, and $\partial\log L/\partial\sigma^2 = 0$ gives
  $\hat\sigma^2 = \frac1N\sum v_t^2/F^*_t$ and
  $\log L_c = -\frac N2[\log 2\pi + 1 + \log\hat\sigma^2] - \frac12\sum\log F^*_t$: one parameter fewer to search.

## Why maximum likelihood over-fits a pairs model

The random-walk-coefficient regression has no place for a mean-reverting spread. Suppose the truth is
$y_t = a + \beta x_t + s_t$ with $s_t$ AR(1), $\phi = 0.95$. The model must explain the persistent $s_t$ somehow:
with a constant intercept it has to call $s_t$ measurement noise (white, which it is not); with a random-walk
intercept it can track $s_t$ closely, and the innovations become nearly white. The likelihood prefers the second:
on CRSP test pairs the MLE put $q/h$ at a median of 56 and in 28% of pair-windows above $10^6$ (the likelihood is
flat in that direction, so the optimiser runs off). The filter then *absorbs* every deviation as it happens - the
standardised innovation is a fresh surprise each day and carries no mean reversion. That filter traded 2,065 times
in the test split and lost (-1.05 net Sharpe) although its hedge ratios hedge well (note 07). The fix is to put the
spread into the state (note 05) or to fix a slow signal-to-noise ratio - neither of which made the strategy
profitable here.

## Smoother (Rauch-Tung-Striebel)

Given all data, consider $\alpha_t$ and $\alpha_{t+1}$ conditional on $Y_t$: jointly normal with
$\operatorname{Cov}(\alpha_t, \alpha_{t+1}\mid Y_t) = P_{t|t}T_t'$ and $\operatorname{Var}(\alpha_{t+1}\mid Y_t) = P_{t+1|t}$. The
regression of $\alpha_t$ on $\alpha_{t+1}$ has coefficient

$$J_t = P_{t|t}T_t'P_{t+1|t}^{-1}.$$

Future observations $y_{t+1},\dots$ affect $\alpha_t$ only through $\alpha_{t+1}$ (Markov property), so

$$a_{t|n} = a_{t|t} + J_t\,(a_{t+1|n} - a_{t+1|t}),\qquad P_{t|n} = P_{t|t} + J_t\,(P_{t+1|n} - P_{t+1|t})\,J_t',$$

run backwards from $a_{n|n}$. The lag-one covariance needed by EM is $\operatorname{Cov}(\alpha_{t+1}, \alpha_t\mid Y_n) = P_{t+1|n}J_t'$.
The smoothed path uses the future: it is for estimation and diagnosis, never a signal.

## EM (Shumway & Stoffer 1982)

With the states observed, the complete-data log-likelihood is (up to constants)

$$-\tfrac{n-1}2\log|Q| - \tfrac12\sum_t(\alpha_t - T\alpha_{t-1})'Q^{-1}(\alpha_t - T\alpha_{t-1}) - \tfrac n2\log|H| - \tfrac12\sum_t (y_t - Z_t\alpha_t)'H^{-1}(y_t - Z_t\alpha_t).$$

E-step: replace the unknown states by their smoothed moments,
$E[\alpha_t\alpha_t'] = P_{t|n} + a_{t|n}a_{t|n}'$, $E[\alpha_t\alpha_{t-1}'] = P_{t,t-1|n} + a_{t|n}a_{t-1|n}'$.
M-step: setting the derivatives with respect to $Q^{-1}$ and $H^{-1}$ to zero gives sample covariances,

$$\hat Q = \tfrac1{n-1}\sum_{t\ge2}\Big(S_{t,t} - S_{t,t-1}T' - TS_{t,t-1}' + TS_{t-1,t-1}T'\Big),\qquad
\hat H = \tfrac1n\sum_t\Big[(y_t - Z_ta_{t|n})(y_t - Z_ta_{t|n})' + Z_tP_{t|n}Z_t'\Big].$$

Each iteration cannot lower $\log L$ (Jensen's inequality); a test checks monotonicity, and the full-matrix version
reproduces pykalman's EM exactly. EM is robust far from the optimum and slow near it; the lab uses it as a check on
direct MLE.
