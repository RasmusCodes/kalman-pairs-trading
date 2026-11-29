# The mathematics, derived step by step

Each note derives the equations a module implements, explains every matrix, states assumptions and numerical
issues, and points to the code and to the tests that check it against a library or a known answer.

| Note | Topics | Code |
|---|---|---|
| [01 State-space models](01_state_space.md) | measurement and transition equations, what each matrix means, the pairs model, centring, Chan's parametrisation as an exact transform, multivariate (common-trend) models | `kpt/ssm/model.py`, `models.py` |
| [02 The Kalman filter](02_kalman_filter.md) | derivation from one Gaussian identity, gain, Joseph form, Cholesky, missing data, priors and conditioning | `kpt/ssm/filter.py`, `fast.py` |
| [03 Likelihood, MLE, smoother, EM](03_likelihood_smoother_em.md) | prediction-error decomposition, concentrated likelihood, transforms and standard errors, why MLE over-fits pairs, RTS smoother, lag-one covariance, EM | `kpt/ssm/mle.py`, `smoother.py`, `em.py` |
| [04 Steady state and least squares](04_steady_state_rls.md) | Riccati recursion, local level = exponential smoothing, equivalent rolling window, recursive least squares = Kalman with Q = 0, recursive residuals | `kpt/ssm/steady_state.py`, `kpt/stats/ols.py` |
| [05 Spread models and Ornstein-Uhlenbeck](05_spread_ou.md) | partial cointegration, R^2 of mean reversion, OU discretisation, half-life, convergence probability (erfi), expected holding time, daily monitoring and the BGK correction | `kpt/ssm/fast.py`, `kpt/stats/ou.py`, `kpt/signals/opportunity.py` |
| [06 Unit roots and structural breaks](06_tests_breaks.md) | ADF, Engle-Granger and MacKinnon, CUSUM / CUSUM of squares, Page CUSUM and run lengths, Andrews' sup-F, PELT; why persistent spreads break textbook tests | `kpt/stats/unitroot.py`, `breaks.py` |
| [07 Backtesting and inference](07_backtesting.md) | P&L of shares vs a residual, costs and impact, borrow, execution timing, walk-forward design, Sharpe-difference tests, multiple testing | `kpt/backtest/`, `kpt/stats/inference.py` |
