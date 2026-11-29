# 01 State-space models

## The model

A linear Gaussian state-space model has a hidden state $\alpha_t$ (m numbers) that evolves over time and an
observation $y_t$ (p numbers) that depends on it:

$$y_t = d_t + Z_t\,\alpha_t + \varepsilon_t,\qquad \varepsilon_t \sim N(0, H_t)\qquad\text{(measurement)}$$

$$\alpha_{t+1} = c_t + T_t\,\alpha_t + R_t\,\eta_t,\qquad \eta_t \sim N(0, Q_t)\qquad\text{(transition)}$$

$$\alpha_1 \sim N(a_1, P_1)\qquad\text{(prior)}$$

with $\varepsilon_t$, $\eta_s$ and $\alpha_1$ mutually independent.

| Symbol | Size | Meaning |
|---|---|---|
| $Z_t$ | p x m | how the state shows up in the data (design / loading matrix) |
| $d_t$ | p | known offset of the observation |
| $H_t$ | p x p | measurement noise: how far one observation scatters around what the state implies |
| $T_t$ | m x m | how the state moves from one day to the next ($I$ = random walk, $\phi$ = AR(1)) |
| $c_t$ | m | known drift of the state |
| $R_t$ | m x r | which states the r shocks hit (selection matrix) |
| $Q_t$ | r x r | process noise: how far the state may move per day |
| $a_1, P_1$ | m, m x m | belief about the state before the first observation |

The ratio of process to measurement noise is the one number that matters most: it decides how much of each surprise
the model attributes to a real change of the state (and moves the state) versus noise (and ignores it).

## The pairs model: a time-varying regression

For two log prices $y_t$ (leg A) and $x_t$ (leg B) let the state be the intercept and hedge ratio,
$\alpha_t = (a_t, \beta_t)'$, and let both follow random walks:

$$y_t = a_t + \beta_t\,x_t + \varepsilon_t,\qquad \begin{pmatrix}a_{t+1}\\ \beta_{t+1}\end{pmatrix} = \begin{pmatrix}a_t\\ \beta_t\end{pmatrix} + \eta_t,\qquad \eta_t \sim N\!\left(0, \begin{pmatrix}q_a & 0\\ 0 & q_\beta\end{pmatrix}\right).$$

So $Z_t = [1,\ x_t]$ changes every day (the regressor is data), $T = I$, $R = I$, $H = h$. With $Q = 0$ this is
ordinary least squares computed recursively; with $Q > 0$ old observations are gradually forgotten.

Holding \$1 of A and \$$\beta$ short of B earns approximately $\Delta y - \beta\,\Delta x$ over a short interval, so in
log prices $\beta$ is a *dollar* hedge ratio.

## Centring the regressor (conditioning)

Log prices sit near 4-6 and vary by a few tenths over a window, so the columns $1$ and $x_t$ are almost collinear.
With a large-variance prior ($P_1 = 10^6 I$) the first updates involve numbers of order $10^7$ that must cancel to
order $10^{-4}$; in floating point the early hedge ratios then depend on rounding (we measured differences of up to
0.5 between implementations, and the same happens in statsmodels and pykalman). Replace $x_t$ by $x_t - c$ with
$c = x_1$:

$$y_t = a'_t + \beta_t (x_t - c) + \varepsilon_t,\qquad a'_t = a_t + \beta_t c.$$

Every fitted value is unchanged, $\beta_t$ is unchanged, and the design is well conditioned. Note that the two
parametrisations imply different dynamics if $Q$ is diagonal in each: a random-walk step in $\beta$ *pivots the line
around the data* in the centred model but *around $x = 0$* (far from the data) in the uncentred one, where it
mostly moves the level.

## Chan's parametrisation as an exact transform

Chan (2013) uses the uncentred model with $V_w = \frac{\delta}{1-\delta} I$. Because the centred state is a linear map
of the uncentred one, $\alpha' = A\,\alpha$ with $A = \begin{pmatrix}1 & c\\ 0 & 1\end{pmatrix}$, the same model
in centred coordinates has

$$Q' = A\,Q\,A' = \begin{pmatrix} q_a + c^2 q_\beta & c\,q_\beta\\ c\,q_\beta & q_\beta\end{pmatrix},\qquad P_1' = A P_1 A'.$$

`kpt.ssm.fast.chan_q` implements this; a test checks that it reproduces the uncentred filter to 1e-9. Chan's
numbers are in price units of his ETF example; the lab expresses them relative to the formation residual variance.

## Multivariate observations: a common trend

For p assets in a basket,

$$y_{i,t} = \mu_i + \lambda_i\,\tau_t + m_{i,t} + \varepsilon_{i,t},\qquad \tau_{t+1} = \tau_t + \eta_t,\qquad m_{i,t+1} = \phi_i m_{i,t} + u_{i,t}.$$

The state is $(\tau_t, m_{1,t}, \dots, m_{p,t})'$, $Z = [\lambda \mid I_p]$, $T = \mathrm{diag}(1, \phi_1, \dots, \phi_p)$.
The assets are cointegrated because they share one stochastic trend (Stock-Watson); each $m_{i,t}$ is that name's
mean-reverting deviation. The generic filter handles any p; `tests/test_ssm.py` matches statsmodels' likelihood.

## Assumptions to keep in mind

Linearity and Gaussian noise make the filter exact (and the likelihood exact). Daily equity returns have fat tails
and volatility clustering, so the filter is then the best *linear* estimator, its intervals are too narrow in
turbulent periods, and the innovations fail normality tests (the terminal shows these diagnostics per pair).
