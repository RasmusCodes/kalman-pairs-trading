# 04 Steady state, exponential smoothing and least squares

## The Riccati recursion

Combine the update and prediction for the covariance of a time-invariant model:

$$P_{t+1} = T P_t T' - T P_t Z'(Z P_t Z' + H)^{-1} Z P_t T' + RQR'.$$

The data never enter: the uncertainty path is known in advance. For detectable and stabilisable systems $P_t$
converges to a fixed point $\bar P$, and the gain to $\bar K = \bar P Z'(Z\bar P Z' + H)^{-1}$; the filter forgets its prior.

## Local level = exponential smoothing

For $y_t = \mu_t + \varepsilon_t$, $\mu_{t+1} = \mu_t + \eta_t$ with $\operatorname{Var}\eta / \operatorname{Var}\varepsilon = q$ (take $h = 1$),
the fixed point solves $P = P - \frac{P^2}{P+1} + q$, i.e. $P^2 - qP - q = 0$:

$$\bar P = \frac{q + \sqrt{q^2 + 4q}}2,\qquad \bar K = \frac{\bar P}{\bar P + 1}.$$

The steady-state filter is $a_t = a_{t-1} + \bar K (y_t - a_{t-1}) = \bar K y_t + (1-\bar K) a_{t-1}$: exponential
smoothing with weight $\bar K$ (Muth 1960). The signal-to-noise ratio $q$ is therefore a forgetting rate. An EWMA with
weight $K$ has mean lag $(1-K)/K$; a rolling window of $L$ days has mean lag $(L-1)/2$; equal lags give
$L = (2 - K)/K$ - the window a rolling regression would need to adapt as fast. `tests/test_ssm.py` checks the closed
form against the iteration and checks that the filter's gain converges to it.

With a time-varying design (the pairs model) there is no fixed point, but the same intuition holds: $q_\beta/h$ sets
how many days of evidence the hedge ratio effectively averages.

## Recursive least squares is the Kalman filter with $Q = 0$

Set $T = I$, $Q = 0$ and a diffuse prior in the regression model. After $t$ observations the posterior mean is the OLS
estimate on $1..t$ and $P_{t|t} = h\,(X_t'X_t)^{-1}$. The update

$$b_t = b_{t-1} + \frac{M_{t-1}x_t}{1 + x_t'M_{t-1}x_t}\,(y_t - x_t'b_{t-1}),\qquad M_t = M_{t-1} - \frac{M_{t-1}x_tx_t'M_{t-1}}{1 + x_t'M_{t-1}x_t}$$

(with $M = (X'X)^{-1}$) is the Sherman-Morrison formula - and also the Kalman update with $F_t/h = 1 + x_t'M_{t-1}x_t$.

The standardised one-step errors

$$w_t = \frac{y_t - x_t'b_{t-1}}{\sqrt{1 + x_t'(X_{t-1}'X_{t-1})^{-1}x_t}}$$

are the **recursive residuals** of Brown, Durbin & Evans (1975): independent $N(0, \sigma^2)$ when the relationship is
stable. Their cumulative sum is the CUSUM statistic (note 06). So one machine gives three things: OLS (Q = 0, look at
the end), exponentially weighted regression (Q > 0), and a stability test (look at the innovations).

## Rolling OLS in O(n)

The window sums $S_x, S_y, S_{xx}, S_{xy}, S_{yy}$ update by adding the new day and dropping the oldest, so

$$\hat\beta_t = \frac{S_{xy} - S_xS_y/L}{S_{xx} - S_x^2/L},\qquad \hat a_t = \bar y - \hat\beta_t\bar x,\qquad s_t^2 = \frac{S_{yy} - S_y^2/L - \hat\beta_t(S_{xy} - S_xS_y/L)}{L-2}.$$

Values are shifted by a constant before summing to avoid cancellation; the result matches one OLS per window to
1e-12. The lab's rolling model uses the window ending at $t-1$, so its residual at $t$ is a one-step forecast error
like the Kalman innovation.

## Why short rolling windows estimate hedge ratios badly

$\operatorname{Var}(\hat\beta) = s^2 / \sum (x_i - \bar x)^2$. Over 60-120 days a log price may move only a few tenths, so the
denominator is small and $\hat\beta$ is noisy: on synthetic pairs with a constant hedge ratio, 120-day rolling OLS
missed it by 0.11 (RMSE) against 0.03 for static OLS and 0.02 for the Kalman filter, and on CRSP test pairs 60-day
rolling hedges had 11% *higher* hedged-return variance than 250-day ones.
