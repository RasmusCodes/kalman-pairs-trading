# 06 Unit roots, cointegration and structural breaks

## Augmented Dickey-Fuller

$$\Delta y_t = a + \rho\,y_{t-1} + \sum_{i=1}^p\gamma_i\Delta y_{t-i} + e_t,\qquad H_0: \rho = 0\ \text{(unit root)},\quad H_1: \rho < 0.$$

The lagged differences soak up short-run autocorrelation so that $e_t$ is white. The statistic is the usual t-ratio
of $\hat\rho$, but under $H_0$ the regressor $y_{t-1}$ is a random walk and the ratio converges to a functional of
Brownian motion, $\int W\,dW / \sqrt{\int W^2}$ (demeaned when a constant is included) - not to N(0,1). Its
distribution is skewed left: the 5% critical value with a constant is about -2.86, not -1.65. p-values come from
MacKinnon's (1994) response surfaces ($p = \Phi(\text{polynomial in } \tau)$, separate small-p and large-p branches)
and critical values from MacKinnon (2010), $\tau(T) = b_0 + b_1/T + b_2/T^2 + b_3/T^3$. Lag length: AIC over
$0..\lceil 12(n/100)^{1/4}\rceil$ on a common sample, then re-estimated. Our statistic, p-value, lag and critical
values equal statsmodels' to 1e-8.

## Engle-Granger

Step 1: OLS $y_t = a + b\,x_t + u_t$. Step 2: ADF without constant on $\hat u_t$. Because $\hat b$ was chosen to make
$\hat u$ as small - and as stationary-looking - as possible, the residual test is biased towards rejection, and needs
more negative critical values that grow with the number of variables N (about -3.34 at 5% for N = 2). In the CRSP
test windows only 10% of the 480 selected pairs passed at 5%, roughly the rate expected for independent random walks
(5-9% in other studies), and trading only those pairs did not help (S5).

## CUSUM and CUSUM of squares (Brown, Durbin & Evans 1975)

With recursive residuals $w_t$ (note 04), $W_r = \sum_{t=k+1}^r w_t/\hat\sigma$ behaves like a Brownian motion under
stability. A boundary crossing probability for straight lines gives the bounds
$\pm a\,[\sqrt{n-k} + 2(r-k)/\sqrt{n-k}]$ with $a$ = 0.850, 0.948, 1.143 for 10%, 5%, 1%. CUSUM detects shifts in the
mean of forecast errors; the CUSUM of squares $S_r = \sum_{k+1}^r w_t^2/\sum_{k+1}^n w_t^2$ tracks the diagonal
$(r-k)/(n-k)$ within $\pm c_0$ (Edgerton & Wells 1994) and detects variance changes. Paths match statsmodels'
RecursiveLS to 1e-6 / 1e-9.

**Why they fail on pairs.** The derivation assumes iid errors. A pairs spread is persistent ($\phi \approx 0.95$-0.98),
so recursive residuals of the levels regression are strongly autocorrelated, the cumulative sum wanders, and the 5%
test rejected stability for **96% of stable synthetic pairs**. Model the spread's dynamics first and monitor *its*
innovations.

## Page's CUSUM (online)

On standardised innovations $e_t$ (iid N(0,1) under the model),

$$S^+_t = \max(0, S^+_{t-1} + e_t - k),\qquad S^-_t = \max(0, S^-_{t-1} - e_t - k),\qquad \text{alarm when } \max(S^+_t, S^-_t) > h.$$

$k$ is half the shift one wants to detect fastest (in s.d.), $h$ trades detection delay against the in-control
average run length (ARL0). With $k = 0.5$, $h \approx 4.33$-4.39 gives ARL0 ~ 250 days (calibrated by Monte Carlo,
`scripts/calibrate_page.py`). Fat tails make real false-alarm rates higher than nominal: in the CRSP test windows the
monitor fired in 73% of 126-day windows (nominal ~40%).

## Adapting versus following

A filter with process noise adapts to a break; its innovations soon look normal again, so any alarm must fire during
the transient. A model with frozen parameters keeps showing the break as a persistent bias. At a matched 20%
false-alarm rate over 252 days (thresholds calibrated on separate stable simulations), when cointegration dies the
Page CUSUM detected the breakdown within 126 days in 58% of cases on the frozen formation spread's OU innovations,
57% on a slow Kalman filter's innovations and 18% on the MLE filter's innovations (which absorbs the drift). For a
hedge-ratio jump: 69%, 46% and 44%.

## Andrews' sup-F

For a single break at an unknown date, compute the Chow statistic for every candidate date in the middle
$[0.15n, 0.85n]$ and take the maximum. Under stability $k\cdot F(\pi)$ converges to $\|B(\pi)\|^2/(\pi(1-\pi))$ for a
k-dimensional Brownian bridge $B$; the supremum's quantiles are simulated (4,000 bridge paths of 1,000 steps) and match Andrews'
table (k = 1: 7.12 / 8.59 / 12.37 vs 7.12 / 8.68 / 12.16 at 10 / 5 / 1%).

## PELT

Minimise $\sum_{\text{segments}} C(\text{segment}) + \beta \times \#\text{changes}$ with $C$ = twice the Gaussian negative
log-likelihood of a segment with its own mean and variance ($n_s\log\hat\sigma_s^2$). Optimal partitioning computes
$F(t) = \min_{s<t} F(s) + C(s,t) + \beta$ in $O(n^2)$; PELT prunes every $s$ with $F(s) + C(s,t) > F(t)$ (it can never be
optimal later), which keeps it exact and usually linear. Tests check PELT against the exact dynamic programme. The
same caveat applies: on a persistent spread the iid-segment cost finds change points in every stable path.
