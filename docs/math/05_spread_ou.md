# 05 Spread models and the Ornstein-Uhlenbeck process

## Putting the spread into the state: partial cointegration

$$y_t = \beta_t (x_t - c) + l_t + m_t + \varepsilon_t,\qquad \beta_{t+1} = \beta_t + \eta^\beta_t,\quad l_{t+1} = l_t + \eta^l_t,\quad m_{t+1} = \phi\,m_t + \eta^m_t.$$

State $(\beta_t, l_t, m_t)'$, $Z_t = [x_t - c,\ 1,\ 1]$, $T = \mathrm{diag}(1, 1, \phi)$, $Q = \mathrm{diag}(q_\beta, q_l, q_m)$.
The spread is split into a mean-reverting part $m_t$ (what a trader can expect back) and a random-walk part $l_t$
(permanent drift; Clegg & Krauss 2018 without the time-varying hedge). The two are identified by their dynamics: a
random walk's changes are white, an AR(1)'s changes are negatively autocorrelated. The share of spread-change variance
that is mean-reverting is

$$R^2_{MR} = \frac{\operatorname{Var}(\Delta m)}{\operatorname{Var}(\Delta m) + \operatorname{Var}(\Delta l)} = \frac{2q_m/(1+\phi)}{2q_m/(1+\phi) + q_l},$$

using $\operatorname{Var}(\Delta m) = 2\operatorname{Var}(m)(1-\phi) = 2q_m/(1+\phi)$. The AR(1) state starts from its stationary
distribution $N(0, q_m/(1-\phi^2))$; the signal is $m_{t|t}/\sqrt{q_m/(1-\phi^2)}$. On CRSP test pairs the median MLE
had $\phi = 0.978$ (half-life 32 days) and $R^2_{MR} = 0.67$. With five parameters on two years of data, the split
between $l_t$ and $m_t$ is often weakly identified (a test recovers $\phi$ only to about +-0.04 on 2,500 days).

## Ornstein-Uhlenbeck and its daily discretisation

$$dS = \kappa(\mu - S)\,dt + \sigma\,dW.$$

Solving the linear SDE over one day: $S_{t+1} = \mu + e^{-\kappa}(S_t - \mu) + \int_t^{t+1}\sigma e^{-\kappa(t+1-s)}dW_s$, i.e. an
AR(1) $S_{t+1} = c + \phi S_t + u_t$ with

$$\phi = e^{-\kappa},\qquad \mu = \frac{c}{1-\phi},\qquad \operatorname{Var}(u) = \sigma^2\frac{1-e^{-2\kappa}}{2\kappa},\qquad \sigma_s^2 = \frac{\sigma^2}{2\kappa} = \frac{\operatorname{Var}(u)}{1-\phi^2}.$$

So OLS of $S_t$ on $S_{t-1}$ estimates everything; the half-life (time for the expected deviation to halve) is
$\ln 2/\kappa = -\ln 2/\ln\phi$, with a confidence interval mapped from $\phi \pm 1.96\,\mathrm{se}$ (it explodes as
$\phi \to 1$).

## Will the trade converge? A closed form

Use $z = (S - \mu)/\sigma_s$; then $dz = -\kappa z\,dt + \sqrt{2\kappa}\,dW$ and the generator is
$\mathcal L f = \kappa(f'' - z f')$. A short-spread trade opened at $z_0$ closes at $z_e < z_0$ (convergence) or
$z_s > z_0$ (stop). $u(z) = P(\text{hit } z_e \text{ before } z_s \mid z)$ solves $\mathcal L u = 0$ with $u(z_e) = 1$,
$u(z_s) = 0$. Write $u' = w$: $w' = z\,w$, so $w = C e^{z^2/2}$ (the *scale density*) and

$$u(z_0) = \frac{S(z_s) - S(z_0)}{S(z_s) - S(z_e)},\qquad S(z) = \int_0^z e^{u^2/2}du = \sqrt{\tfrac\pi2}\,\operatorname{erfi}(z/\sqrt2).$$

$\kappa$ cancels: speed decides *when* a barrier is hit, not *which*. Example: $z_0 = 2$, exit at 0.5, stop at 4
gives 99.5% (checked against a fine-step Monte Carlo in the tests).

## Expected holding time

$\tau$ = first time either barrier is hit; $w(z) = E[\tau \mid z]$ solves $\mathcal L w = -1$, $w(z_e) = w(z_s) = 0$, i.e.
$\kappa(w'' - z w') = -1$. `expected_exit_time_continuous` solves it by central finite differences (a tridiagonal
system). Closed forms exist as double integrals of $e^{\pm z^2/2}$; the grid is simpler and exact to grid error.

## What a daily trader actually faces

Positions are checked at daily closes and are closed after at most $H$ days. With $\phi = e^{-\kappa}$ the exact
transition is $z' \mid z \sim N(\phi z, 1 - \phi^2)$. On a grid of interior points with trapezoid weights,

$$P^{exit}_h(z) = \Phi\!\left(\frac{z_e - \phi z}{\sqrt{1-\phi^2}}\right) + \int_{z_e}^{z_s} P^{exit}_{h-1}(z')\,p(z'\mid z)\,dz',\qquad P^{exit}_0 = 0,$$

and the same recursion with $E[z'\,1\{z' \le z_e\}] = \phi z\,\Phi(a) - \sqrt{1-\phi^2}\,\varphi(a)$ gives the expected level at
which the trade closes (the overshoot past the exit, the gap past the stop, the level at the time stop), and with
"+1 per day alive" the expected holding time. This is what `daily_exit_probabilities` returns; Monte Carlo agrees to
about 0.003 in probability.

Daily monitoring misses crossings between closes, so exits come later than in continuous time. Shifting the
continuous barriers outward by $0.5826\,\sqrt{1-\phi^2}$ (the Broadie-Glasserman-Kou correction) reconciles the two
(within 3% in the tests).

## From z to money

For a position of \$1 in A and \$$\beta$ in B the gross exposure is $1 + |\beta|$, so a spread move $\Delta S$ is a return of
$\Delta S/(1+|\beta|)$ on gross. The expected gross return of a short-spread trade is
$(z_0 - E[z_{close}])\,\sigma_s/(1+|\beta|)$; subtract the round-trip cost (two legs, in and out) and borrow on the short
leg for the expected holding time. `kpt.signals.opportunity.assess` reports all of it, plus the reasons a trade is
rejected (no mean reversion, inside the exit band, beyond the stop, costs, short not available, or a recent break
alarm - the OU numbers assume the relationship is intact).
