# 02 The Kalman filter

## One identity does all the work

If two random vectors are jointly normal,

$$\begin{pmatrix} a \\ y\end{pmatrix} \sim N\!\left(\begin{pmatrix}\mu_a\\ \mu_y\end{pmatrix}, \begin{pmatrix}\Sigma_{aa} & \Sigma_{ay}\\ \Sigma_{ya} & \Sigma_{yy}\end{pmatrix}\right)
\;\Longrightarrow\;
a \mid y \sim N\!\left(\mu_a + \Sigma_{ay}\Sigma_{yy}^{-1}(y - \mu_y),\; \Sigma_{aa} - \Sigma_{ay}\Sigma_{yy}^{-1}\Sigma_{ya}\right).$$

*Proof sketch.* Let $e = a - \mu_a - \Sigma_{ay}\Sigma_{yy}^{-1}(y-\mu_y)$. Then $\operatorname{Cov}(e, y) = \Sigma_{ay} - \Sigma_{ay}\Sigma_{yy}^{-1}\Sigma_{yy} = 0$, so $e$ is independent of $y$ (jointly normal and uncorrelated), and $a = \mu_a + \Sigma_{ay}\Sigma_{yy}^{-1}(y-\mu_y) + e$ with $\operatorname{Var}(e) = \Sigma_{aa} - \Sigma_{ay}\Sigma_{yy}^{-1}\Sigma_{ya}$.
The conditional mean is a regression of $a$ on $y$; the conditional variance is what the regression cannot explain.

## Applying it each day

Write $Y_{t-1} = (y_1,\dots,y_{t-1})$ and suppose $\alpha_t \mid Y_{t-1} \sim N(a_{t|t-1}, P_{t|t-1})$.

**Update.** Because $y_t = d_t + Z_t\alpha_t + \varepsilon_t$ with $\varepsilon_t$ independent of $\alpha_t$ and $Y_{t-1}$:

$$E[y_t\mid Y_{t-1}] = d_t + Z_t a_{t|t-1},\qquad \operatorname{Var}(y_t\mid Y_{t-1}) = Z_tP_{t|t-1}Z_t' + H_t =: F_t,$$
$$\operatorname{Cov}(\alpha_t, y_t\mid Y_{t-1}) = P_{t|t-1}Z_t'.$$

Plug into the identity with $a = \alpha_t$, $y = y_t$ (everything conditional on $Y_{t-1}$):

$$v_t = y_t - d_t - Z_t a_{t|t-1}\qquad\text{(innovation: today's surprise)}$$
$$K_t = P_{t|t-1}Z_t'F_t^{-1}\qquad\text{(Kalman gain)}$$
$$a_{t|t} = a_{t|t-1} + K_t v_t,\qquad P_{t|t} = P_{t|t-1} - K_tZ_tP_{t|t-1}.$$

**Predict.** $\alpha_{t+1} = c_t + T_t\alpha_t + R_t\eta_t$ is linear in $\alpha_t$ plus independent noise, so

$$a_{t+1|t} = c_t + T_t a_{t|t},\qquad P_{t+1|t} = T_tP_{t|t}T_t' + R_tQ_tR_t'.$$

By induction every distribution stays normal, so these two moments are the whole story.

## Reading the gain

For the scalar local-level model ($Z = T = 1$), $K_t = P_{t|t-1}/(P_{t|t-1} + h)$ lies in $(0,1)$: the new estimate is a
weighted average of the old estimate and today's observation, weighted by their precisions. Large process noise
keeps $P$ large and $K$ near 1 (follow the data); large measurement noise keeps $K$ near 0 (trust the past).

In the pairs model the gain for $\beta$ is $K_{\beta,t} = (P_{12} + P_{22}\,x^c_t)/F_t$: proportional to how far today's
regressor is from the centre. A day on which the hedge leg sits at its centre says almost nothing about the slope.
The terminal's lab plots $K_{\beta,t}$ - its spikes are exactly that effect.

## The Joseph form

$P_{t|t} = P - KZP$ is correct algebra but not robust arithmetic: it subtracts two nearly equal matrices and can lose
symmetry or turn indefinite. The equivalent Joseph form

$$P_{t|t} = (I - K_tZ_t)\,P_{t|t-1}\,(I - K_tZ_t)' + K_tH_tK_t'$$

is a sum of two positive semi-definite terms, so rounding cannot make it indefinite. (Expand it with
$K_t = P Z'F^{-1}$: the cross terms combine back to $P - KZP$.) The generic filter uses it; the unrolled 2-state filter
writes it out element by element.

## Numerics used here

- $F_t$ is factorised by Cholesky; $F^{-1}v$ and $\log|F|$ come from the factor (never `inv`).
- Covariances are symmetrised after each step.
- **Missing data**: if $y_t$ is missing the update is skipped ($a_{t|t} = a_{t|t-1}$); if only some elements are
  missing, the observed rows of $Z_t$, $H_t$ are used (a selection matrix).
- **Prior**: a large $P_1$ approximates a diffuse prior; the first $m$ likelihood terms are then dropped (`burn`),
  because they carry the arbitrary prior variance. Exact diffuse initialisation (Koopman 1997) is not implemented.
- **Conditioning**: centre regressors (note 01). With log prices near 4 and $P_1 = 10^6$, uncentred filters differ
  between implementations by up to 0.5 in early hedge ratios; centred, our filter matches statsmodels and pykalman to
  about 3e-7 (and to 1e-13 between our two implementations).

## Filtered, predicted and smoothed

$a_{t|t-1}$ uses data to $t-1$ (it is what you knew before today's close), $a_{t|t}$ uses data to $t$ (what you know at
today's close), $a_{t|n}$ uses all data (hindsight, note 03). A trading signal at the close of $t$ may use $a_{t|t}$;
the backtester then trades at the next open. The tests check that changing data after $t$ never changes any signal
at or before $t$.
