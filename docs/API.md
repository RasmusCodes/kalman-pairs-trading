# HTTP API

`kpt serve` (or `uvicorn kpt.api.app:app --port 8820`) serves the research terminal at `/` and a JSON API. It needs
no central platform. Interactive OpenAPI docs: `/docs`.

| Method | Path | Returns |
|---|---|---|
| GET | `/api/health` | `{status, package_version, model_versions, cases_available, experiments_available}` |
| GET | `/api/project` | `project.json` (machine-readable project metadata) |
| GET | `/api/experiments` | `exports/index.json`: one row per exported experiment |
| GET | `/api/experiments/{experiment_id}` | one `kpt.experiment/1` envelope (see SCHEMAS.md) |
| GET | `/api/pairs` | case studies: id, group, period, Engle-Granger p (last 2 years), walk-forward net Sharpe per family; the basket row has `kind: "basket"`, `x` = list of peers, the median formation EG p and no Sharpe ratios (not traded) |
| GET | `/api/pairs/{y}/{x}` | full case-study payload (needs `results/cases/`, built locally); `/api/pairs/CAT/BASKET` is the basket analysis (hedge windows and summary, Kalman weights, innovation z, common-trend model) |
| GET | `/api/pairs/{y}/{x}/kalman?delta=&rmult=&days=&n_form=` | live Kalman hedge on the locally cached prices for any noise setting |
| POST | `/api/filter` | Kalman hedge on series you send (no local data needed) |
| GET | `/api/synthetic?scenario=&seed=&n=&n_form=&models=` | a synthetic pair with known truth and the chosen models' estimates |

## POST /api/filter

Request:

```json
{"y": [4.10, 4.12, ...], "x": [3.95, 3.97, ...], "dates": ["2026-01-02", ...],
 "delta": 0.001, "rmult": 1.0, "n_form": 252}
```

`y`, `x`: log prices of equal length > n_form + 1. Measurement noise h = rmult x the OLS residual variance of the
first `n_form` observations; process noise q_alpha = q_beta = delta x h; the regressor is centred at its first value.

Response (all arrays cover the observations after `n_form`):

```json
{"dates": [...], "delta": 0.001, "rmult": 1.0, "h_hat": 1.2e-4,
 "beta": [...], "beta_sd": [...], "alpha": [...], "innovation": [...], "innovation_sd": [...],
 "z": [...], "kalman_gain_beta": [...], "loglik": 1234.5}
```

`alpha` is the intercept of the uncentred relation y = alpha + beta x. Missing values are `null` (never NaN).

## GET /api/synthetic

`scenario` in `constant | rw_beta | break | breakdown | partial | sine`; `models` is a comma list of model specs:
`STATIC, EG, ROLL<window>, KF-MLE, KF-EQ, KF-d<delta>, CHAN-d<delta>, KF-SPREAD`. Returns `true_beta`, `true_spread`,
`break_index` and per model `beta`, `beta_sd`, `z`.

## Python API (the same functions the service calls)

```python
from kpt.ssm import kalman_filter, rts_smoother, pairs_regression, fit_dynreg, fit_pci, em
from kpt.signals import build_model, ThresholdRule, assess
from kpt.backtest import Backtester, BacktestConfig, CostModel, Market, PairProgram
from kpt.stats import adf, engle_granger, cusum, page_cusum, pelt, fit_ou, daily_exit_probabilities

sig = build_model("KF-d0.001").compute(log_y, log_x, n_form=504)   # causal signals: sig.beta, sig.z, sig.spread_sd
```
