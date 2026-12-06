# Output schemas

## Experiment envelope - `kpt.experiment/1` (`exports/kpt-<id>.json`)

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | `"kpt.experiment/1"` |
| `project` | string | `"kalman-pairs-trading"` |
| `experiment_id` | string | `kpt-` + first 12 hex of SHA-256 over the canonical JSON of name, kind, config and model versions |
| `name` | string | human-readable name |
| `kind` | string | `backtest`, `synthetic`, `case_study` or `diagnostic` |
| `evidence` | string | `out-of-sample test (pre-registered; corrected run, third look: Amendments 2 and 3)`, `synthetic (known truth)`, `case study (...)`, ... |
| `created_at` | string | UTC ISO-8601 |
| `package_version`, `model_versions` | string, object | code versions that produced the result (`kpt/version.py`) |
| `data` | object | `dataset`, `source`, `licence`, `licensed`, `dataset_digest` (SHA-256 of the input), `period` |
| `config` | object | everything needed to re-run (family, spec, rule, split, execution, pre-registration hash, ...) |
| `metrics` | object | summary statistics (`sharpe`, `sharpe_se`, `ann_return`, `max_drawdown`, `n_trades`, `cost_total_bps_yr`, ...); NaN is `null` |
| `files` | object | `daily_csv` (+ `daily_csv_sha256`), `qros_manifest` |
| extra keys | | `tests` (hypothesis results) or `table` (row-level summaries) where relevant |

## Daily CSV (`exports/kpt-<id>_daily.csv`)

Fixed header, one row per trading day:

```
date,experiment_id,strategy,net_return,equity,gross_leverage,n_open
2013-01-03,kpt-3a1c...,ROLL250,0.000123,10001230.0,0.45,9
```

`net_return` is the daily return on equity after all costs and borrow; `gross_leverage` = gross exposure / equity.

## quant-research-os run manifest (`exports/kpt-<id>_qros-run.json`)

Schema `qros.run-manifest/1` written by the vendored, unmodified `kpt/export/qros_emit.py`: project, experiment
(name, family, tags), code (git commit when available), params, data (dataset, SHA-256, licence flags), periods,
returns file (`date,net`, SHA-256) and metrics. `qros ingest exports/kpt-<id>_qros-run.json` registers the run.

## Catalogue (`exports/index.json`, `exports/index.csv`)

`{"schema": "kpt.experiment-index/1", "project", "generated_at", "experiments": [{experiment_id, name, kind,
evidence, created_at, file, sharpe, n_trades}]}`.

`exports/archive_first_look/` keeps the envelopes, daily CSVs and manifests superseded by Amendment 2 (the first test
evaluation with adjusted prices, and the case-study run with the first look's frozen configuration) under their
original experiment ids; they are not in the catalogue. The
diagnostic experiment "CRSP first look (superseded ...)" in the catalogue carries their hypothesis results and
summaries.

The second evaluation (3 December 2026) was superseded by Amendment 3, the traded-dollar-volume correction
([REPORT.md, section 11](../reports/REPORT.md#11-the-dollar-volume-correction-amendment-3)). Its
frozen configurations did not change, so the corrected run's envelopes have the same experiment ids and replaced its
files in place (the superseded files are in the repository history, and its result files in
`results/crsp/archive_v3_adjusted_dollar_volume/`). The diagnostic experiment "CRSP second look (superseded ...)"
carries its hypothesis results and summaries.

## Tables (`exports/tables/*.csv`)

| File | Rows |
|---|---|
| `crsp_dev_validation.csv` | split x model x threshold rule: Sharpe, s.e., return, vol, drawdown, trades, costs, turnover |
| `crsp_test_exploratory.csv` | exploratory test analyses S1-S6 (one row per variant) |
| `crsp_test_hedge_quality.csv` | model vs ROLL250: share of pair-windows with lower hedged variance, median ratio, t |
| `crsp_test_mle_process_noise.json` | quantiles of the MLE noise ratio, share above 1e6 |
| `crsp_test_pairs_summary.csv` | test pair-windows: share passing Engle-Granger, share with a break alarm, medians |
| `synthetic_tracking_trading.csv` | process x model: tracking RMSE, hedged variance, gross/net Sharpe, trades |
| `synthetic_break_detection.csv` | scenario x monitor: false alarms, detection within 126 days, median delay |
| `synthetic_post_break.csv` | scenario x model: trades before/after the break, P&L after |
| `crsp_test_first_vs_corrected_hypotheses.csv` | H1-H3: models, difference and Holm p in the first look and in the corrected run (+ CI, supported) |
| `crsp_test_first_vs_corrected_families.csv` | family: frozen configuration, test Sharpe and costs in the first look and in the corrected run |
| `crsp_test_second_vs_corrected_hypotheses.csv` | H1-H3: models, difference, CI, p and Holm p in the second look (dollar volume from adjusted close x adjusted volume) and in the corrected run (+ supported) |
| `crsp_test_second_vs_corrected_families.csv` | family: frozen configuration, test Sharpe, costs and trades in the second look and in the corrected run |
| `case_studies_walk_forward.csv` | named pair x family: net and gross Sharpe, return, trades, drawdown |
| `case_cat_basket_hedges.csv` | hedge (unhedged, ETF, single static/Kalman, basket static/rolling/Kalman): median next-day hedged variance relative to CAT/DE static, share of windows better, t of the log ratio, median daily volatility |
| `case_cat_basket_common_trend.csv` | ticker: loading on the shared trend, AR(1) coefficient, half-life, deviation s.d., latest deviation z |

## Web payloads (`web/data/`)

`overview.json` (study results, findings, and `amendment`: the correction notes for Amendments 2 and 3 with the first
look's hypotheses),
`pairs/index.json` (the basket row has `kind: "basket"`), `pairs/<Y>_<X>.json` (case payloads; `CAT_BASKET.json`
holds the basket analysis; long numeric
series are stored as `{"enc": "i16b64", "scale", "offset", "log", "data"}`: little-endian int16 in base64,
value = offset + q/scale, or 10^(q/scale) when `log`, q = -32768 = missing), `downloads/` (copies of `exports/`).
