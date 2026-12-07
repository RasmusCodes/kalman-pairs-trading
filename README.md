# Kalman Pairs Trading Machine

A statistical-arbitrage laboratory built around one question: **can dynamically estimated (Kalman-filter) hedge ratios
find more attractive relative-value trades than static or rolling regression - out of sample, after realistic costs?**

Everything that matters is implemented from scratch with NumPy/SciPy and checked against trusted libraries: the
Kalman filter, RTS smoother, likelihood, maximum likelihood, EM, steady-state analysis, time-varying and multivariate
regression, a partial-cointegration spread model, ADF/Engle-Granger with MacKinnon p-values, Ornstein-Uhlenbeck
convergence probabilities, CUSUM / Page / sup-F / PELT break tests, and an event-driven backtester with delays,
spreads, impact, commission and short borrow. A pre-registered walk-forward study on survivorship-free CRSP data
answers the question; synthetic experiments with known truth explain the answer.

**Live terminal:** [rasmuscodes.github.io/projects/kalman-pairs](https://rasmuscodes.github.io/projects/kalman-pairs/)
(full screen: [/apps/kalman-pairs/](https://rasmuscodes.github.io/apps/kalman-pairs/)) - a live Kalman lab with
process- and measurement-noise controls, 24 named pairs and a four-stock basket, the study's results and the
mathematics.

## The answer

**No - not in this test.** Kalman filters *estimate* hedge ratios better, but that does not turn into better
*trading*.

| Pre-registered test (CRSP, test split 2013-2024, net of costs) | Sharpe A | Sharpe B | A - B [95% CI] | Holm p | |
|---|---:|---:|---:|---:|---|
| H1 Kalman hedge (Chan's structure, delta 1e-4) vs rolling OLS (250 d) | 0.09 | 0.09 | +0.00 [-0.58, 0.61] | 1.00 | not supported |
| H2 Kalman hedge vs static OLS | 0.09 | -0.25 | +0.34 [-0.27, 0.94] | 0.85 | not supported |
| H3 Kalman spread (partial cointegration) vs rolling OLS | 0.01 | 0.09 | -0.08 [-0.66, 0.52] | 1.00 | not supported |

Configurations were chosen on 2005-2012 validation, frozen, and run on 2013-2024
([pre-registration](docs/PREREGISTRATION.md), [holdout ledger](results/crsp/holdout_ledger.json)). **The test split
has been evaluated three times.** After the first look, a WRDS rebuild of the data showed that split-adjusted prices
had been used for the $5 price filter (a look-ahead) and for per-share commissions, and that monthly delisting returns
had been booked on a daily panel. Both were fixed, validation was re-run and re-frozen, and the test was evaluated
again ([Amendment 2](docs/PREREGISTRATION.md#amendment-2-2026-12-03-after-the-test-split-had-been-evaluated-once)).
The first look reached the same verdict: H1 -0.36 (Holm p 0.55), H2 -0.03, H3 -0.07, with delta 1e-6 frozen for the
Kalman hedge. A smaller fix then led to the third evaluation:

**Amendment 3 (5 December 2026).** The impact cost's dollar volume had been the split-adjusted price times the
split-adjusted volume, which understates traded dollar volume before spin-offs. With |PRC| x VOL, validation froze the
same configurations and the third evaluation of the test split made the same trades; the five registered strategies'
test Sharpe ratios moved by less than 0.001 and the table above did not change. The validation winner's Sharpe rose
from 0.88 to 0.89. The exploratory backtests on the test years moved by at most 0.003, enough to take the MLE filter's
test Sharpe from -1.02 to -1.01
([report, section 11](reports/REPORT.md#11-the-dollar-volume-correction-amendment-3)).

| Research question | What the evidence says | Evidence |
|---|---|---|
| When does a Kalman hedge beat rolling OLS? | At **hedging**, consistently: next-day hedged-return variance 8% lower than 250-day rolling OLS in 80% of 480 test pair-windows (t = -13); on synthetic pairs with a drifting hedge ratio, tracking error 0.046 vs 0.326 for 120-day rolling OLS. Short rolling windows estimate the slope from too little variation. | test (exploratory), synthetic |
| Does it improve out-of-sample Sharpe? | No (table above). The validation winner (Sharpe 0.89) scored 0.09 on the test. | pre-registered test |
| How sensitive is it to process noise? | Extremely: test net Sharpe from -0.30 to +0.75 across delta = 1e-6...1e-1, and **maximum likelihood is the worst setting** (-1.01 net, 2,064 trades): it puts the process noise at a median q/h of 56 (28% of fits run off above 1e6) because a random-walk intercept that absorbs the mean-reverting spread fits best - and leaves nothing to trade. | test (exploratory) |
| Can it detect structural breaks? | An adaptive filter tends to **follow** a broken relationship: when cointegration dies, a Page CUSUM on the MLE filter's innovations catches 18% within 126 days at a matched 20% false-alarm rate, against 58% for the same monitor on a frozen formation spread. Textbook CUSUM rejects 96% of *stable* pairs (persistent spreads break its iid assumption). | synthetic, test |
| Does the improvement survive costs? | There is little to survive: test gross Sharpe 0.23 (Kalman hedge), 0.33 (rolling), -0.03 (static), 0.11 (Kalman spread); costs (10-77 bp a year) take 0.10-0.24 of Sharpe. Same-close fills would have added an illusory +0.02 to +0.32. | test (exploratory) |

**A basket hedge (analysis only).** Hedging Caterpillar with four peers (Deere, Cummins, Paccar, United Rentals)
through a Kalman filter cut next-day hedged-return variance to 0.67 of a static CAT/DE hedge in 93% of 40 walk-forward
windows, against 0.80 for the same basket with static weights and 0.95 for a Kalman CAT/DE hedge. A common-trend model
puts the stocks' deviations from their shared trend at half-lives of three to seven months. Better hedges again; not
traded ([report, section 6](reports/REPORT.md#6-a-multivariate-hedge-caterpillar-against-four-peers-analysis-only)).

Full write-up: [reports/REPORT.md](reports/REPORT.md).

## What is inside

| Package | From-scratch content | Checked against |
|---|---|---|
| `kpt.ssm` | linear Gaussian state space (time-varying matrices), Kalman filter (Joseph form, missing data, prediction-error likelihood), RTS smoother with lag-one covariances, MLE with parameter transforms and delta-method standard errors, concentrated likelihood, EM, Riccati steady state, fast unrolled filters for the pairs models, partial-cointegration and common-trend (multivariate) models | statsmodels (likelihood 5e-7, smoothed state 1e-9), pykalman (filter, smoother, full-matrix EM exactly) |
| `kpt.stats` | OLS (QR), Newey-West, O(n) rolling OLS, recursive least squares and recursive residuals, ADF / Engle-Granger with MacKinnon (1994/2010) tables, OU fit, closed-form and daily-monitored convergence probabilities, expected holding times, Ljung-Box / Jarque-Bera / ARCH-LM / PIT, CUSUM, CUSUM of squares, Page CUSUM, Andrews sup-F, PELT, binary segmentation, Sharpe tests, stationary bootstrap, Holm / BH, deflated Sharpe, Diebold-Mariano | statsmodels (identical ADF/EG statistics, p-values, lags), exact DP (PELT), Monte Carlo (OU), Andrews' table (sup-F) |
| `kpt.signals` | static OLS, Engle-Granger, rolling OLS, Kalman hedge (MLE / fixed signal-to-noise), Chan's textbook structure, Kalman spread; fixed, volatility-adjusted and cost-aware thresholds; "is this residual tradable?" analytics | causality tests (future data never changes past signals) |
| `kpt.backtest` | event-driven engine: signal stamps, next-open / next-close / same-close execution, half-spread, slippage, square-root impact, per-share commission, daily borrow, sizing, gross / per-name / pair-count limits, z-stop, time stop, max-loss, break-alarm exits, delistings | exact cash-flow accounting identities |
| `kpt.data` | WRDS download and panel build (traded prices, daily delisting returns, point-in-time FF48 industries), Yahoo bars with split-undone traded prices, seeded synthetic pairs, provenance manifests | cell-by-cell against an independent CRSP pipeline; known closing prices |
| `kpt.research` | pre-registered CRSP walk-forward study, synthetic experiments, case studies, a multivariate basket (CAT vs four peers) | |
| `kpt.export`, `kpt.api` | standard JSON/CSV experiment envelopes + quant-research-os run manifests; FastAPI service | |
| `web/` | the terminal (ES modules, Plotly, KaTeX); `kpt.js` ports the filter, OLS, synthetic generator and backtest | 36 parity checks vs Python to 1e-9 (`node web/test/run_node.mjs`) |

The mathematics, derived step by step: [docs/math](docs/math/README.md).

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; source .venv/bin/activate elsewhere
pip install -e ".[dev]"
pytest -q                                           # 62 tests, synthetic data only, ~3 minutes
kpt demo                                            # filter a synthetic pair with every model
kpt serve                                           # terminal + API on http://127.0.0.1:8820
```

Reproducing the studies (data are not in the repository, see [docs/DATA.md](docs/DATA.md)):

```bash
python scripts/fetch_yahoo.py                       # case-study bars (Yahoo, personal research use)
python scripts/pull_crsp_wrds.py check              # your WRDS account (WRDS_USERNAME or ~/.pgpass); LIMIT 0 queries
python scripts/pull_crsp_wrds.py pull               # CRSP tables -> data/raw/wrds (licensed; never committed)
python scripts/pull_crsp_wrds.py build              # -> data/panels_crsp (raw prices, daily delisting returns)
python scripts/run_crsp_study.py build              # study panel (reads data/panels_crsp, or KPT_CRSP_DIR)
python scripts/run_crsp_study.py signals            # pair selection + 14 models x 60 periods (~5 min, 4 workers)
python scripts/run_crsp_study.py validate           # dev + validation backtests -> configs/frozen_test_config.json
python scripts/run_crsp_study.py test               # the look at 2013-2024 (logged; another look needs --confirm)
python scripts/run_crsp_study.py explore            # secondary analyses S1-S7
python scripts/run_synthetic.py                     # SYN1-SYN4 (~2 min)
python scripts/run_cases.py                         # 24 named pairs + the CAT basket (~45 min: MLE in every window)
python scripts/export_results.py && python scripts/export_web.py && python scripts/make_figures.py && python scripts/make_report_tables.py
```

## Data, licences and what is (not) in the repository

- **CRSP** (WRDS licence): daily stock file, S&P 500 membership history, delisting returns, closing quotes,
  1990-2024, downloaded with your own WRDS account by `scripts/pull_crsp_wrds.py`. Raw data are never committed or
  published; the repository contains only derived results (strategy returns, statistics, tables).
- **Yahoo Finance** daily bars (personal research use) for the named pairs to 27 November 2026. Prices are not
  redistributed; the terminal shows hedge ratios, z-scores, spreads and backtest equity only.
- **Synthetic** data are generated from fixed seeds.

In the repository: all code, tests, docs, the pre-registration, the frozen configuration, the holdout ledger,
validation / test / exploratory tables, exported experiments (`exports/`), figures and the terminal with its derived
data (`web/data/`). Not in it: `data/` (raw and processed market data), per-period signal caches and per-pair case
files that would let prices be reconstructed.

## Integration with the wider research platform

- `project.json` - machine-readable project metadata (entry points, outputs, schemas, data provenance).
- `exports/` - one `kpt.experiment/1` envelope per experiment (timestamps, model versions, data digests,
  experiment ids), daily CSVs with a fixed header, and a quant-research-os run manifest (`qros.run-manifest/1`) per
  backtest; `exports/index.json` is the catalogue. Schemas: [docs/SCHEMAS.md](docs/SCHEMAS.md).
- `kpt serve` - HTTP API ([docs/API.md](docs/API.md)); the project runs without the central platform.

## Failures, fixes and limits (kept on purpose)

- **Conditioning.** With log prices near 4, `[1, x_t]` is almost collinear and a 1e6 "diffuse" prior loses
  precision in every implementation (statsmodels and pykalman included): early hedge ratios differed by up to 0.5.
  Centring the regressor fixes it ([docs/math/02](docs/math/02_kalman_filter.md)).
- **Textbook settings do not transfer.** Chan's delta = 1e-4, Ve = 1e-3 are in price units of his example; on log
  prices the filter never trades. Both are expressed relative to the formation residual variance.
- **Volatility rule (Amendment 1).** The first implementation scaled thresholds by an EWMA of z^2, which rises
  exactly when a deviation opens; it was fixed (EWMA of daily *changes* of z) after seeing development and
  validation results and before the test, documented in the pre-registration, and validation was re-frozen.
- **Break-exit bug.** The first exploratory run let pairs re-enter immediately after an alarm (4,459 trades); fixed
  before the reported S3 numbers.
- **Adjusted prices and monthly delisting returns (Amendment 2).** The first test evaluation used split-adjusted
  prices for the $5 filter (future split factors decided who was eligible: about 5 stocks per development period
  dropped) and for per-share commissions, and booked monthly delisting returns on the daily panel. Found by
  rebuilding the data from WRDS and comparing cell by cell; fixed, re-validated, re-frozen, test evaluated a second
  time. Both evaluations are reported and archived.
- **Dollar volume (Amendment 3).** The average daily dollar volume behind the impact cost and the cost-aware threshold
  was the split-adjusted close times the split-adjusted volume, which understates traded value before spin-offs (too
  low on 17.8% of the study's member-days). Fixed to |PRC| x VOL with a unit test; validation froze the same
  configurations and the test, evaluated a third time, made the same trades. The superseded run is archived.
- **Split-adjusted Yahoo prices.** Yahoo's "close" is split-adjusted, and it set the per-share commission in the
  case studies (60 times too high for NVDA before its 2007 split). The traded price is rebuilt from the split events
  in the same files and checked against known closes; the case studies were re-run.
- **Maximum likelihood is ill-posed for trading.** The likelihood of a random-walk-coefficient model is maximised by
  absorbing the spread's mean reversion into the intercept; 28% of fits ran off to numerically meaningless noise
  ratios (> 1e6). The estimator was left unbounded in the study (pre-registered) and the result is reported.
- **Detection monitors** have real false-alarm rates; textbook CUSUM and PELT are badly over-sized on persistent
  spreads; the break monitor does not see a relationship that *tightens* (e.g. after the Marvell-Lumentum
  agreement).
- Borrow fees and availability are assumptions (0.25% a year, all S&P 500 members borrowable); early-1990s CRSP
  closing quotes look wide; daily data only.
- The named pairs are hand-picked survivors: illustrations, not evidence. No live trading results exist.

## Repository layout

```
src/kpt/            ssm/ stats/ signals/ backtest/ data/ research/ export/ api/ cli.py configs/pairs.yaml
scripts/            fetch, CRSP study stages, synthetic, cases, exports, figures, parity vectors
tests/              61 pytest tests (library comparisons, known answers, causality, accounting, data rules, API, parity)
docs/               PREREGISTRATION.md, DATA.md, API.md, SCHEMAS.md, math/ (derivations)
reports/            REPORT.md + figures
results/            frozen configuration, holdout ledger, validation / test / exploratory / synthetic tables
exports/            standard experiment envelopes, daily CSVs, quant-research-os manifests
web/                the terminal (index.html, app.js, kpt.js, data/, test/)
```

MIT licence. Copyright (c) 2026 RasmusCodes.
