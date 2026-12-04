# Pre-registration: Kalman versus static and rolling hedge ratios (CRSP, 1995-2024)

Written on 2026-11-28, before any backtest of the CRSP study was run. The validation stage writes
`configs/frozen_test_config.json` (with the SHA-256 of this file); the test stage refuses to run without it and
appends every run to `results/crsp/holdout_ledger.json`. The test period is meant to be evaluated once.

## Question

Do dynamically estimated (Kalman-filter) hedge ratios produce better out-of-sample pairs-trading results than a
static regression or a rolling regression, after realistic trading costs?

## Data and universe (point in time)

- CRSP daily stock file: S&P 500 members on the formation date (CRSP membership history), Fama-French 48 industries
  from CRSP SIC codes as of the formation date: Chips (36), Computers (35), Lab equipment (37), Business services
  incl. software (34), Machinery (21), Electrical equipment (22), Aircraft (24), Transportation (40).
- Prices: total-return index (dividends and delisting returns included). A leg that stops trading is closed at its
  last value, including the CRSP delisting return.
- Candidate pairs: two members of the same FF48 industry, different issuers (PERMCO), both with closing prices on at
  least 95% of formation days and a price of at least $5 at the end of formation.

## Design

- Formation window: 504 trading days. Trading window: the next 126 trading days. Windows roll forward by 126 days.
- Pair selection (identical for every strategy): the 20 candidate pairs with the highest correlation of daily log
  returns in the formation window, each stock in at most two pairs. The leg with the larger market capitalisation
  at the end of formation is y (dependent), the other x.
- Splits by the first day of the trading window: development 1995-2004, validation 2005-2012, test 2013-2024.
- All parameters (OLS fits, maximum-likelihood estimates, process-noise settings, thresholds) are estimated on the
  formation window or chosen on the validation split. Signals at day t use data up to the close of day t.
- Execution: signal at the close, fill at the NEXT OPEN. Costs: half-spread from CRSP closing quotes (trailing
  21-day median, known at t), 1 bp slippage, square-root impact 0.5 x daily vol x sqrt(order / 21-day ADV),
  $0.005 per share commission (minimum $1), short borrow 0.25% a year on the short leg (S&P 500 members assumed
  borrowable: an assumption, there is no locate data).
- Portfolio: $10M, 10% of equity gross per pair, at most 20 open pairs, gross leverage at most 2, at most 10% of
  equity net in any one stock. Positions keep their entry share counts (hedge frozen at entry).
- Trading rule: enter at |z| >= entry, exit when z crosses back inside +/-0.5, stop at |z| >= 4, time stop 60 days,
  forced exit at the end of the trading window.

## Strategy families and candidate configurations

| Family | Candidates |
|---|---|
| Static OLS | STATIC |
| Engle-Granger | EG = STATIC traded only when the formation Engle-Granger p-value < 0.05 |
| Rolling OLS | ROLL60, ROLL120, ROLL250 (one-step-ahead residual, window ending t-1) |
| Kalman hedge ratio | KF-MLE (q_alpha, q_beta, h by maximum likelihood), KF-d with delta = q/h in {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1}, CHAN-d1e-4 (uncentred, Chan's structure, Ve = formation residual variance) |
| Kalman spread (partial cointegration) | KF-SPREAD (random-walk hedge ratio + random-walk level + AR(1) spread, all by MLE; signal = filtered AR(1) part) |

Each candidate runs with three threshold rules: fixed (entry 2.0), volatility-adjusted (entry and stop scaled by
max(1, EWMA s.d. of z / formation s.d. of z)), adaptive cost-aware (entry raised until the move back to the exit
level pays twice the estimated round-trip cost).

Validation rule (frozen now): within each family, the configuration (candidate x threshold rule) with the highest
net Sharpe ratio on the validation split is carried to the test. Ties: the simpler configuration (fixed rule,
smaller delta, shorter window).

## Hypotheses (test split, net of costs, daily portfolio returns)

| | Comparison | Expectation from prior internal evidence |
|---|---|---|
| H1 | Sharpe(Kalman hedge*) differs from Sharpe(Rolling OLS*) | no difference |
| H2 | Sharpe(Kalman hedge*) differs from Sharpe(Static OLS*) | no difference |
| H3 | Sharpe(Kalman spread*) differs from Sharpe(Rolling OLS*) | no difference |

Test: two-sided stationary bootstrap of the Sharpe-ratio difference on aligned daily returns (mean block 10 days,
2,000 resamples, seed 7). Family-wise error controlled with Holm at 5% across H1-H3. A result counts as support for a
Kalman advantage only if it is positive and survives Holm.

Power (stated in advance): over 12 test years, with a correlation of 0.4-0.8 between two strategies trading the
same pairs, the standard error of a Sharpe difference is about 0.15-0.30, so only differences of roughly 0.3-0.6
or larger are detectable.

## Secondary analyses (descriptive, no multiplicity control, labelled exploratory)

- S1 Gross vs net: the same comparisons without costs; cost multiplier at which each strategy breaks even.
- S2 Process-noise sensitivity: test-split Sharpe for every delta and for MLE.
- S3 Break alarms: the Kalman hedge* with an exit when a two-sided Page CUSUM on the standardised innovations of the
  formation Ornstein-Uhlenbeck model fires (h set for an in-control run length of ~250 days); no new entries in that
  window afterwards.
- S4 Hedge quality: variance of one-step hedged returns dy_t - beta_{t-1} dx_t and mean squared one-step prediction
  error of y_t, Kalman vs rolling vs static, Diebold-Mariano per pair-window.
- S5 Engle-Granger filter: EG vs STATIC.
- S6 Execution timing: fills at the signal's own close vs the next open (size of the look-ahead illusion).
- S7 Where maximum likelihood puts the process noise relative to the validated delta.

## Amendment 1 (2026-11-28, before any test-split backtest)

The first validation run (archived in `results/crsp/archive_v1_vol_bug/`) showed that the volatility-adjusted
rule did not do what its name says. It scaled thresholds by an EWMA of z^2. For the static, Engle-Granger and
rolling models z is the LEVEL of the spread in standard deviations, so z^2 rises precisely when a deviation opens
and the "volatility" multiplier acted as a filter against the very trades it was meant to scale (STATIC: 558 ->
108 trades in development). The rule now uses the EWMA of squared daily CHANGES of z relative to their formation
mean square, i.e. the current volatility of the spread. Everything else is unchanged. Disclosure: the flaw was
noticed after seeing development and validation results (two families had selected the flawed rule); the test
split had not been run. The validation stage is re-run with the corrected rule and re-frozen; the archived first
freeze is not used.

## Amendment 2 (2026-12-03, after the test split had been evaluated once)

Two implementation errors were found while writing the WRDS download script (`scripts/pull_crsp_wrds.py`), which
rebuilds the input panels independently and was checked cell by cell against the panels used here.

1. **Split-adjusted prices were used as raw prices.** The input panel's close is |PRC| / CFACPR. The study used it in
   two places that need the traded price: the $5 minimum-price filter for pair candidates and per-share commissions.
   Adjusted prices embed splits that happen later, so stocks that went on to split heavily looked cheap in earlier
   years and were dropped from the candidates - a look-ahead in selection (about 5 of ~135 eligible stocks per
   development period, 2.7 per validation period, 0.6 per test period). Commissions were overstated where later
   splits occurred (raw / adjusted price: median 1, 90th percentile 6, 99th percentile 40).
2. **Delisting returns.** The source panel booked CRSP's *monthly* delisting return (measured from the last month-end
   price) on the day after the last trade, which counts the month-to-date return twice. The rebuilt panel uses CRSP's
   *daily* delisting return (133 of 2.09 million daily returns change).

Neither error depends on any result. Design, hypotheses, candidate configurations, rules and tests are unchanged.
The panels are rebuilt with the repository's own pipeline (same CRSP vintage; same 370 securities, industries,
membership and quotes), and signals, validation (configurations re-frozen) and the test are re-run. This is a
**second look** at the 2013-2024 test split, recorded in the holdout ledger: a corrected run, not a fresh holdout.
The original results are archived (`results/crsp/archive_v2_adjusted_prices/`) and reported next to the corrected
ones.

## What would change the conclusion

A positive, Holm-significant H1 or H3 would support Kalman hedges for this universe and cost level; a null result
means the data cannot distinguish them at the stated power; a significant negative result means the Kalman
variant is worse. Case studies on hand-picked pairs (Yahoo data to 2026) and synthetic experiments are reported
separately and are not evidence for or against H1-H3.
