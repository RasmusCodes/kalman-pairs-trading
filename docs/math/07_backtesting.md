# 07 Backtesting and inference

## A residual is not a P&L

At entry the backtester buys or sells *shares*: for a short-spread signal with hedge ratio $\beta$ and gross budget $G$,
$D_A = G/(1+|\beta|)$ dollars of A short and $\beta D_A$ of B long, converted to share counts at the signal-day close.
From then on the P&L is the mark-to-market of those shares,

$$\text{P\&L}_t = n_A\,(P^A_t - P^A_{entry}) + n_B\,(P^B_t - P^B_{entry}),$$

not the change of any model's spread. The two differ for three reasons: the Kalman spread re-centres itself every day
(the model's residual can "converge" while the shares lose), dollar exposures drift as prices move, and log-price
spreads are only first-order dollar returns. The hedge stays frozen unless re-hedging is switched on (with its own
costs).

## Event timing

Each day has an OPEN and a CLOSE phase. Signals are formed from data up to the close of day $t$; orders are stamped
for execution at $t+1$ open (default), $t+1$ close, or - only to measure the illusion - the same close. Filling at
the price that produced the signal lets the backtest trade on bid-ask bounce and closing-print noise: on the CRSP test
split it added +0.05 to +0.2 of Sharpe.

## Costs

Per fill of $D$ dollars:

| Component | Model |
|---|---|
| half-spread | $D\,h_t$, $h_t$ = trailing 21-day median of (ask - bid)/(ask + bid) from CRSP closing quotes, known at $t$ |
| slippage | $D \times 1$ bp |
| impact | $D \times 0.5\,\sigma_t\sqrt{D/\text{ADV}_t}$ (square-root law, $\sigma$ = 63-day daily vol, ADV = 21-day dollar volume) |
| commission | $\max(\$1,\ \$0.005 \times \text{shares})$ |
| borrow | $0.25\%/252$ of the short market value per day |

Half-spreads fall from about 60 bp (1993) to 1-3 bp (after decimalisation); costs at the base level took 66-78 bp of
equity a year from the active test strategies.

## Limits and exits

Gross budget 10% of equity per pair, at most 20 pairs, gross leverage at most 2, at most 10% of equity net in one
stock; rejected entries are counted by reason. Exits: z back inside +-0.5, stop at |z| = 4, 60-day time stop, optional
max-loss and break-alarm exits, forced exit at the end of the trading window, and exit when a leg stops trading (the
total-return index includes CRSP's delisting return, so a delisting is booked at what holders received).

## Walk-forward without look-ahead

Formation 504 days -> trading 126 days, rolling by 126. Pair selection (correlation of daily returns, same FF48
industry, S&P 500 member on the formation date), OLS fits, maximum likelihood and the frozen threshold rules all use
formation data; filters then run forward day by day. Development 1995-2004 for design, validation 2005-2012 to choose
one configuration per family, test 2013-2024 run once (holdout ledger). Tests check that changing prices after day
$t$ never changes a signal at or before $t$, and that every dollar of cash flow is attributed to trade P&L, costs or
borrow.

## Inference

- Sharpe ratio $SR = \bar r/s \times \sqrt{252}$ with Mertens' standard error
  $\sqrt{(1 - \gamma_3 SR_d + \tfrac{\gamma_4 - 1}4 SR_d^2)/T}\times\sqrt{252}$.
- **Sharpe difference** of two strategies on the same days: stationary bootstrap (Politis & Romano 1994; mean block
  10 days, 2,000 resamples) of the paired daily returns, centred, two-sided. Pairing matters: strategies on the same
  pairs are correlated (0.35-0.78 here), which narrows the interval.
- Family-wise error over H1-H3 with Holm's step-down adjustment; Benjamini-Hochberg is available for larger families.
- Diebold-Mariano with Newey-West variance for forecast comparisons; deflated Sharpe ratio for the best of many
  configurations.
- Power, stated before the test: with 12 years and correlations of 0.4-0.8, only Sharpe differences of roughly
  0.3-0.6 are detectable. The observed H1 difference (-0.36) sits at the edge of that range, with the wrong sign.
