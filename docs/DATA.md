# Data

| Source | Use | Licence | In the repository |
|---|---|---|---|
| CRSP via WRDS | the pre-registered study (1990-2024) | WRDS/CRSP subscription | no (derived results only) |
| Yahoo Finance chart API | the 24 named case-study pairs and the CAT basket (2005-01-03 to 2026-11-27) | personal research use | no (derived analytics only) |
| Synthetic generators | known-truth experiments, tests, the terminal's live lab | generated | reproducible from seeds |

## CRSP: download and panels

`scripts/pull_crsp_wrds.py` (module `kpt.data.wrds`) downloads the inputs with your own WRDS account and writes the
daily panels; `kpt.data.crsp.build_study_panel` (`scripts/run_crsp_study.py build`) reads them from
`data/panels_crsp/` (or `KPT_CRSP_DIR`) and writes `data/processed/crsp_study.npz`.

```bash
python scripts/pull_crsp_wrds.py check                                   # every query with LIMIT 0
python scripts/pull_crsp_wrds.py pull --start 1990-01-01 --end 2024-12-31  # S&P 500 ever-members -> data/raw/wrds
python scripts/pull_crsp_wrds.py build                                   # -> data/panels_crsp
python scripts/pull_crsp_wrds.py verify --ref <another panel directory>  # cell-by-cell comparison
```

**Access.** WRDS PostgreSQL (`wrds-pgdata.wharton.upenn.edu`, port 9737, database `wrds`) through psycopg2 with SSL.
The username comes from `WRDS_USERNAME` or the WRDS line of the libpq password file (`%APPDATA%\postgresql\pgpass.conf`
on Windows, `~/.pgpass` elsewhere). libpq reads the password itself; the code never reads, prints or stores it.

**Queries** (run as `COPY ... TO STDOUT`; one parquet file per table and per year of the daily file, and a
`manifest.json` with rows, query, UTC time and SHA-256 for each):

| Raw file | Columns | Table |
|---|---|---|
| `dsp500list` | permno, start, ending | `crsp.dsp500list` (defines the S&P 500 ever-members) |
| `dsenames` | permno, permco, namedt, nameendt, shrcd, exchcd, siccd, ticker, comnam | `crsp.dsenames` |
| `dsedelist` | permno, dlstdt, dlret, dlstcd | `crsp.dsedelist` (daily delisting returns) |
| `dsf_YYYY` | permno, date, prc, ret, vol, shrout, openprc, bid, ask, cfacpr, cfacshr | `crsp.dsf` |

**Panels** (index = trading date, columns = PERMNO as text):

| File | Field | Use |
|---|---|---|
| `panel_prc` | \|PRC\| | the traded price: the $5 filter and per-share commissions |
| `panel_close` | \|PRC\| / CFACPR | split-adjusted; only same-day ratios |
| `panel_open`, `panel_bid`, `panel_ask` | \|OPENPRC\|, BID, ASK, each / CFACPR | adjusted open, half-spreads |
| `panel_dvol` | \|PRC\| x VOL | traded dollar volume: the 21-day ADV of the impact cost and the cost-aware entry threshold |
| `panel_volume` | VOL x CFACSHR | split-adjusted shares (kept for `verify`; not used for dollar volume) |
| `panel_mcap` | \|PRC\| x SHROUT / 1000 | market capitalisation ($M), pair orientation |
| `panel_tr` | total return | RET (CRSP's codes below -100% become missing) compounded with the daily delisting return |
| `panel_member` | S&P 500 member that day | `dsp500list` spells |
| `monthly.parquet` | permno x month-end: SIC -> FF48, permco, ticker, comnam, member | point-in-time names; Ken French's `Siccodes48` |

**Delisting returns.** Each `dsedelist` return is compounded into the return of the first trading day after the
security's last row in `dsf` (or of the first trading day on or after the delisting date, if later). Performance
delistings (codes 500, 520-584) without a return get -30% (NYSE/AMEX) or -55% (Nasdaq), following Shumway (1997).

**Why raw prices matter (Amendment 2).** CFACPR is the cumulative factor of all later splits, so an adjusted price is
known only in hindsight. The first study panel used the adjusted price as if it had traded: the $5 filter then
dropped stocks that would later split heavily (about 5 per development period, up to 15), admitted a few that only
looked dearer because of a later reverse split, and per-share commissions were overstated before splits. The same first panel booked CRSP's *monthly* delisting return on the delisting day.
Both are fixed in these panels; see [PREREGISTRATION.md](PREREGISTRATION.md) for the second look at the test split.

**Dollar volume (correction, 5 December 2026).** The study panel computed dollar volume as `panel_close` x
`panel_volume` = |PRC| x VOL x CFACSHR / CFACPR, although this page specified |PRC| x VOL. The two agree only where
CRSP's price and share factors agree. Spin-offs and similar distributions change CFACPR but not CFACSHR, so before
such an event the product understated traded dollar volume. On the study's member-days it was too low on 17.8% of
days and never too high; where it differed, the median was 0.68 of the traded value. The panels now include
`panel_dvol` = |PRC| x VOL, `build_study_panel` builds ADV from it and refuses to run without it, and a unit test
covers the spin-off case. Only ADV changes. Every other array of `crsp_study.npz` and every other panel is identical
cell by cell, and `panel_dvol` matches statarb's corrected `panel_dvol` exactly (2.09 million values, the same missing
cells). The study was re-validated and the test split evaluated a third time on 6 December 2026 (Amendment 3); the
effect on the results is in
[REPORT.md, section 11](../reports/REPORT.md#11-the-dollar-volume-correction-amendment-3).

**Verification (3 December 2026).** Two WRDS samples (AAPL around its February 2005 split; AAPL and Sun Microsystems
around Sun's January 2010 delisting) built by this code matched the earlier panels exactly in close, open, bid, ask,
volume, market capitalisation and membership; total returns differed only on Sun's delisting day, where the earlier
pipeline had booked the monthly delisting return (daily DLRET 0.105%, monthly 1.387%). The study's 370-security
panels were rebuilt from yearly `dsf` files of an earlier pull of the same CRSP vintage plus freshly pulled
`dsp500list`, `dsenames` and `dsedelist` (`build --dsf-dir`); they match the earlier panels in FF48 industries,
membership and half-spreads, and 133 daily returns (delisting days) differ.

**Study panel build rules.** The total-return index cumulates daily returns (NaN on days without a return); adjusted
open = index x OPENPRC / PRC (same day); half-spread = trailing 21-day median of (ask - bid)/(ask + bid), valid when
bid > 0, ask > bid and the ratio is below 0.2; dollar volume = |PRC| x VOL (`panel_dvol`), ADV = its trailing 21-day
mean (at least 5 days); FF48 industries from point-in-time SIC codes, applied from each month-end onward. The panel covers 8,817 days x 370 securities (ever S&P 500 members in the
target industries). Median half-spreads: 62 bp (1993), 25 bp (2002), 3 bp (2005), 1 bp (2024).

## Yahoo daily bars

`python scripts/fetch_yahoo.py` downloads every ticker in `src/kpt/configs/pairs.yaml` to `data/raw/yahoo/` (with
dividend and split events), with a manifest (URL, parameters, UTC retrieval time, SHA-256, bytes).

- `adjclose` is split- and dividend-adjusted; adjusted open = open x adjclose / close (same day).
- `close` and `volume` are split-adjusted too, so `close` is not the price that traded before a later split.
  `rawclose` = close x the product of numerator/denominator of the splits dated after that day, rebuilt from the split
  events in the same file. Checked against known closes (NVDA 7 June 2024 $1,208.88; AAPL 28 August 2020 $499.23;
  AAPL 6 June 2014 $645.57) and across all 43 split events. Per-share commissions use `rawclose`; dollar volume is
  close x volume (both adjusted).
- A bar for a session that had not closed at retrieval time is dropped. Large single-day moves were checked against
  known events (URI 2007, NVDA 2008, AMD 2016, LITE 2018).

## Provenance in the outputs

Every exported experiment carries `data.dataset_digest` (SHA-256 of `crsp_study.npz`, or the digest of the Yahoo
manifest), the package and model versions, and the pre-registration hash for the CRSP test.
