# Data

| Source | Use | Licence | In the repository |
|---|---|---|---|
| CRSP via WRDS | the pre-registered study (1990-2024) | WRDS/CRSP subscription | no (derived results only) |
| Yahoo Finance chart API | the 24 named case-study pairs (2005-01-03 to 2026-11-27) | personal research use | no (derived analytics only) |
| Synthetic generators | known-truth experiments, tests, the terminal's live lab | generated | reproducible from seeds |

## CRSP panels

`kpt.data.crsp.build_study_panel` reads a directory of daily panels (index = trading date, columns = PERMNO as
strings; set `KPT_CRSP_DIR`) and writes `data/processed/crsp_study.npz`:

| File | Field | WRDS source |
|---|---|---|
| `panel_close.parquet` | abs(PRC) | `crsp.dsf.prc` |
| `panel_open.parquet` | OPENPRC | `crsp.dsf.openprc` |
| `panel_bid.parquet`, `panel_ask.parquet` | closing BID / ASK | `crsp.dsf.bid`, `crsp.dsf.ask` |
| `panel_volume.parquet` | VOL | `crsp.dsf.vol` |
| `panel_tr.parquet` | total return incl. the delisting return on the day after the last trade | `crsp.dsf.ret` + `crsp.dsedelist.dlret` |
| `panel_member.parquet` | S&P 500 member on the day | `crsp.dsp500list` (start, ending) |
| `panel_mcap.parquet` | abs(PRC) x SHROUT / 1000 | `crsp.dsf` |
| `monthly.parquet` | permno, date, siccd -> FF48, member, permco, ticker, comnam | `crsp.msf`, `crsp.msenames` |

Example query for the daily file (psycopg2 with a libpq password file; restrict to the S&P 500 ever-members):

```sql
SELECT a.permno, a.date, a.prc, a.openprc, a.bid, a.ask, a.vol, a.ret, a.shrout
FROM crsp.dsf a
WHERE a.permno IN (SELECT DISTINCT permno FROM crsp.dsp500list) AND a.date BETWEEN '1990-01-01' AND '2024-12-31';
```

Build rules used for the study panel: the total-return index cumulates daily returns (NaN on days without a return);
adjusted open = index x OPENPRC / PRC (same day); half-spread = trailing 21-day median of (ask - bid)/(ask + bid),
valid when bid > 0, ask > bid and the ratio is below 0.2; dollar volume = |PRC| x VOL; FF48 industries from point-in-time
SIC codes, applied from each month-end onward. The panel used here covers 8,817 days x 370 securities (ever S&P 500
members in the target industries). Median half-spreads: 62 bp (1993), 25 bp (2002), 3 bp (2005), 1 bp (2024).

## Yahoo daily bars

`python scripts/fetch_yahoo.py` downloads every ticker in `src/kpt/configs/pairs.yaml` to `data/raw/yahoo/`, with a
manifest (URL, parameters, UTC retrieval time, SHA-256, bytes). Adjusted open = open x adjclose / close. A bar for a
session that had not closed at retrieval time is dropped. Large single-day moves were checked against known events
(URI 2007, NVDA 2008, AMD 2016, LITE 2018).

## Provenance in the outputs

Every exported experiment carries `data.dataset_digest` (SHA-256 of `crsp_study.npz`, or the digest of the Yahoo
manifest), the package and model versions, and the pre-registration hash for the CRSP test.
