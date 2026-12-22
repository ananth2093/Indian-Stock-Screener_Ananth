# India Stock Screener

A Streamlit screener for the Nifty 50 and Nifty 500. It combines
sector-relative fundamentals with daily snapshot archives, forward-return
evaluation, and a monthly Nifty 500 price-factor backtest.

> **Educational only — not investment advice.** Scores and historical results
> are imperfect research tools, not forecasts or recommendations.

## Screenshot

<!-- Screenshot placeholder: add the Nifty 50 / Nifty 500 screener here. -->

## Features and scores

The screener uses current index constituents and compares companies within
their GICS-style sectors. Robust percentile scoring winsorises outliers and
uses median/MAD scaling. A missing-factor penalty reduces scores when inputs
are unavailable.

- **Valuation subscore:** FCF Yield%, EV/EBITDA, and forward P/E (or trailing
  P/E when needed), using whichever data is available.
- **Quality Score:** profitability and financial-health inputs such as ROIC
  (or ROE for Financials), interest coverage, margins, Piotroski F, and Sloan
  Ratio.
- **Score and Rank:** sector-weighted Valuation, Quality, PEG, and Earn Traj.
- **CS Score:** cross-sectional score from valuation, Quality, PEG, and Earn
  Traj.
- **Conviction Score:** incorporates input completeness, signal agreement, and
  accounting-risk flags.
- **Overall Score:** mean of `Score`, `CS Score`, and `Conviction Score`.
- `Momentum Score` remains visible for context but has 0% weight in the
  weighted score.

The India scoring formula was rolled out on **2026-12-21**. Momentum was
removed from the weighted score (while remaining an informational column)
following a 15-year price-factor study with near-zero information coefficient
(IC ≈ 0). That evidence is from the U.S. study; the monthly India backtest is
provided to measure the India universe separately as data accumulates.

| Sector | Valuation | Quality | PEG | Earn Traj | Momentum |
|---|---:|---:|---:|---:|---:|
| Information Technology | 24% | 29% | 29% | 18% | 0% |
| Consumer Discretionary | 25% | 25% | 28% | 22% | 0% |
| Communication Services | 26% | 27% | 26% | 21% | 0% |
| Health Care | 28% | 35% | 20% | 17% | 0% |
| Industrials | 28% | 33% | 20% | 19% | 0% |
| Consumer Staples | 33% | 37% | 12% | 18% | 0% |
| Financials | 33% | 28% | 20% | 19% | 0% |
| Energy | 40% | 24% | 16% | 20% | 0% |
| Materials | 37% | 27% | 16% | 20% | 0% |
| Real Estate | 39% | 22% | 12% | 27% | 0% |
| Utilities | 44% | 32% | 6% | 18% | 0% |
| Default | 29% | 29% | 24% | 18% | 0% |

The formula and weights are defined in
[`screener_app_legacy.py`](screener_app_legacy.py). Historical archive rows
from before the formula change are retained as recorded; they are not
re-scored, so compare scores with the formula date in mind.

## Data and automation

- **Universes:** Nifty 50 and Nifty 500 constituent tables, with a fallback
  list if the online tables are unavailable.
- **Fundamentals:** Yahoo Finance via yfinance (`.NS` symbols), supplemented by
  Google Finance where available.
- **Prices:** Yahoo Finance daily closes. The backtest prefers `^CRSLDX`
  (Nifty 500) as its benchmark when data is available and falls back to
  `^NSEI` (Nifty 50).
- **Daily snapshots:** weekdays at 11:00 UTC (16:30 IST), plus manual
  `workflow_dispatch` in
  [`.github/workflows/update_data.yml`](.github/workflows/update_data.yml).
- **Monthly factor backtest:** 13:00 UTC on the first day of the month in
  [`.github/workflows/backtest_price_factors.yml`](.github/workflows/backtest_price_factors.yml).

The update job restores the archive from Actions cache and the `data` branch,
choosing the copy with more rows. After a successful build it saves the cache
and backs up the prediction archive and price history to the durable `data`
branch. The backup is refused if it would shrink either file. Avoid editing
that automated branch by hand.

## Evaluation notes

`evaluate_predictions.py` measures forward-return correlations and
cross-sectional-neutral metrics for multiple horizons. Early archives may not
contain enough independent dates for longer-horizon statistics or ML models;
the reports can skip such results. IC and backtest estimates are sensitive to
sample size, data quality, market regime, and evaluation choices.

The monthly price-factor workflow uses the **current** Nifty 500 constituents
and therefore has survivorship bias. It is a research report, not a
point-in-time reconstruction of historical index membership. Past performance
does not guarantee future results.

## Run locally

Python 3.12 is used in CI.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python update_data.py
streamlit run app.py
```

Data updates require network access to constituent pages, Yahoo Finance, and
Google Finance. No credentials are needed for the public data sources.

Run the network-free test suite with:

```bash
python -m pytest -q
```
