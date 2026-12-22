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
- **Score and Rank:** sector-weighted Valuation, Quality, PEG, Earn Traj, and
  Momentum.
- **CS Score:** cross-sectional score from valuation, Quality, PEG, Earn
  Traj, and Momentum.
- **Conviction Score:** incorporates completeness and signal agreement across
  the scored factors, plus accounting-risk flags.
- **Overall Score:** mean of `Score`, `CS Score`, and `Conviction Score`.
- `Momentum Score` contributes to the India scoring formula with
  sector-specific weights.

On **2026-12-21**, India restored a positive Momentum weight based on its own
15-year Nifty 500 backtest: Momentum Score had an information coefficient (IC)
of **0.026** with **t=2.5** at 1 month, and **0.050** at 3 months. The result
is subject to survivorship bias because the backtest uses current Nifty 500
constituents and may omit companies removed from the index or delisted.

The India/US formula difference is deliberate and evidence-based as of
**2026-12-21**: India weights Momentum using the India-specific signal above,
while the U.S. screener keeps Momentum at 0% after its 15-year backtest found
near-zero IC (0.002).

| Sector | Valuation | Quality | PEG | Earn Traj | Momentum |
|---|---:|---:|---:|---:|---:|
| Information Technology | 20% | 25% | 25% | 15% | 15% |
| Consumer Discretionary | 20% | 20% | 22% | 18% | 20% |
| Communication Services | 22% | 23% | 22% | 18% | 15% |
| Health Care | 25% | 30% | 18% | 15% | 12% |
| Industrials | 25% | 28% | 18% | 17% | 12% |
| Consumer Staples | 28% | 32% | 10% | 15% | 15% |
| Financials | 30% | 25% | 18% | 17% | 10% |
| Energy | 30% | 18% | 12% | 15% | 25% |
| Materials | 28% | 20% | 12% | 15% | 25% |
| Real Estate | 30% | 18% | 10% | 22% | 20% |
| Utilities | 38% | 27% | 5% | 15% | 15% |
| Default | 25% | 25% | 20% | 15% | 15% |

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
