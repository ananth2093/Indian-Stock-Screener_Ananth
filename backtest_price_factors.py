"""Monthly price-factor backtest using today's Nifty 500 constituents.

The current universe creates survivorship bias, so absolute returns are likely
optimistic; factor-to-factor comparisons are more informative.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

START = "2011-01-01"
WINDOW = 252
TOP_N = 20
EVAL_DIR = Path(__file__).parent / "data" / "evaluation"
SNAPSHOT_PATH = Path(__file__).parent / "data" / "latest_screener_nifty500.parquet"
FACTORS = [
    "Momentum Score", "Skip Mo", "52W Prox", "vs MA200", "Rel Str Nifty",
    "52W Pos%", "Ret 1Mo%", "Ret 3Mo%", "Ret 6Mo%", "Low Vol",
]


def nifty500_constituents() -> pd.DataFrame:
    """Use the current Nifty 500 snapshot as the survivorship-biased universe."""
    if not SNAPSHOT_PATH.exists():
        raise FileNotFoundError(f"Current Nifty 500 snapshot not found: {SNAPSHOT_PATH}")
    frame = pd.read_parquet(SNAPSHOT_PATH)
    ticker_col = "YF Ticker" if "YF Ticker" in frame.columns else "Ticker"
    universe = frame[[ticker_col, "Sector"]].dropna().drop_duplicates(ticker_col)
    universe = universe.rename(columns={ticker_col: "Ticker"})
    universe["Ticker"] = universe["Ticker"].astype(str).str.upper()
    universe["Ticker"] = universe["Ticker"].map(
        lambda ticker: ticker if ticker.endswith(".NS") else f"{ticker}.NS"
    )
    return universe


def _extract_close(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        for level in range(raw.columns.nlevels):
            if "Close" in raw.columns.get_level_values(level):
                close = raw.xs("Close", axis=1, level=level)
                return close.to_frame() if isinstance(close, pd.Series) else close
        return pd.DataFrame()
    if "Close" not in raw.columns:
        return pd.DataFrame()
    close = raw["Close"]
    return close.to_frame() if isinstance(close, pd.Series) else close


def download_closes(tickers: list[str]) -> tuple[pd.DataFrame, str]:
    """Download daily closes, preferring the Nifty 500 benchmark with Nifty 50 fallback."""
    if not tickers:
        raise ValueError("No current Nifty 500 tickers were supplied.")
    for benchmark, label in (("^CRSLDX", "NIFTY500"), ("^NSEI", "NIFTY50")):
        try:
            raw = yf.download(
                tickers + [benchmark],
                start=START,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
                group_by="column",
            )
        except Exception:
            continue
        closes = _extract_close(raw)
        if benchmark not in closes.columns or not closes[benchmark].notna().any():
            continue
        index = pd.to_datetime(closes.index)
        if index.tz is not None:
            index = index.tz_localize(None)
        closes.index = index
        closes = closes.rename(columns={benchmark: "BENCHMARK"})
        closes = closes.dropna(how="all").sort_index()
        return closes, label
    raise RuntimeError("Yahoo Finance returned no ^CRSLDX or ^NSEI benchmark history.")


def factors_at(window: pd.DataFrame, benchmark_3mo: float) -> pd.DataFrame:
    """Apply the India screener's price-only formulas at a month-end."""
    price, high_52w, low_52w = window.iloc[-1], window.max(), window.min()
    monthly = window.resample("ME").last()
    returns = {}
    for months in (1, 3, 6):
        if len(monthly) > months:
            returns[months] = (price / monthly.iloc[-(months + 1)] - 1.0) * 100.0
        else:
            returns[months] = pd.Series(np.nan, index=window.columns)

    daily_returns = window.pct_change(fill_method=None).tail(90)
    volatility = (daily_returns.std() * np.sqrt(252) * 100.0).where(
        daily_returns.count() >= 15
    )
    skip_raw = returns[6] - returns[1]
    skip_month = (skip_raw / volatility.where(volatility > 0)).fillna(skip_raw) / 2.0
    factors = pd.DataFrame({
        "Skip Mo": skip_month.clip(-1, 1),
        "52W Prox": (1.0 + (price - high_52w) / high_52w / 0.30).clip(0, 1),
        "vs MA200": (
            (price - window.tail(200).mean())
            / window.tail(200).mean()
            / 0.30
        ).clip(-1, 1),
        "Rel Str Nifty": ((returns[3] - benchmark_3mo) / 20.0).clip(-1, 1),
    })
    weights = pd.Series({
        "Skip Mo": 0.40,
        "52W Prox": 0.25,
        "vs MA200": 0.20,
        "Rel Str Nifty": 0.15,
    })
    available = factors.notna()
    factors["Momentum Score"] = (
        (factors.fillna(0.0) * weights).sum(axis=1)
        / (available * weights).sum(axis=1)
    )
    factors["52W Pos%"] = (price - low_52w) / (high_52w - low_52w) * 100.0
    factors["Ret 1Mo%"], factors["Ret 3Mo%"], factors["Ret 6Mo%"] = (
        returns[1], returns[3], returns[6]
    )
    factors["Low Vol"] = -volatility
    return factors


def build_panel(
    closes: pd.DataFrame, sectors: pd.Series, benchmark_label: str
) -> pd.DataFrame:
    month_ends = closes.groupby(closes.index.to_period("M")).tail(1).index
    month_ends = [date for date in month_ends if closes.index.get_loc(date) >= WINDOW - 1]
    benchmark = closes["BENCHMARK"]
    stocks = closes.drop(columns="BENCHMARK")
    frames = []
    for position, date in enumerate(month_ends):
        end = closes.index.get_loc(date)
        window = stocks.iloc[end - WINDOW + 1 : end + 1]
        window = window.loc[:, window.count() >= WINDOW - 10]
        if window.empty:
            continue
        benchmark_monthly = benchmark.iloc[end - WINDOW + 1 : end + 1].resample("ME").last()
        benchmark_now = benchmark.iloc[end]
        if (
            len(benchmark_monthly) < 4
            or pd.isna(benchmark_now)
            or benchmark_now <= 0
            or pd.isna(benchmark_monthly.iloc[-4])
            or benchmark_monthly.iloc[-4] <= 0
        ):
            continue
        benchmark_3mo = (
            benchmark.iloc[end] / benchmark_monthly.iloc[-4] - 1.0
        ) * 100.0
        factors = factors_at(window, benchmark_3mo)
        current_prices = window.iloc[-1]

        for label, months in (("1m", 1), ("3m", 3)):
            if position + months < len(month_ends):
                forward_date = month_ends[position + months]
                factors[f"ret_{label}"] = stocks.loc[forward_date, factors.index] / current_prices - 1.0
                factors[f"nifty_{label}"] = (
                    benchmark.loc[forward_date] / benchmark.loc[date] - 1.0
                )
            else:
                factors[f"ret_{label}"] = np.nan
                factors[f"nifty_{label}"] = np.nan

        factors["date"] = date
        factors["Sector"] = sectors.reindex(factors.index).fillna("Unknown").values
        factors["benchmark_name"] = benchmark_label
        frames.append(factors.rename_axis("Ticker").reset_index())

    if not frames:
        return pd.DataFrame(columns=["Ticker", "Sector", "date"])
    panel = pd.concat(frames, ignore_index=True)
    for horizon in ("1m", "3m"):
        median = panel.groupby(["date", "Sector"])[f"ret_{horizon}"].transform("median")
        panel[f"ret_{horizon}_sn"] = panel[f"ret_{horizon}"] - median
    return panel


def _tstat(values: pd.Series) -> float:
    values = values.dropna()
    return (
        float(values.mean() / values.std() * np.sqrt(len(values)))
        if len(values) > 2 and values.std() > 0 else np.nan
    )


def evaluate(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary, by_year, by_regime = [], [], []
    for horizon, step, periods_per_year in (("1m", 1, 12), ("3m", 3, 4)):
        data = panel.dropna(subset=[f"ret_{horizon}"])
        for factor in FACTORS:
            rows = []
            for date, group in data.groupby("date"):
                group = group.dropna(subset=[factor])
                if len(group) < 50:
                    continue
                ic = group[factor].rank().corr(group[f"ret_{horizon}_sn"].rank())
                top_return = group.nlargest(TOP_N, factor)[f"ret_{horizon}"].mean()
                quintiles = pd.qcut(group[factor].rank(method="first"), 5, labels=False)
                spread = (
                    group.loc[quintiles == 4, f"ret_{horizon}"].mean()
                    - group.loc[quintiles == 0, f"ret_{horizon}"].mean()
                )
                benchmark_return = group[f"nifty_{horizon}"].iloc[0]
                rows.append({
                    "date": date,
                    "ic": ic,
                    "active": top_return - benchmark_return,
                    "spread": spread,
                    "nifty": benchmark_return,
                    "benchmark_name": group["benchmark_name"].iloc[0],
                })
            results = pd.DataFrame(rows)
            if results.empty:
                continue
            results = results.sort_values("date")
            independent = results.iloc[::step]
            summary.append({
                "horizon": horizon,
                "factor": factor,
                "months": len(results),
                "mean_ic": results["ic"].mean(),
                "ic_t": _tstat(independent["ic"]),
                "ic_hit%": (results["ic"] > 0).mean() * 100.0,
                "top20_active_ann%": independent["active"].mean() * periods_per_year * 100.0,
                "top20_active_t": _tstat(independent["active"]),
                "top20_beat_nifty%": (results["active"] > 0).mean() * 100.0,
                "q5_q1_spread_ann%": independent["spread"].mean() * periods_per_year * 100.0,
            })
            if horizon == "1m":
                results["year"] = pd.to_datetime(results["date"]).dt.year
                for year, group in results.groupby("year"):
                    by_year.append({
                        "factor": factor,
                        "year": year,
                        "mean_ic": group["ic"].mean(),
                        "top20_active%": group["active"].sum() * 100.0,
                    })
                for name, group in (
                    (f"{results.iloc[0].get('benchmark_name', 'Nifty')} up month", results[results["nifty"] > 0]),
                    (f"{results.iloc[0].get('benchmark_name', 'Nifty')} down month", results[results["nifty"] <= 0]),
                ):
                    by_regime.append({
                        "factor": factor,
                        "regime": name,
                        "months": len(group),
                        "mean_ic": group["ic"].mean(),
                        "top20_active%/mo": group["active"].mean() * 100.0,
                    })
    return pd.DataFrame(summary), pd.DataFrame(by_year), pd.DataFrame(by_regime)


def live_check(
    closes: pd.DataFrame, universe: pd.DataFrame, panel: pd.DataFrame
) -> None:
    """Compare rebuilt factors to the live snapshot and show recent momentum ICs."""
    snapshot = pd.read_parquet(SNAPSHOT_PATH)
    ticker_col = "YF Ticker" if "YF Ticker" in snapshot else "Ticker"
    live = snapshot.set_index(ticker_col).reindex(universe["Ticker"])
    stocks = closes.drop(columns="BENCHMARK")
    window = stocks.iloc[-WINDOW:]
    benchmark = closes["BENCHMARK"]
    benchmark_monthly = benchmark.iloc[-WINDOW:].resample("ME").last()
    if len(benchmark_monthly) < 4 or pd.isna(benchmark_monthly.iloc[-4]):
        return
    benchmark_3mo = (benchmark.iloc[-1] / benchmark_monthly.iloc[-4] - 1.0) * 100.0
    rebuilt = factors_at(window, benchmark_3mo)
    print(f"\nImplementation check vs current snapshot ({closes.index[-1].date()})")
    comparisons = {
        "Momentum Score": "Momentum Score",
        "Skip Mo": "Skip Mo",
        "52W Prox": "52W Prox",
        "vs MA200": "vs MA200",
        "Rel Str Nifty": "Rel Str Nifty",
        "52W Pos%": "52W Pos%",
        "Ret 1Mo%": "Ret 1Mo%",
        "Ret 3Mo%": "Ret 3Mo%",
        "Ret 6Mo%": "Ret 6Mo%",
    }
    for rebuilt_col, live_col in comparisons.items():
        if live_col not in live:
            continue
        values = pd.concat(
            [rebuilt[rebuilt_col], live[live_col]],
            axis=1,
            keys=["rebuilt", "live"],
        ).dropna()
        values = values[np.isfinite(values).all(axis=1)]
        if values.empty:
            continue
        print(
            f"  {rebuilt_col:15s} n={len(values):3d} "
            f"corr={values['rebuilt'].corr(values['live']):.3f} "
            f"median abs diff={np.median(np.abs(values['rebuilt'] - values['live'])):.3f}"
        )
    recent_dates = sorted(panel["date"].dropna().unique())[-3:]
    recent = panel[
        panel["date"].isin(recent_dates)
    ].dropna(subset=["ret_1m"])
    ics = {
        str(date.date()): round(
            group["Momentum Score"].rank().corr(group["ret_1m_sn"].rank()), 3
        )
        for date, group in recent.groupby("date")
    }
    print(f"Momentum Score 1m IC at the latest month-ends (sector-neutral): {ics}")


def main():
    universe = nifty500_constituents()
    print(f"Universe: {len(universe)} current Nifty 500 constituents")
    closes, benchmark_label = download_closes(universe["Ticker"].tolist())
    print(
        f"Prices: {closes.shape[1] - 1} stocks, benchmark={benchmark_label}, "
        f"{closes.index[0].date()} to {closes.index[-1].date()}"
    )
    panel = build_panel(
        closes,
        universe.set_index("Ticker")["Sector"],
        benchmark_label,
    )
    print(f"Panel: {panel['date'].nunique()} month-ends, {len(panel):,} stock-months")

    summary, by_year, by_regime = evaluate(panel)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(EVAL_DIR / "price_factor_summary.csv", index=False)
    by_year.to_csv(EVAL_DIR / "price_factor_by_year.csv", index=False)
    by_regime.to_csv(EVAL_DIR / "price_factor_by_regime.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nFactor summary (IC vs sector-neutral forward return; top-20 vs benchmark)")
    print(summary.round(3).to_string(index=False))
    print("\nMomentum Score / Low Vol by year (1m)")
    if not by_year.empty:
        print(
            by_year[by_year["factor"].isin(["Momentum Score", "Low Vol"])]
            .pivot(index="year", columns="factor", values="mean_ic")
            .round(3)
            .to_string()
        )
    print("\nBy market regime (1m)")
    print(by_regime.round(3).to_string(index=False))
    live_check(closes, universe, panel)
    return panel, closes


if __name__ == "__main__":
    main()
