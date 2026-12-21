from __future__ import annotations

import numpy as np
import pandas as pd


def _close_series(bulk: pd.DataFrame | None, ticker: str, symbols: list[str]):
    if bulk is None or bulk.empty:
        return None

    selected = bulk
    if isinstance(bulk.columns, pd.MultiIndex):
        for level in range(bulk.columns.nlevels):
            if ticker in bulk.columns.get_level_values(level):
                selected = bulk.xs(ticker, axis=1, level=level)
                break
        else:
            return None
    elif len(symbols) != 1:
        return None

    if isinstance(selected, pd.Series):
        close = selected
    elif isinstance(selected.columns, pd.MultiIndex):
        close = None
        for level in range(selected.columns.nlevels):
            if "Close" in selected.columns.get_level_values(level):
                close = selected.xs("Close", axis=1, level=level)
                break
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0] if not close.empty else None
    else:
        close = selected.get("Close")

    if close is None:
        return None
    close = pd.to_numeric(close, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    return close if not close.empty else None


def _close_rows(ticker: str, close: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(close.index).date,
        "ticker": ticker.upper(),
        "close": close.astype(float).to_numpy(),
    })


def collect_price_history(
    stock_tickers,
    *,
    download,
    history,
    benchmark_ticker: str,
    benchmark_name: str,
) -> pd.DataFrame:
    """Download daily closes for the latest year, including the index benchmark."""
    ticker_map = {ticker: ticker for ticker in stock_tickers}
    ticker_map[benchmark_ticker] = benchmark_name
    symbols = list(ticker_map)
    if not symbols:
        return pd.DataFrame(columns=["date", "ticker", "close"])

    try:
        bulk = download(
            tickers=" ".join(symbols),
            period="1y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception as exc:
        print(f"Bulk one-year price download failed: {exc}")
        bulk = None

    rows = []
    for ticker, output_name in ticker_map.items():
        close = _close_series(bulk, ticker, symbols)
        if close is None and ticker == benchmark_ticker:
            try:
                frame = history(ticker)
                close = (
                    pd.to_numeric(frame["Close"], errors="coerce")
                    if frame is not None and not frame.empty and "Close" in frame
                    else None
                )
                if close is not None:
                    close = close.replace([np.inf, -np.inf], np.nan).dropna()
            except Exception:
                close = None
        if close is not None and not close.empty:
            rows.append(_close_rows(output_name, close))

    return (
        pd.concat(rows, ignore_index=True)
        if rows else pd.DataFrame(columns=["date", "ticker", "close"])
    )


def merge_price_history(existing: pd.DataFrame, downloaded: pd.DataFrame) -> pd.DataFrame:
    """Merge fresh closes with stored history, keeping the newest duplicate."""
    frames = [frame for frame in (existing, downloaded) if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "close"])

    history = pd.concat(frames, ignore_index=True)
    history["date"] = pd.to_datetime(history["date"], errors="coerce").dt.date
    history["ticker"] = history["ticker"].astype("string").str.upper()
    history["close"] = pd.to_numeric(history["close"], errors="coerce")
    history = history.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["date", "ticker", "close"]
    )
    return history.drop_duplicates(subset=["date", "ticker"], keep="last")
