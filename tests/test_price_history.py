import pandas as pd

from price_history import collect_price_history, merge_price_history


def test_price_history_download_fills_a_gap_and_includes_index_benchmark():
    dates = pd.bdate_range("2025-01-02", periods=3)
    columns = pd.MultiIndex.from_tuples([
        ("AAA.NS", "Close"),
        ("^CRSLDX", "Close"),
    ])
    bulk = pd.DataFrame(
        [[10.0, 100.0], [11.0, 101.0], [12.0, 102.0]],
        index=dates,
        columns=columns,
    )
    downloaded = collect_price_history(
        ["AAA.NS"],
        download=lambda **kwargs: bulk,
        history=lambda ticker: pd.DataFrame(),
        benchmark_ticker="^CRSLDX",
        benchmark_name="NIFTY500",
    )
    existing = downloaded[downloaded["date"] != dates[1].date()]

    merged = merge_price_history(existing, downloaded)

    assert len(merged[merged["ticker"] == "AAA.NS"]) == 3
    assert len(merged[merged["ticker"] == "NIFTY500"]) == 3
    assert dates[1].date() in set(merged["date"])
