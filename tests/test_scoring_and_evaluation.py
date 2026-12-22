from datetime import date

import numpy as np
import pandas as pd
import pytest

import evaluate_predictions as evaluator
import screener_app_legacy as screener


def _scoring_input(size=60):
    sectors = [
        "Information Technology", "Financials", "Energy", "Utilities",
        "Consumer Staples",
    ]
    frame = pd.DataFrame({
        "Sector": [sectors[index % len(sectors)] for index in range(size)],
        "Eligible": True,
        "P/E": np.linspace(8, 55, size),
        "Fwd P/E": np.linspace(7, 48, size),
        "PEG": np.linspace(0.6, 2.2, size),
        "Quality Score": np.linspace(30, 95, size),
        "Earn Traj": np.linspace(0.7, 1.6, size),
        "Piotroski F": np.linspace(1, 9, size),
        "Sloan Ratio": np.linspace(-0.1, 0.15, size),
        "Momentum Score": np.linspace(-1, 1, size),
    })
    frame.loc[0, "P/E"] = np.inf
    frame.loc[1, "PEG"] = np.nan
    frame.loc[2, "Quality Score"] = np.inf
    return frame


def _score(frame):
    scored = screener.compute_rank_by_sector(frame)
    scored = screener.compute_conviction_scores_elite(scored)
    scored = screener.compute_cross_sectional_scores(scored)
    scored["Overall Score"] = scored[
        ["Score", "CS Score", "Conviction Score"]
    ].mean(axis=1)
    return scored


def test_scoring_weights_missing_inputs_and_momentum_independence():
    for weights in (
        *screener.SECTOR_FACTOR_WEIGHTS.values(),
        screener.DEFAULT_FACTOR_WEIGHTS,
    ):
        assert sum(weights.values()) == pytest.approx(1.0)
        assert weights["momentum"] == 0

    frame = _scoring_input()
    scored = _score(frame.drop(columns=["Momentum Score"]))
    assert {"Score", "Rank", "CS Score", "Conviction Score", "Overall Score"} <= set(
        scored.columns
    )
    assert np.isfinite(scored["Overall Score"].dropna()).all()
    np.testing.assert_allclose(
        scored["Overall Score"],
        scored[["Score", "CS Score", "Conviction Score"]].mean(axis=1),
        equal_nan=True,
    )

    baseline = _score(frame.drop(columns=["Momentum Score"]))
    changed = frame.copy()
    changed["Momentum Score"] = np.linspace(1000, -1000, len(frame))
    changed = _score(changed)
    for column in ("Score", "CS Score", "Conviction Score", "Overall Score"):
        np.testing.assert_allclose(baseline[column], changed[column], equal_nan=True)


def test_evaluation_handles_infinities_and_synthetic_prices():
    tickers = [f"TEST{index:02d}" for index in range(12)]
    run_dates = [date(2025, 1, 6), date(2025, 1, 13)]
    archive_rows = []
    for run_index, run_date in enumerate(run_dates):
        for ticker_index, ticker in enumerate(tickers):
            score = float(ticker_index)
            if ticker_index == 0:
                score = np.inf
            archive_rows.append({
                "run_timestamp": f"2025-01-{6 + 7 * run_index:02d}T22:00:00Z",
                "run_id": f"run-{run_index}",
                "run_date": run_date,
                "Ticker": ticker,
                "YF Ticker": f"{ticker}.NS",
                "Sector": "Information Technology",
                "index": "Nifty 500",
                "Score": score,
                "Overall Score": score,
                "CS Score": float(ticker_index),
                "Conviction Score": float(ticker_index),
                "Quality Score": float(ticker_index),
            })

    dates = pd.bdate_range("2025-01-02", periods=280)
    price_rows = []
    for ticker_index, ticker in enumerate(tickers):
        closes = 100 * (1 + ticker_index / 1000) ** np.arange(len(dates))
        price_rows.extend(
            {"date": day.date(), "ticker": f"{ticker}.NS", "close": close}
            for day, close in zip(dates, closes)
        )
    benchmark = 20_000 * 1.0002 ** np.arange(len(dates))
    price_rows.extend(
        {"date": day.date(), "ticker": "NIFTY50", "close": close}
        for day, close in zip(dates, benchmark)
    )

    archive = pd.DataFrame(archive_rows)
    prices = pd.DataFrame(price_rows)
    forward = evaluator.compute_forward_returns(archive, prices)
    metrics = evaluator.compute_ic(forward)
    assert len(forward) == len(archive)
    assert not np.isinf(forward.select_dtypes(include="number").to_numpy()).any()
    assert not metrics.empty
    assert "Overall Score_IC" in metrics.columns
    assert forward["ret_1w"].notna().any()
