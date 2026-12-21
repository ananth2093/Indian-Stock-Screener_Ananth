# evaluate_predictions.py
"""Evaluate how predictive the Indian screener scores are and train a first ML model.

Joins each archived run with forward price returns from `price_history.parquet`,
computes factor Information Coefficients (IC), runs top-N backtests, and trains an
XGBoost regression model to predict forward returns. Outputs are saved under
`data/evaluation/`.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path(__file__).parent / "data"
EVAL_DIR = DATA_DIR / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

ARCHIVE_PATH = DATA_DIR / "prediction_archive.parquet"
PRICE_PATH = DATA_DIR / "price_history.parquet"

HORIZONS = {
    "1d": 1,
    "1w": 5,
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "1y": 252,
}

FACTORS = [
    "Overall Score",
    "Score",
    "CS Score",
    "Conviction Score",
    "Quality Score",
    "Momentum Score",
    "Piotroski F",
    "Sloan Ratio",
    "FCF Yield%",
    "P/E",
    "PEG",
    "Earn Traj",
    "ROIC%",
    "ROE%",
]

# Horizons for which we train ML models.
ML_HORIZONS = ["1w", "1m", "3m"]
MIN_FIT_DATES = 20

# Exclude from features to prevent leakage or encoding noise.
EXCLUDE_COLS = {
    "run_timestamp",
    "run_id",
    "run_date",
    "index",
    "Ticker",
    "YF Ticker",
    "Sector",
    "Data Sources",
    "PEG Method",
    "Quality Flag",
}


def load_data():
    if not ARCHIVE_PATH.exists():
        raise FileNotFoundError(f"Archive not found: {ARCHIVE_PATH}. Run update_data.py first.")
    if not PRICE_PATH.exists():
        raise FileNotFoundError(f"Price history not found: {PRICE_PATH}. Run update_data.py first.")

    archive = pd.read_parquet(ARCHIVE_PATH)
    archive["run_timestamp"] = pd.to_datetime(
        archive["run_timestamp"], utc=True, errors="coerce"
    )
    archive = archive.dropna(subset=["run_timestamp"])
    archive["run_date"] = archive["run_timestamp"].dt.date
    # Keep only the last run of each day for cleaner time-series evaluation
    archive = archive.sort_values(["run_timestamp"]).drop_duplicates(
        subset=["run_date", "Ticker", "index"], keep="last"
    )
    archive = archive[archive["run_date"].apply(lambda day: day.weekday() < 5)]
    archive = archive.replace([np.inf, -np.inf], np.nan)

    prices = pd.read_parquet(PRICE_PATH)
    prices["date"] = pd.to_datetime(prices["date"]).dt.date
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["date", "ticker", "close"]
    )
    prices = prices.sort_values(["ticker", "date"]).drop_duplicates(
        subset=["ticker", "date"], keep="last"
    )

    return archive, prices


def compute_forward_returns(archive: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Add forward-return columns to the archive using available closing prices."""
    archive = archive.copy().replace([np.inf, -np.inf], np.nan)
    price_series = {
        str(ticker).upper(): group.set_index("date")["close"].sort_index()
        for ticker, group in prices.groupby("ticker")
    }

    # Pre-initialise return columns so the rest of the pipeline can always find them.
    for label in HORIZONS:
        archive[f"ret_{label}"] = np.nan
        archive[f"nifty50_ret_{label}"] = np.nan
        archive[f"ret_{label}_sn"] = np.nan

    if "YF Ticker" in archive.columns:
        archive["_price_ticker"] = archive["YF Ticker"].astype("string").str.upper()
    else:
        archive["_price_ticker"] = (
            archive["Ticker"].astype("string").str.upper().map(
                lambda ticker: ticker if str(ticker).endswith(".NS") else f"{ticker}.NS"
            )
        )

    result_frames = []
    for ticker, group in archive.groupby("_price_ticker", dropna=False, sort=False):
        group = group.copy()
        series = price_series.get(str(ticker).upper())
        if series is None and pd.notna(ticker) and not str(ticker).endswith(".NS"):
            series = price_series.get(f"{str(ticker).upper()}.NS")
        if series is not None and not series.empty:
            dates = np.asarray(group["run_date"], dtype=object)
            idx = series.index
            pos = idx.searchsorted(dates, side="right") - 1
            has_current = pos >= 0
            safe_pos = np.clip(pos, 0, len(idx) - 1)
            now_prices = series.iloc[safe_pos].to_numpy(dtype=float)
            has_current &= np.isfinite(now_prices) & (now_prices > 0)

            for label, horizon in HORIZONS.items():
                fwd_pos = safe_pos + horizon
                valid = has_current & (fwd_pos < len(idx))
                returns = np.full(len(group), np.nan, dtype=float)
                returns[valid] = (
                    series.iloc[fwd_pos[valid]].to_numpy(dtype=float)
                    / now_prices[valid]
                    - 1.0
                )
                group[f"ret_{label}"] = returns
        result_frames.append(group)

    archive = pd.concat(result_frames, ignore_index=True) if result_frames else archive

    # NIFTY50 benchmark returns for each run
    if "NIFTY50" in price_series:
        benchmark = price_series["NIFTY50"]
        dates = np.asarray(archive["run_date"], dtype=object)
        positions = benchmark.index.searchsorted(dates, side="right") - 1
        has_current = positions >= 0
        safe_positions = np.clip(positions, 0, len(benchmark.index) - 1)
        current_prices = benchmark.iloc[safe_positions].to_numpy(dtype=float)
        has_current &= np.isfinite(current_prices) & (current_prices > 0)
        for label, horizon in HORIZONS.items():
            forward_positions = safe_positions + horizon
            valid = has_current & (forward_positions < len(benchmark.index))
            returns = np.full(len(archive), np.nan, dtype=float)
            returns[valid] = (
                benchmark.iloc[forward_positions[valid]].to_numpy(dtype=float)
                / current_prices[valid]
                - 1.0
            )
            archive[f"nifty50_ret_{label}"] = returns

    group_cols = ["run_date"]
    if "index" in archive.columns:
        group_cols.append("index")
    if "Sector" in archive.columns:
        group_cols.append("Sector")
    for label in HORIZONS:
        raw_col = f"ret_{label}"
        medians = archive.groupby(group_cols, dropna=False)[raw_col].transform("median")
        archive[f"ret_{label}_sn"] = archive[raw_col] - medians

    archive = archive.drop(columns=["_price_ticker"])
    archive = archive.replace([np.inf, -np.inf], np.nan)

    return archive


def compute_ic(archive: pd.DataFrame) -> pd.DataFrame:
    """Mean Spearman IC for each factor and horizon (pandas rank-correlation)."""
    rows = []
    for label in HORIZONS:
        ret_col = f"ret_{label}"
        row = {"horizon": label}
        for factor in FACTORS:
            if factor not in archive.columns:
                continue
            ic_values = []
            for _, run_df in archive.groupby(["run_date", "run_id", "index"]):
                run_df = run_df[[factor, ret_col]].dropna()
                if len(run_df) < 5:
                    continue
                try:
                    ic = run_df[factor].rank().corr(run_df[ret_col].rank())
                    if not np.isnan(ic):
                        ic_values.append(ic)
                except Exception:
                    pass
            row[f"{factor}_IC"] = float(np.nanmean(ic_values)) if ic_values else np.nan
        rows.append(row)

    ic_df = pd.DataFrame(rows).set_index("horizon")
    return ic_df


def top_n_backtest(archive: pd.DataFrame, factor: str, n: int = 20) -> pd.DataFrame:
    """Equal-weight forward returns of the top-N stocks by `factor` each run."""
    records = []
    for (run_date, run_id, index_name), run_df in archive.groupby(["run_date", "run_id", "index"]):
        if factor not in run_df.columns:
            continue
        top = run_df.dropna(subset=[factor]).nlargest(n, factor)
        if top.empty:
            continue
        for label in HORIZONS:
            ret_col = f"ret_{label}"
            bench_col = f"nifty50_ret_{label}"
            if ret_col not in top.columns:
                continue
            mean_ret = top[ret_col].mean()
            bench_vals = run_df[bench_col].dropna()
            bench_ret = bench_vals.iloc[0] if bench_col in run_df.columns and len(bench_vals) > 0 else np.nan
            records.append({
                "run_date": run_date,
                "run_id": run_id,
                "index": index_name,
                "factor": factor,
                "horizon": label,
                "top_n_return": mean_ret,
                "nifty50_return": bench_ret,
                "active_return": mean_ret - bench_ret if not np.isnan(bench_ret) else np.nan,
                "n_stocks": len(top.dropna(subset=[ret_col])),
            })
    return pd.DataFrame(records)


def _numeric_features(df: pd.DataFrame) -> list[str]:
    """Return numeric columns that are safe to use as model features."""
    cols = []
    for c in df.columns:
        if c in EXCLUDE_COLS:
            continue
        if (
            c.startswith("ret_")
            or c.startswith("nifty50_ret_")
            or c.startswith("spy_ret_")
            or c.endswith("_v1")
        ):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            # Require at least some non-NaN values across the dataset.
            if df[c].notna().sum() > 50:
                cols.append(c)
    return cols


def _build_feature_matrix(
    df: pd.DataFrame,
    numeric_cols: list[str],
) -> pd.DataFrame:
    """Build the numeric feature matrix, treating infinities as missing values."""
    return df[numeric_cols].replace([np.inf, -np.inf], np.nan)


def _date_split(dates: pd.Series, train_frac: float = 0.6, val_frac: float = 0.2):
    """Return boolean masks for train / validation / test sorted by date."""
    unique_dates = np.sort(dates.unique())
    n = len(unique_dates)
    if n < 3:
        # Not enough distinct dates for a time split; use simple fractional split.
        idx = np.arange(len(dates))
        n_train = int(len(idx) * train_frac)
        n_val = int(len(idx) * val_frac)
        return (
            idx[:n_train],
            idx[n_train : n_train + n_val],
            idx[n_train + n_val :],
        )

    train_cut = unique_dates[int(n * train_frac)]
    val_cut = unique_dates[int(n * (train_frac + val_frac))]

    train_mask = dates <= train_cut
    val_mask = (dates > train_cut) & (dates <= val_cut)
    test_mask = dates > val_cut

    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    test_idx = np.where(test_mask)[0]
    return train_idx, val_idx, test_idx


def _ic(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Spearman rank IC."""
    df = pd.DataFrame({"y": y_true, "p": y_pred}).dropna()
    if len(df) < 5:
        return np.nan
    return df["y"].rank().corr(df["p"].rank())


def _quintile_spread(
    predictions: pd.Series, returns: pd.Series, n_bins: int = 5
) -> float:
    """Mean top-bin return minus bottom-bin return across rows grouped by run_date."""
    df = pd.DataFrame({"pred": predictions, "ret": returns}).dropna()
    if len(df) < n_bins * 2:
        return np.nan
    df["bin"] = pd.qcut(df["pred"], q=n_bins, labels=False, duplicates="drop")
    top = df[df["bin"] == df["bin"].max()]["ret"].mean()
    bot = df[df["bin"] == df["bin"].min()]["ret"].mean()
    return float(top - bot)


def _annualisation_factor(horizon: str) -> float:
    return {
        "1w": np.sqrt(52),
        "1m": np.sqrt(12),
        "3m": np.sqrt(4),
        "6m": np.sqrt(2),
    }.get(horizon, 1.0)


def train_ml_model(archive: pd.DataFrame, horizon: str):
    """Train an XGBoost model with purged walk-forward validation."""
    ret_col = f"ret_{horizon}"
    target_col = f"ret_{horizon}_sn"
    bench_col = f"nifty50_ret_{horizon}"

    if target_col not in archive.columns:
        print(f"  [{horizon}] Target column {target_col} not found; skipping.")
        return None

    df = archive.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[target_col]
    ).copy()
    if len(df) < 200:
        print(f"  [{horizon}] Only {len(df)} rows with target; skipping ML training.")
        return None

    if "run_date" not in df.columns:
        print(f"  [{horizon}] No run_date column; skipping ML training.")
        return None
    if "index" in df.columns:
        df["is_nifty50"] = df["index"].astype("string").eq("Nifty 50").astype(float)
    else:
        df["is_nifty50"] = 0.0

    numeric_cols = _numeric_features(df)
    if len(numeric_cols) < 3:
        print(f"  [{horizon}] Not enough numeric features; skipping.")
        return None

    h = HORIZONS[horizon]
    dates = np.sort(df["run_date"].unique())
    val_len = step = h
    min_dates = MIN_FIT_DATES + 2 * h + val_len + step
    if len(dates) < min_dates:
        print(
            f"  [{horizon}] Need at least {min_dates} trading days with targets, "
            f"have {len(dates)}; skipping."
        )
        return None

    oos_frames = []
    best_iterations = []
    for t0 in range(MIN_FIT_DATES + h + val_len + h, len(dates), step):
        test_dates = dates[t0 : t0 + step]
        val_dates = dates[t0 - h - val_len : t0 - h]
        fit_dates = dates[: t0 - h - val_len - h]
        fit_df = df[df["run_date"].isin(fit_dates)]
        val_df = df[df["run_date"].isin(val_dates)]
        test_df = df[df["run_date"].isin(test_dates)].copy()
        if fit_df.empty or val_df.empty or test_df.empty:
            continue

        X_fit = _build_feature_matrix(fit_df, numeric_cols)
        X_val = _build_feature_matrix(val_df, numeric_cols)
        X_test = _build_feature_matrix(test_df, numeric_cols)
        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.7,
            colsample_bytree=0.7,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=30,
        )
        model.fit(
            X_fit,
            fit_df[target_col].to_numpy(dtype=float),
            eval_set=[(X_val, val_df[target_col].to_numpy(dtype=float))],
            verbose=False,
        )
        test_df["predicted_return"] = model.predict(X_test)
        test_df["actual_return"] = test_df[ret_col]
        test_df["actual_return_sn"] = test_df[target_col]
        oos_frames.append(test_df)
        best_iterations.append(
            getattr(model, "best_iteration", model.n_estimators - 1)
        )

    if not oos_frames:
        print(f"  [{horizon}] No walk-forward folds available; skipping.")
        return None

    test_df = pd.concat(oos_frames, ignore_index=True)
    group_cols = ["run_date"]
    if "index" in test_df.columns:
        group_cols.append("index")
    date_ics = []
    score_ics = []
    date_spreads = []
    score_spreads = []
    for _, run in test_df.groupby(group_cols, dropna=False):
        date_ics.append(_ic(run[target_col], run["predicted_return"]))
        if "Score" in run.columns:
            score_ics.append(_ic(run[target_col], run["Score"]))
        date_spreads.append(
            _quintile_spread(run["predicted_return"], run[ret_col], n_bins=5)
        )
        if "Score" in run.columns:
            score_spreads.append(
                _quintile_spread(run["Score"], run[ret_col], n_bins=5)
            )

    ic = float(np.nanmean(date_ics)) if not np.isnan(date_ics).all() else np.nan
    ic_std = float(pd.Series(date_ics).std())
    score_ic = (
        float(np.nanmean(score_ics))
        if score_ics and not np.isnan(score_ics).all()
        else np.nan
    )
    spread = (
        float(np.nanmean(date_spreads))
        if not np.isnan(date_spreads).all()
        else np.nan
    )
    score_spread = (
        float(np.nanmean(score_spreads))
        if score_spreads and not np.isnan(score_spreads).all()
        else np.nan
    )

    portfolio_records = []
    for key, run in test_df.groupby(group_cols, dropna=False):
        if len(run) < 20:
            continue
        top20 = run.nlargest(20, "predicted_return")
        port_ret = top20["actual_return"].mean()
        bench_values = (
            run[bench_col].dropna()
            if bench_col in run.columns
            else pd.Series(dtype=float)
        )
        bench_ret = bench_values.iloc[0] if not bench_values.empty else np.nan
        record = {
            "run_date": key[0] if isinstance(key, tuple) else key,
            "portfolio_return": port_ret,
            "benchmark_return": bench_ret,
            "active_return": (
                port_ret - bench_ret if not pd.isna(bench_ret) else np.nan
            ),
            "n_stocks": len(top20.dropna(subset=["actual_return"])),
        }
        if isinstance(key, tuple) and len(key) > 1:
            record["index"] = key[1]
        portfolio_records.append(record)
    port_df = pd.DataFrame(portfolio_records)

    if not port_df.empty:
        port_df = port_df.sort_values("run_date")
        cumulative_groups = (
            port_df.groupby("index", dropna=False)
            if "index" in port_df.columns
            else None
        )
        for output, source in (
            ("cum_portfolio", "portfolio_return"),
            ("cum_benchmark", "benchmark_return"),
            ("cum_active", "active_return"),
        ):
            returns = port_df[source].fillna(0)
            port_df[output] = (
                cumulative_groups[source].transform(
                    lambda values: (1 + values.fillna(0)).cumprod()
                )
                if cumulative_groups is not None
                else (1 + returns).cumprod()
            )
        mean_active = port_df["active_return"].mean()
        if "index" in port_df.columns:
            independent = pd.concat(
                [group.iloc[::h] for _, group in port_df.groupby("index")],
                ignore_index=True,
            )
        else:
            independent = port_df.iloc[::h]
        std_active = independent["active_return"].std()
        sharpe = (
            independent["active_return"].mean() / std_active * np.sqrt(252 / h)
            if len(independent) >= 3 and std_active > 0
            else np.nan
        )
        n_independent_periods = len(independent)
    else:
        mean_active = np.nan
        sharpe = np.nan
        n_independent_periods = 0
        port_df = pd.DataFrame()

    final_X = _build_feature_matrix(df, numeric_cols)
    final_model = XGBRegressor(
        n_estimators=max(1, int(np.median(best_iterations) + 1)),
        learning_rate=0.05,
        max_depth=4,
        subsample=0.7,
        colsample_bytree=0.7,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(final_X, df[target_col].to_numpy(dtype=float), verbose=False)
    feature_importance = pd.DataFrame({
        "feature": final_X.columns,
        "importance": final_model.feature_importances_,
    }).sort_values("importance", ascending=False)

    model_path = EVAL_DIR / f"ml_model_{horizon}.joblib"
    joblib.dump(
        {"model": final_model, "numeric_cols": numeric_cols},
        model_path,
    )

    pred_path = EVAL_DIR / f"ml_predictions_{horizon}.parquet"
    test_df["nifty50_return"] = (
        test_df[bench_col] if bench_col in test_df.columns else np.nan
    )
    pred_cols = [
        "run_date", "index", "Ticker", "Sector", "Score", "predicted_return",
        "actual_return", "actual_return_sn", "nifty50_return",
    ]
    test_df[[col for col in pred_cols if col in test_df.columns]].to_parquet(
        pred_path, index=False
    )

    if not port_df.empty:
        port_df.to_csv(EVAL_DIR / f"ml_portfolio_{horizon}.csv", index=False)

    metrics = {
        "horizon": horizon,
        "test_samples": len(test_df),
        "features_used": numeric_cols,
        "test_ic": float(ic),
        "test_ic_std": float(ic_std),
        "score_ic": float(score_ic),
        "top_bottom_quintile_spread": float(spread),
        "score_quintile_spread": float(score_spread),
        "top20_mean_active_return": float(mean_active),
        "top20_active_sharpe": float(sharpe),
        "n_test_dates": int(test_df["run_date"].nunique()),
        "n_folds": len(oos_frames),
        "n_independent_periods": n_independent_periods,
        "target": "sector-neutral forward return",
        "model_path": str(model_path),
        "feature_importance": feature_importance.head(15).to_dict(orient="records"),
    }

    print(f"\n--- ML Model: {horizon} sector-neutral forward returns ---")
    print(f"Test IC (model)      : {ic:.4f} ± {ic_std:.4f}")
    if not np.isnan(score_ic):
        print(f"Test IC (Score)      : {score_ic:.4f}")
    print(
        f"Out-of-sample        : {metrics['n_test_dates']} dates, "
        f"{metrics['n_folds']} folds, {n_independent_periods} independent periods"
    )
    print(f"Top-bottom Q spread  : {spread:.4f}")
    if not port_df.empty:
        print(f"Top-20 active return : {mean_active:.4f}")
        print(f"Top-20 active Sharpe : {sharpe:.4f}")
    print("Top features:")
    print(feature_importance.head(10).to_string(index=False))
    return metrics


def main():
    print("Loading archive and price history...")
    archive, prices = load_data()
    print(f"Archive rows: {len(archive):,}  |  Price rows: {len(prices):,}")

    print("Computing forward returns...")
    archive = compute_forward_returns(archive, prices)

    out_path = EVAL_DIR / "archive_with_returns.parquet"
    archive.to_parquet(out_path, index=False)
    print(f"Saved: {out_path}")

    total_forward_returns = archive[[f"ret_{h}" for h in HORIZONS]].notna().sum().sum()
    if total_forward_returns == 0:
        print("\nNot enough price history for forward returns yet. Skipping IC, backtest, and ML training.")
        print("The archive will accumulate across scheduled runs; evaluation will start automatically once there are at least two trading days of prices.")
        return

    print("\nInformation Coefficients (mean Spearman rank correlation factor -> future return)")
    ic_df = compute_ic(archive)
    ic_df.to_csv(EVAL_DIR / "ic_summary.csv")
    print(ic_df.round(3).to_string())

    print("\nTop-20 equal-weight backtest (active return vs NIFTY50)")
    backtest_records = []
    for factor in [
        "Overall Score",
        "Score",
        "CS Score",
        "Conviction Score",
        "Quality Score",
        "Momentum Score",
    ]:
        if factor not in archive.columns:
            continue
        bt = top_n_backtest(archive, factor, n=20)
        if bt.empty:
            continue
        bt.to_csv(EVAL_DIR / f"backtest_top20_{factor.lower().replace(' ', '_')}.csv", index=False)
        summary = bt.groupby("horizon").agg(
            mean_active_return=("active_return", "mean"),
            mean_top_return=("top_n_return", "mean"),
            mean_nifty50_return=("nifty50_return", "mean"),
            n_runs=("run_date", "nunique"),
        ).reindex(list(HORIZONS.keys()))
        print(f"\n--- Factor: {factor} ---")
        print(summary.round(4).to_string())
        backtest_records.append(bt)

    if backtest_records:
        all_bt = pd.concat(backtest_records, ignore_index=True)
        all_bt.to_csv(EVAL_DIR / "backtest_top20_all_factors.csv", index=False)

    # Save a flat ML-ready dataset (features + targets)
    drop_cols = (
        ["run_timestamp", "run_id", "run_date"]
        + [f"ret_{h}" for h in HORIZONS]
        + [f"nifty50_ret_{h}" for h in HORIZONS]
        + [f"ret_{h}_sn" for h in HORIZONS]
    )
    feature_cols = [c for c in archive.columns if c not in drop_cols]
    ml_cols = (
        feature_cols
        + [f"ret_{h}" for h in HORIZONS]
        + [f"nifty50_ret_{h}" for h in HORIZONS]
        + [f"ret_{h}_sn" for h in HORIZONS]
    )
    ml_dataset = archive[ml_cols].copy()
    ml_path = EVAL_DIR / "ml_dataset.parquet"
    ml_dataset.to_parquet(ml_path, index=False)
    print(f"\nML dataset saved: {ml_path} ({len(ml_dataset):,} rows)")

    # Train ML models for selected horizons
    print("\nTraining ML models...")
    ml_metrics = {}
    for horizon in ML_HORIZONS:
        metrics = train_ml_model(archive, horizon)
        if metrics:
            ml_metrics[horizon] = metrics

    if ml_metrics:
        with open(EVAL_DIR / "ml_metrics.json", "w", encoding="utf-8") as f:
            json.dump(ml_metrics, f, indent=2, default=str)
        print(f"\nML metrics saved: {EVAL_DIR / 'ml_metrics.json'}")


if __name__ == "__main__":
    main()
