# update_data.py
"""Headless data updater for the Indian screener.

Runs the legacy screener pipeline with a minimal Streamlit stub, then persists
Nifty 50 / Nifty 500 snapshots, a prediction archive, and price history.
"""

import os
import runpy
import sys
import types
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from price_history import collect_price_history, merge_price_history


# ── Streamlit stub for headless execution ─────────────────────────────────────
class _NoOp:
    """A do-nothing object that is also a context manager and callable."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __call__(self, *args, **kwargs):
        return _NoOp()

    def __getattr__(self, name):
        return _NoOp()

    def __iter__(self):
        return iter([])

    def __len__(self):
        return 0

    def __getitem__(self, key):
        return _NoOp()


class _Widget:
    """A stub that returns sensible defaults for common Streamlit widgets."""

    def selectbox(self, label, options, *args, **kwargs):
        return (options[0] if options else None)

    def multiselect(self, label, options, *args, **kwargs):
        return kwargs.get("default") or (options[:1] if options else [])

    def number_input(self, label, *args, **kwargs):
        return kwargs.get("value")

    def slider(self, label, *args, **kwargs):
        return kwargs.get("value")

    def text_input(self, label, *args, **kwargs):
        return kwargs.get("value", "")

    def button(self, *args, **kwargs):
        return False

    def download_button(self, *args, **kwargs):
        return False

    def checkbox(self, *args, **kwargs):
        return kwargs.get("value", False)

    def radio(self, label, options, *args, **kwargs):
        return (options[0] if options else None)

    def segmented_control(self, label, options, *args, **kwargs):
        return kwargs.get("default") or (options[0] if options else None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __call__(self, *args, **kwargs):
        return _Widget()

    def __getattr__(self, name):
        return _Widget()


def _cache_data_decorator(fn):
    return fn


_cache_data_decorator.clear = lambda: None


def _make_columns(n, *args, **kwargs):
    count = len(n) if isinstance(n, (list, tuple)) else int(n)
    return tuple(_Widget() for _ in range(count))


def _make_tabs(labels, *args, **kwargs):
    return [_Widget() for _ in labels]


def _make_sidebar():
    return _Widget()


def _make_expander(*args, **kwargs):
    return _Widget()


def _make_empty(*args, **kwargs):
    return _Widget()


def _make_progress(*args, **kwargs):
    return _NoOp()


def _selectbox(label, options, *args, **kwargs):
    return (options[0] if options else None)


def _number_input(label, *args, **kwargs):
    return kwargs.get("value")


def _segmented_control(label, options, *args, **kwargs):
    return kwargs.get("default") or (options[0] if options else None)


def _button(*args, **kwargs):
    return False


def _stop():
    print("[stub] st.stop() called")
    return


def _build_streamlit_stub():
    st = types.ModuleType("streamlit")
    st.__dict__.update({
        "set_page_config": lambda *a, **k: None,
        "markdown": lambda *a, **k: None,
        "columns": _make_columns,
        "tabs": _make_tabs,
        "sidebar": _make_sidebar(),
        "spinner": lambda *a, **k: _NoOp(),
        "expander": _make_expander,
        "button": _button,
        "selectbox": _selectbox,
        "number_input": _number_input,
        "segmented_control": _segmented_control,
        "metric": lambda *a, **k: None,
        "info": lambda *a, **k: None,
        "warning": lambda *a, **k: None,
        "error": lambda *a, **k: print("[stub st.error]", a, k),
        "caption": lambda *a, **k: None,
        "success": lambda *a, **k: None,
        "dataframe": lambda *a, **k: None,
        "bar_chart": lambda *a, **k: None,
        "altair_chart": lambda *a, **k: None,
        "download_button": lambda *a, **k: None,
        "cache_data": lambda *a, **k: _cache_data_decorator,
        "rerun": lambda *a, **k: None,
        "stop": _stop,
        "session_state": {},
        "secrets": {},
        "empty": _make_empty,
        "progress": _make_progress,
        "html": lambda *a, **k: None,
    })

    def __getattr__(name):
        return _NoOp()

    st.__getattr__ = __getattr__
    return st


SCRIPT_DIR = Path(__file__).parent.resolve()
SCREENER_PATH = SCRIPT_DIR / "screener_app_legacy.py"

data_dir = SCRIPT_DIR / "data"
data_dir.mkdir(exist_ok=True)


# ── Run screener_app_legacy.py headlessly ──────────────────────────────────
st_stub = _build_streamlit_stub()
sys.modules["streamlit"] = st_stub

# Force the Nifty 500 tab to load in headless mode; otherwise it waits for a
# button press that never happens.
st_stub.session_state["n500_loaded"] = True

# runpy executes the script with __name__ == "__main__", so the guarded top-level
# block (page setup + data fetch + UI rendering) runs normally.  Rendering calls hit
# the no-op stub and return immediately.
try:
    runpy.run_path(SCREENER_PATH, run_name="__main__")
except SystemExit as e:
    print(f"[update_data] screener_app_legacy.py exited with code {e.code}")
except Exception:
    import traceback
    traceback.print_exc()

scr50 = st_stub.session_state.get("scr50")
scr500 = st_stub.session_state.get("scr500")

if scr50 is None:
    raise RuntimeError(
        "screener_app_legacy.py did not produce `scr50`. "
        "Check the headless run output for errors."
    )
if scr500 is None:
    scr500 = pd.DataFrame()

for _scr in (scr50, scr500):
    for col in _scr.columns:
        if _scr[col].dtype.name == "object":
            _scr[col] = _scr[col].infer_objects()

# ── Save latest screener snapshots ──────────────────────────────────────────
parquet_50 = data_dir / "latest_screener_nifty50.parquet"
csv_50 = data_dir / "latest_screener_nifty50.csv"
parquet_500 = data_dir / "latest_screener_nifty500.parquet"
csv_500 = data_dir / "latest_screener_nifty500.csv"

scr50.to_parquet(parquet_50, index=False)
scr50.to_csv(csv_50, index=False)
scr500.to_parquet(parquet_500, index=False)
scr500.to_csv(csv_500, index=False)

# ── Append to prediction archive ────────────────────────────────────────────
archive_path = data_dir / "prediction_archive.parquet"

run_timestamp = datetime.now(timezone.utc).isoformat()
run_id = str(uuid.uuid4())[:8]

archive_rows = []
for label, _scr in (("Nifty 50", scr50), ("Nifty 500", scr500)):
    if _scr is None or _scr.empty:
        continue
    cols = [c for c in _scr.columns if c != "Eligible"]
    tmp = _scr[cols].copy()
    tmp["index"] = label
    tmp["run_timestamp"] = run_timestamp
    tmp["run_id"] = run_id
    archive_rows.append(tmp)

if archive_rows:
    archive_row = pd.concat(archive_rows, ignore_index=True)
    if archive_path.exists():
        existing = pd.read_parquet(archive_path)
        archive_row = pd.concat([existing, archive_row], ignore_index=True)
    archive_row = archive_row.drop_duplicates(subset=["run_id", "Ticker", "index"])
    archive_row.to_parquet(archive_path, index=False)
else:
    archive_row = pd.DataFrame()

# ── Append to price history ─────────────────────────────────────────────────
price_history_path = data_dir / "price_history.parquet"

# Collect a full year of daily closes so missed dates are backfilled.
yf_tickers = set()
for _scr in (scr50, scr500):
    if "YF Ticker" in _scr.columns:
        yf_tickers.update(_scr["YF Ticker"].dropna().astype(str).tolist())

yf_tickers = sorted(t for t in yf_tickers if t)

price_history = collect_price_history(
    yf_tickers,
    download=yf.download,
    history=lambda ticker: yf.Ticker(ticker).history(
        period="1y", interval="1d", auto_adjust=True, actions=False
    ),
    benchmark_ticker="^NSEI",
    benchmark_name="NIFTY50",
)
existing_ph = (
    pd.read_parquet(price_history_path)
    if price_history_path.exists()
    else pd.DataFrame(columns=["date", "ticker", "close"])
)
price_history = merge_price_history(existing_ph, price_history)
price_history.to_parquet(price_history_path, index=False)

# ── Mark successful update time ─────────────────────────────────────────────
(data_dir / "last_update.json").write_text(datetime.now(timezone.utc).isoformat())

# ── Summary ──────────────────────────────────────────────────────────────────
print(f"Nifty 50 rows:     {len(scr50)}")
print(f"Nifty 500 rows:    {len(scr500)}")
print(f"Archive shape:     {archive_row.shape}")
print(f"Price rows:        {len(price_history)}")
print(f"  {parquet_50}")
print(f"  {parquet_500}")
