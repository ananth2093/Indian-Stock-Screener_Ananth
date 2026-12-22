# app.py  (Nifty Screener v10 — dual source: yfinance + Google Finance)
# ─────────────────────────────────────────────────────────────────────────────
# v10.1 CHANGES from v10:
#   1. Dual-source fetch: yfinance primary, Google Finance fallback
#   2. _get_yf_info_safe() — 4-method cascade for yfinance
#   3. _scrape_google_finance() — price, PE, MC, 52W, ROE, OpMargin
#   4. _merge_fd() — best-of-both merge with audit trail
#   5. Auto full-GF-fallback when yfinance <30% coverage
#   6. Coverage banner shows Google Finance supplemented count
#   7. max_workers reduced 8→4 to avoid Yahoo rate limiting
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import time
import re
import warnings
import concurrent.futures
import urllib.parse
from datetime import datetime, timedelta
import math

warnings.filterwarnings("ignore")

try:
    from bs4 import BeautifulSoup
except ImportError:
    st.error("pip install beautifulsoup4")
    st.stop()

# ── Canonical column names ────────────────────────────────────────────────────
COL_MC  = "Mkt Cap (LCr)"
COL_RQ1 = "Rev Q1 (1000Cr)"
COL_RQ2 = "Rev Q2 (1000Cr)"
COL_RQ3 = "Rev Q3 (1000Cr)"
COL_RQ4 = "Rev Q4 (1000Cr)"

MIN_GROWTH_PCT_FOR_PEG = 5.0
CAGR_EXPONENT = 4.0 / 3.0

# ── Sector-adaptive weights ───────────────────────────────────────────────────
SECTOR_FACTOR_WEIGHTS = {
    "Information Technology": {
        "valuation": 0.20, "quality": 0.25, "peg": 0.25,
        "earn_traj": 0.15, "momentum": 0.15,
    },
    "Consumer Discretionary": {
        "valuation": 0.20, "quality": 0.20, "peg": 0.22,
        "earn_traj": 0.18, "momentum": 0.20,
    },
    "Communication Services": {
        "valuation": 0.22, "quality": 0.23, "peg": 0.22,
        "earn_traj": 0.18, "momentum": 0.15,
    },
    "Health Care": {
        "valuation": 0.25, "quality": 0.30, "peg": 0.18,
        "earn_traj": 0.15, "momentum": 0.12,
    },
    "Industrials": {
        "valuation": 0.25, "quality": 0.28, "peg": 0.18,
        "earn_traj": 0.17, "momentum": 0.12,
    },
    "Consumer Staples": {
        "valuation": 0.28, "quality": 0.32, "peg": 0.10,
        "earn_traj": 0.15, "momentum": 0.15,
    },
    "Financials": {
        "valuation": 0.30, "quality": 0.25, "peg": 0.18,
        "earn_traj": 0.17, "momentum": 0.10,
    },
    "Energy": {
        "valuation": 0.30, "quality": 0.18, "peg": 0.12,
        "earn_traj": 0.15, "momentum": 0.25,
    },
    "Materials": {
        "valuation": 0.28, "quality": 0.20, "peg": 0.12,
        "earn_traj": 0.15, "momentum": 0.25,
    },
    "Real Estate": {
        "valuation": 0.30, "quality": 0.18, "peg": 0.10,
        "earn_traj": 0.22, "momentum": 0.20,
    },
    "Utilities": {
        "valuation": 0.38, "quality": 0.27, "peg": 0.05,
        "earn_traj": 0.15, "momentum": 0.15,
    },
}

DEFAULT_FACTOR_WEIGHTS = {
    "valuation": 0.25, "quality": 0.25, "peg": 0.20,
    "earn_traj": 0.15, "momentum": 0.15,
}

ROE_PRIMARY_SECTORS = {"Financials"}
SLOAN_ACCRUALS_THRESHOLD = 0.08

QUALITY_THRESHOLDS = {
    "roic_min":         8.0,
    "int_coverage_min": 3.0,
    "op_margin_min":    5.0,
}

SECTOR_QUALITY_THRESHOLDS = {
    "Information Technology": {"roic_min": 12.0, "int_coverage_min": 5.0, "op_margin_min": 15.0},
    "Communication Services": {"roic_min":  8.0, "int_coverage_min": 3.0, "op_margin_min": 12.0},
    "Consumer Discretionary": {"roic_min":  8.0, "int_coverage_min": 3.0, "op_margin_min":  8.0},
    "Consumer Staples":       {"roic_min":  8.0, "int_coverage_min": 4.0, "op_margin_min":  6.0},
    "Energy":                 {"roic_min":  6.0, "int_coverage_min": 3.0, "op_margin_min": 10.0},
    "Financials":             {"roic_min":  8.0, "int_coverage_min": 3.0, "op_margin_min": 15.0},
    "Health Care":            {"roic_min": 10.0, "int_coverage_min": 5.0, "op_margin_min": 12.0},
    "Industrials":            {"roic_min":  9.0, "int_coverage_min": 4.0, "op_margin_min":  8.0},
    "Materials":              {"roic_min":  7.0, "int_coverage_min": 3.0, "op_margin_min":  8.0},
    "Real Estate":            {"roic_min":  5.0, "int_coverage_min": 2.0, "op_margin_min": 25.0},
    "Utilities":              {"roic_min":  4.0, "int_coverage_min": 2.0, "op_margin_min": 12.0},
}

SECTOR_MAP = {
    "Financial Services":                "Financials",
    "Banking":                           "Financials",
    "Insurance":                         "Financials",
    "Diversified Financials":            "Financials",
    "Financials":                        "Financials",
    "Information Technology":            "Information Technology",
    "IT":                                "Information Technology",
    "Oil Gas & Consumable Fuels":        "Energy",
    "Oil, Gas & Consumable Fuels":       "Energy",
    "Oil & Gas":                         "Energy",
    "Energy":                            "Energy",
    "Power":                             "Utilities",
    "Utilities":                         "Utilities",
    "Fast Moving Consumer Goods":        "Consumer Staples",
    "FMCG":                              "Consumer Staples",
    "Consumer Goods":                    "Consumer Staples",
    "Food Products":                     "Consumer Staples",
    "Beverages":                         "Consumer Staples",
    "Household Products":                "Consumer Staples",
    "Tobacco":                           "Consumer Staples",
    "Consumer Staples":                  "Consumer Staples",
    "Automobile":                        "Consumer Discretionary",
    "Automobile And Auto Components":    "Consumer Discretionary",
    "Consumer Services":                 "Consumer Discretionary",
    "Consumer Durables":                 "Consumer Discretionary",
    "Textiles":                          "Consumer Discretionary",
    "Retailing":                         "Consumer Discretionary",
    "Consumer Discretionary":            "Consumer Discretionary",
    "Construction":                      "Industrials",
    "Construction & Engineering":        "Industrials",
    "Capital Goods":                     "Industrials",
    "Transportation & Logistics":        "Industrials",
    "Industrials":                       "Industrials",
    "Services":                          "Industrials",
    "Industrial Manufacturing":          "Industrials",
    "Infrastructure":                    "Industrials",
    "Ports & Shipping":                  "Industrials",
    "Metals & Mining":                   "Materials",
    "Chemicals":                         "Materials",
    "Materials":                         "Materials",
    "Metals":                            "Materials",
    "Mining":                            "Materials",
    "Cement & Cement Products":          "Materials",
    "Cement":                            "Materials",
    "Steel":                             "Materials",
    "Construction Materials":            "Materials",
    "Pharmaceuticals":                   "Health Care",
    "Healthcare":                        "Health Care",
    "Pharma":                            "Health Care",
    "Hospital & Diagnostic Centres":     "Health Care",
    "Telecommunication":                 "Communication Services",
    "Telecom":                           "Communication Services",
    "Communication Services":            "Communication Services",
    "Media Entertainment & Publication": "Communication Services",
    "Health Care":                       "Health Care",
    "Real Estate":                       "Real Estate",
    "Realty":                            "Real Estate",
}

# ─── Core helpers ─────────────────────────────────────────────────────────────
def to_num(x):
    value = pd.to_numeric(x, errors="coerce")
    if isinstance(value, pd.Series):
        return value.replace([np.inf, -np.inf], np.nan)
    if isinstance(value, np.ndarray):
        return np.where(np.isfinite(value), value, np.nan)
    try:
        return value if np.isfinite(value) else np.nan
    except TypeError:
        return value

def sf(val):
    try:
        number = float(val) if val is not None else None
        return number if number is not None and np.isfinite(number) else None
    except Exception:
        return None

def fmt_mc_inr(val):
    if val is None or (isinstance(val, float) and pd.isna(val)) or val == 0:
        return "N/A"
    return "Rs.{:.2f}L Cr".format(val / 1e12)

def decimal_to_pct(val):
    if val is None:
        return None
    v = float(val)
    if not np.isfinite(v):
        return None
    return v * 100.0 if abs(v) < 5.0 else v

def percentile_score(series, ascending=True):
    result = pd.Series(index=series.index, dtype=float)
    valid  = series.notna()
    if valid.sum() == 0:
        return result.fillna(0.0)
    ranked = series[valid].rank(method="average", ascending=ascending)
    n      = valid.sum()
    result[valid]  = (ranked - 1) / (n - 1) * 100.0 if n > 1 else 50.0
    result[~valid] = 0.0
    return result

def missing_factor_penalty(row, factor_cols):
    missing = sum(1 for c in factor_cols if pd.isna(row.get(c)))
    if missing >= 3: return 0.70
    if missing == 2: return 0.85
    if missing == 1: return 0.95
    return 1.00

def revenue_growth_pct_cagr(rev4):
    try:
        if rev4 is None or len(rev4) != 4:
            return None
        q1, _, _, q4 = rev4
        if q1 is None or q4 is None:
            return None
        q1, q4 = float(q1), float(q4)
        if q1 <= 0 or q4 <= 0:
            return None
        return ((q1 / q4) ** CAGR_EXPONENT - 1.0) * 100.0
    except Exception:
        return None

def safe_float(obj):
    if obj is None:
        return None
    if isinstance(obj, pd.Series):
        obj = obj.dropna()
        if obj.empty:
            return None
        obj = obj.iloc[0]
    try:
        f = float(obj)
        return f if np.isfinite(f) else None
    except Exception:
        return None

def _extract_scalar(info, *keys, default=None):
    for k in keys:
        v = info.get(k)
        if v is not None:
            try:
                f = float(v)
                if np.isfinite(f):
                    return f
            except Exception:
                pass
    return default

# ─── Universe helpers ─────────────────────────────────────────────────────────
def _parse_wiki_table(soup, min_rows=30):
    table = soup.find("table", {"id": "constituents"})
    if table is None:
        for tbl in soup.find_all("table", {"class": "wikitable"}):
            hdrs = [th.get_text(strip=True).lower() for th in tbl.find_all("th")]
            if any("symbol" in h or "ticker" in h for h in hdrs):
                table = tbl
                break
    if table is None:
        table = soup.find("table", {"class": "wikitable sortable"})
    if table is None:
        for tbl in soup.find_all("table", {"class": "wikitable"}):
            if len(tbl.find_all("tr")) >= min_rows:
                table = tbl
                break
    return table

def _extract_rows(table):
    header_row = table.find("tr")
    headers = (
        [th.get_text(strip=True).lower() for th in header_row.find_all(["th", "td"])]
        if header_row else []
    )
    ticker_col = next(
        (i for i, h in enumerate(headers)
         if any(k in h for k in ["symbol", "ticker", "nse"])), 2)
    sector_col = next(
        (i for i, h in enumerate(headers)
         if any(k in h for k in ["sector", "industry", "gics"])), 1)
    data = []
    for row in table.find_all("tr")[1:]:
        cols = row.find_all(["td", "th"])
        if len(cols) <= max(ticker_col, sector_col):
            continue
        raw_t = re.sub(r"$.*?$", "", cols[ticker_col].get_text(strip=True)).strip()
        raw_t = re.sub(r"[^A-Za-z0-9&\-]", "", raw_t).upper()
        raw_s = re.sub(r"$.*?$", "", cols[sector_col].get_text(strip=True)).strip()
        if not raw_t or len(raw_t) < 2:
            continue
        normalized_sector = re.sub(r"[^a-z0-9]+", " ", raw_s.lower()).strip()
        gics = SECTOR_MAP.get(raw_s)
        if gics is None:
            aliases = sorted(
                SECTOR_MAP.items(), key=lambda item: len(item[0]), reverse=True
            )
            for nse_name, gics_name in aliases:
                normalized_alias = re.sub(
                    r"[^a-z0-9]+", " ", nse_name.lower()
                ).strip()
                if normalized_alias == normalized_sector:
                    gics = gics_name
                    break
            if gics is None:
                for nse_name, gics_name in aliases:
                    normalized_alias = re.sub(
                        r"[^a-z0-9]+", " ", nse_name.lower()
                    ).strip()
                    if normalized_alias and normalized_alias in normalized_sector:
                        gics = gics_name
                        break
        data.append({
            "Base":       raw_t,
            "Ticker":     raw_t + ".NS",
            "Sector":     gics or raw_s,
            "NSE Sector": raw_s,
        })
    return data

@st.cache_data(ttl=86400)
def get_nifty50_universe():
    try:
        r = requests.get(
            "https://en.wikipedia.org/wiki/NIFTY_50",
            headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        soup  = BeautifulSoup(r.text, "html.parser")
        table = _parse_wiki_table(soup, min_rows=30)
        if table is None:
            raise RuntimeError("Table not found")
        data = _extract_rows(table)
        if len(data) < 30:
            raise RuntimeError("Only {} rows".format(len(data)))
        return pd.DataFrame(data).drop_duplicates(subset=["Ticker"])
    except Exception as e:
        st.warning("Nifty 50 Wikipedia failed: {}. Using fallback.".format(e))
        fallback = [
            ("RELIANCE",   "Energy"),
            ("TCS",        "Information Technology"),
            ("HDFCBANK",   "Financials"),
            ("INFY",       "Information Technology"),
            ("ICICIBANK",  "Financials"),
            ("HINDUNILVR", "Consumer Staples"),
            ("ITC",        "Consumer Staples"),
            ("SBIN",       "Financials"),
            ("BHARTIARTL", "Communication Services"),
            ("LT",         "Industrials"),
            ("KOTAKBANK",  "Financials"),
            ("AXISBANK",   "Financials"),
            ("WIPRO",      "Information Technology"),
            ("HCLTECH",    "Information Technology"),
            ("ASIANPAINT", "Materials"),
            ("MARUTI",     "Consumer Discretionary"),
            ("BAJFINANCE", "Financials"),
            ("TITAN",      "Consumer Discretionary"),
            ("SUNPHARMA",  "Health Care"),
            ("ULTRACEMCO", "Materials"),
            ("NESTLEIND",  "Consumer Staples"),
            ("POWERGRID",  "Utilities"),
            ("NTPC",       "Utilities"),
            ("ONGC",       "Energy"),
            ("COALINDIA",  "Energy"),
            ("JSWSTEEL",   "Materials"),
            ("TATASTEEL",  "Materials"),
            ("HINDALCO",   "Materials"),
            ("ADANIENT",   "Industrials"),
            ("ADANIPORTS", "Industrials"),
            ("DIVISLAB",   "Health Care"),
            ("DRREDDY",    "Health Care"),
            ("CIPLA",      "Health Care"),
            ("TECHM",      "Information Technology"),
            ("LTIM",       "Information Technology"),
            ("INDUSINDBK", "Financials"),
            ("BAJAJFINSV", "Financials"),
            ("TATACONSUM", "Consumer Staples"),
            ("BRITANNIA",  "Consumer Staples"),
            ("TATAMOTORS", "Consumer Discretionary"),
            ("M&M",        "Consumer Discretionary"),
            ("HEROMOTOCO", "Consumer Discretionary"),
            ("BAJAJ-AUTO", "Consumer Discretionary"),
            ("EICHERMOT",  "Consumer Discretionary"),
            ("APOLLOHOSP", "Health Care"),
            ("GRASIM",     "Materials"),
            ("TATAPOWER",  "Utilities"),
            ("ZOMATO",     "Consumer Discretionary"),
            ("SHREECEM",   "Materials"),
            ("PIDILITIND", "Materials"),
        ]
        return pd.DataFrame([
            {"Base": b, "Ticker": b + ".NS", "Sector": s, "NSE Sector": s}
            for b, s in fallback])

@st.cache_data(ttl=86400)
def get_nifty500_universe():
    try:
        r = requests.get(
            "https://en.wikipedia.org/wiki/NIFTY_500",
            headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        soup  = BeautifulSoup(r.text, "html.parser")
        table = _parse_wiki_table(soup, min_rows=50)
        if table is None:
            raise RuntimeError("Table not found")
        data = _extract_rows(table)
        if len(data) < 50:
            raise RuntimeError("Only {} rows".format(len(data)))
        return pd.DataFrame(data).drop_duplicates(subset=["Ticker"])
    except Exception as e:
        st.warning("Nifty 500 Wikipedia failed: {}. Using extended fallback.".format(e))
        fallback = [
            ("RELIANCE",   "Energy"),   ("TCS",        "Information Technology"),
            ("HDFCBANK",   "Financials"), ("INFY",     "Information Technology"),
            ("ICICIBANK",  "Financials"), ("HINDUNILVR","Consumer Staples"),
            ("ITC",        "Consumer Staples"), ("SBIN","Financials"),
            ("BHARTIARTL", "Communication Services"), ("LT","Industrials"),
            ("KOTAKBANK",  "Financials"), ("AXISBANK",  "Financials"),
            ("WIPRO",      "Information Technology"), ("HCLTECH","Information Technology"),
            ("ASIANPAINT", "Materials"), ("MARUTI",    "Consumer Discretionary"),
            ("BAJFINANCE", "Financials"), ("TITAN",    "Consumer Discretionary"),
            ("SUNPHARMA",  "Health Care"), ("ULTRACEMCO","Materials"),
            ("NESTLEIND",  "Consumer Staples"), ("POWERGRID","Utilities"),
            ("NTPC",       "Utilities"), ("ONGC",      "Energy"),
            ("COALINDIA",  "Energy"), ("JSWSTEEL",     "Materials"),
            ("TATASTEEL",  "Materials"), ("HINDALCO",  "Materials"),
            ("GRASIM",     "Materials"), ("ADANIENT",  "Industrials"),
            ("ADANIPORTS", "Industrials"), ("DIVISLAB", "Health Care"),
            ("DRREDDY",    "Health Care"), ("CIPLA",   "Health Care"),
            ("APOLLOHOSP", "Health Care"), ("TORNTPHARM","Health Care"),
            ("TECHM",      "Information Technology"), ("MPHASIS","Information Technology"),
            ("PERSISTENT", "Information Technology"), ("LTIM","Information Technology"),
            ("INDUSINDBK", "Financials"), ("FEDERALBNK","Financials"),
            ("BANDHANBNK", "Financials"), ("IDFCFIRSTB","Financials"),
            ("BAJAJFINSV", "Financials"), ("LICHSGFIN", "Financials"),
            ("MUTHOOTFIN", "Financials"), ("CHOLAFIN",  "Financials"),
            ("TATACONSUM", "Consumer Staples"), ("BRITANNIA","Consumer Staples"),
            ("MARICO",     "Consumer Staples"), ("DABUR",  "Consumer Staples"),
            ("COLPAL",     "Consumer Staples"), ("GODREJCP","Consumer Staples"),
            ("TATAMOTORS", "Consumer Discretionary"), ("M&M","Consumer Discretionary"),
            ("HEROMOTOCO", "Consumer Discretionary"), ("BAJAJ-AUTO","Consumer Discretionary"),
            ("EICHERMOT",  "Consumer Discretionary"), ("TVSMOTOR","Consumer Discretionary"),
            ("VOLTAS",     "Consumer Discretionary"), ("HAVELLS","Consumer Discretionary"),
            ("DMART",      "Consumer Discretionary"), ("TRENT","Consumer Discretionary"),
            ("VEDL",       "Materials"), ("NMDC",      "Materials"),
            ("SAIL",       "Materials"), ("AMBUJACEM", "Materials"),
            ("ACC",        "Materials"), ("SHREECEM",  "Materials"),
            ("ZOMATO",     "Consumer Discretionary"), ("INDIGO","Industrials"),
            ("IRCTC",      "Industrials"), ("ABB",      "Industrials"),
            ("SIEMENS",    "Industrials"), ("BHEL",     "Industrials"),
            ("PIDILITIND", "Materials"), ("BERGEPAINT","Materials"),
            ("TATAPOWER",  "Utilities"), ("ADANIGREEN","Utilities"),
            ("TORNTPOWER", "Utilities"), ("BIOCON",    "Health Care"),
            ("AUROPHARMA", "Health Care"), ("LUPIN",   "Health Care"),
            ("GLENMARK",   "Health Care"), ("ALKEM",   "Health Care"),
        ]
        return pd.DataFrame([
            {"Base": b, "Ticker": b + ".NS", "Sector": s, "NSE Sector": s}
            for b, s in fallback])

# ─── Quarterly financial helpers ──────────────────────────────────────────────
def _quarterly_revenues(ticker_obj):
    for attr in ("quarterly_income_stmt", "quarterly_financials"):
        try:
            df = getattr(ticker_obj, attr)
            if df is None or df.empty:
                continue
            for label in ["Total Revenue", "Revenue", "Net Revenue", "Operating Revenue"]:
                matches = [r for r in df.index if label.lower() in str(r).lower()]
                if matches:
                    row  = df.loc[matches[0]]
                    cols = sorted(row.index, reverse=True)[:4]
                    vals = [safe_float(row[c]) for c in cols]
                    while len(vals) < 4:
                        vals.append(None)
                    return vals[:4]
        except Exception:
            pass
    return [None, None, None, None]

def _quarterly_eps(ticker_obj):
    for attr in ("quarterly_income_stmt", "quarterly_financials"):
        try:
            df = getattr(ticker_obj, attr)
            if df is None or df.empty:
                continue
            for label in ["Basic EPS", "Diluted EPS", "EPS"]:
                matches = [r for r in df.index if label.lower() in str(r).lower()]
                if matches:
                    row  = df.loc[matches[0]]
                    cols = sorted(row.index, reverse=True)
                    eps_r = safe_float(row[cols[0]]) if len(cols) > 0 else None
                    eps_o = safe_float(row[cols[3]]) if len(cols) > 3 else None
                    return eps_r, eps_o
        except Exception:
            pass
    return None, None

def _interest_coverage_from_financials(ticker_obj):
    for attr in ("income_stmt", "financials"):
        try:
            df = getattr(ticker_obj, attr)
            if df is None or df.empty:
                continue
            ebit_row = int_row = None
            for label in ["EBIT", "Operating Income"]:
                matches = [r for r in df.index if label.lower() in str(r).lower()]
                if matches:
                    ebit_row = df.loc[matches[0]]
                    break
            for label in ["Interest Expense", "Interest Expense Non Operating",
                          "Net Interest Income", "Interest And Debt Expense"]:
                matches = [r for r in df.index if label.lower() in str(r).lower()]
                if matches:
                    int_row = df.loc[matches[0]]
                    break
            if ebit_row is not None and int_row is not None:
                for col in sorted(ebit_row.index, reverse=True)[:2]:
                    ebit = safe_float(ebit_row[col])
                    iexp = safe_float(int_row[col])
                    if ebit is not None and iexp is not None and iexp != 0:
                        ic = ebit / abs(iexp)
                        if ic > 0:
                            return min(ic, 100.0)
        except Exception:
            pass
    return None

def _compute_true_roic(ticker_obj):
    try:
        qfin = None
        for attr in ("quarterly_income_stmt", "quarterly_financials"):
            df = getattr(ticker_obj, attr, None)
            if df is not None and not df.empty:
                qfin = df
                break
        bs = None
        for attr in ("quarterly_balance_sheet", "balance_sheet"):
            df = getattr(ticker_obj, attr, None)
            if df is not None and not df.empty:
                bs = df
                break
        if qfin is None or bs is None:
            return None

        op_inc_row = None
        for nm in ["Operating Income", "EBIT", "Ebit"]:
            matches = [r for r in qfin.index if nm.lower() in str(r).lower()]
            if matches:
                op_inc_row = matches[0]
                break
        if op_inc_row is None:
            return None
        op_inc_ttm = float(qfin.loc[op_inc_row].dropna().head(4).sum())

        eff_tax_rate = 0.25
        tax_row = pretax_row = None
        for nm in ["Tax Provision", "Income Tax Expense", "Tax Expense"]:
            matches = [r for r in qfin.index if nm.lower() in str(r).lower()]
            if matches:
                tax_row = matches[0]
                break
        for nm in ["Pretax Income", "Income Before Tax", "EBT"]:
            matches = [r for r in qfin.index if nm.lower() in str(r).lower()]
            if matches:
                pretax_row = matches[0]
                break
        if tax_row and pretax_row:
            tax_ttm    = float(qfin.loc[tax_row].dropna().head(4).sum())
            pretax_ttm = float(qfin.loc[pretax_row].dropna().head(4).sum())
            if pretax_ttm > 0 and tax_ttm >= 0:
                computed = tax_ttm / pretax_ttm
                if 0 < computed < 0.6:
                    eff_tax_rate = computed

        nopat = op_inc_ttm * (1 - eff_tax_rate)

        def _bs_val(names):
            for nm in names:
                matches = [r for r in bs.index if nm.lower() in str(r).lower()]
                if matches:
                    s = bs.loc[matches[0]].dropna()
                    if len(s) > 0:
                        return float(s.iloc[0])
            return None

        equity = _bs_val([
            "Total Stockholders Equity", "Stockholders Equity",
            "Common Stock Equity", "Total Equity Gross Minority Interest",
            "Stockholders Equity Including Minority Interest",
        ])
        debt = _bs_val([
            "Total Debt", "Net Debt", "Long Term Debt",
            "Long Term Debt And Capital Lease Obligation",
        ])
        cash = _bs_val([
            "Cash And Cash Equivalents",
            "Cash Cash Equivalents And Short Term Investments",
            "Cash Financial", "Cash And Short Term Investments",
        ])

        if equity is None or debt is None:
            return None

        cash_use         = cash if cash is not None else 0
        invested_capital = equity + debt - cash_use
        if invested_capital <= 0 or nopat == 0:
            return None

        roic = (nopat / invested_capital) * 100.0
        if -100 < roic < 200:
            return roic
    except Exception:
        pass
    return None

def _financial_statement(ticker_obj, quarterly_attrs, annual_attrs):
    for attr in quarterly_attrs:
        try:
            frame = getattr(ticker_obj, attr)
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                return frame, True
        except Exception:
            pass
    for attr in annual_attrs:
        try:
            frame = getattr(ticker_obj, attr)
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                return frame, False
        except Exception:
            pass
    return None, False

def _statement_values(frame, labels):
    if frame is None or frame.empty:
        return []
    for label in labels:
        matches = [
            name for name in frame.index
            if str(name).strip().lower() == label.lower()
        ]
        if not matches:
            matches = [
                name for name in frame.index
                if label.lower() in str(name).strip().lower()
            ]
        if not matches:
            continue
        row = frame.loc[matches[0]]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        try:
            columns = sorted(row.index, key=lambda col: pd.Timestamp(col), reverse=True)
        except (TypeError, ValueError):
            columns = list(row.index)
        return [value for col in columns if (value := safe_float(row[col])) is not None]
    return []

def _statement_period_total(values, quarterly, offset=0):
    period_count = 4 if quarterly else 1
    period = values[offset : offset + period_count]
    if len(period) < period_count:
        return None
    return float(sum(period))

def _yahoo_quality_inputs(ticker_obj, info, market_cap):
    income, income_quarterly = _financial_statement(
        ticker_obj,
        ("quarterly_income_stmt", "quarterly_financials"),
        ("income_stmt", "financials"),
    )
    cashflow, cashflow_quarterly = _financial_statement(
        ticker_obj,
        ("quarterly_cashflow", "quarterly_cash_flow"),
        ("cashflow", "cash_flow"),
    )
    balance, balance_quarterly = _financial_statement(
        ticker_obj,
        ("quarterly_balance_sheet", "quarterly_balancesheet"),
        ("balance_sheet", "balancesheet"),
    )

    income_offset = 4 if income_quarterly else 1
    net_values = _statement_values(
        income,
        ("Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"),
    )
    revenue_values = _statement_values(
        income, ("Total Revenue", "Revenue", "Net Revenue", "Operating Revenue")
    )
    gross_profit_values = _statement_values(income, ("Gross Profit",))
    net_income = _statement_period_total(net_values, income_quarterly)
    prior_net_income = _statement_period_total(
        net_values, income_quarterly, income_offset
    )
    revenue_ttm = _statement_period_total(revenue_values, income_quarterly)
    prior_revenue = _statement_period_total(
        revenue_values, income_quarterly, income_offset
    )
    gross_profit_ttm = _statement_period_total(
        gross_profit_values, income_quarterly
    )
    prior_gross_profit = _statement_period_total(
        gross_profit_values, income_quarterly, income_offset
    )

    ocf_values = _statement_values(
        cashflow,
        ("Operating Cash Flow", "Cash Flow from Continuing Operating Activities",
         "Net Cash Provided By Operating Activities", "Cash From Operations"),
    )
    capex_values = _statement_values(
        cashflow,
        ("Capital Expenditure", "Capital Expenditures", "Purchase Of PPE",
         "Purchases Of Property Plant And Equipment"),
    )
    ocf = _statement_period_total(ocf_values, cashflow_quarterly)
    capex = _statement_period_total(capex_values, cashflow_quarterly)
    if ocf is None:
        ocf = _extract_scalar(info, "operatingCashflow")
    fcf = _extract_scalar(info, "freeCashflow")
    if fcf is None and ocf is not None and capex is not None:
        fcf = ocf + capex
    if net_income is None:
        net_income = _extract_scalar(info, "netIncomeToCommon", "netIncome")

    balance_offset = 4 if balance_quarterly else 1
    assets_values = _statement_values(balance, ("Total Assets",))
    current_assets_values = _statement_values(balance, ("Current Assets",))
    current_liabilities_values = _statement_values(balance, ("Current Liabilities",))
    debt_values = _statement_values(
        balance,
        ("Long Term Debt", "Long Term Debt And Capital Lease Obligation", "Total Debt"),
    )
    shares_values = _statement_values(
        balance, ("Ordinary Shares Number", "Share Issued", "Common Stock Shares Outstanding")
    )
    assets_now = assets_values[0] if assets_values else _extract_scalar(info, "totalAssets")
    assets_prev = (
        assets_values[balance_offset]
        if len(assets_values) > balance_offset else None
    )
    debt_now = debt_values[0] if debt_values else None
    debt_prev = debt_values[balance_offset] if len(debt_values) > balance_offset else None
    current_assets_now = current_assets_values[0] if current_assets_values else None
    current_assets_prev = (
        current_assets_values[balance_offset]
        if len(current_assets_values) > balance_offset else None
    )
    current_liabilities_now = (
        current_liabilities_values[0] if current_liabilities_values else None
    )
    current_liabilities_prev = (
        current_liabilities_values[balance_offset]
        if len(current_liabilities_values) > balance_offset else None
    )
    current_ratio = _extract_scalar(info, "currentRatio")
    current_ratio_now = (
        current_assets_now / current_liabilities_now
        if current_assets_now is not None and current_liabilities_now
        else current_ratio
    )
    current_ratio_prev = (
        current_assets_prev / current_liabilities_prev
        if current_assets_prev is not None and current_liabilities_prev
        else None
    )

    gross_margin = decimal_to_pct(_extract_scalar(info, "grossMargins"))
    gross_margin_prev = None
    if gross_margin is None and revenue_ttm and gross_profit_ttm is not None:
        gross_margin = gross_profit_ttm / revenue_ttm * 100.0
    if prior_revenue and prior_gross_profit is not None:
        gross_margin_prev = prior_gross_profit / prior_revenue * 100.0

    roa = decimal_to_pct(_extract_scalar(info, "returnOnAssets"))
    if roa is None and net_income is not None and assets_now and assets_now > 0:
        avg_assets = (
            (assets_now + assets_prev) / 2.0
            if assets_prev is not None else assets_now
        )
        roa = net_income / avg_assets * 100.0
    roa_prev = None
    if prior_net_income is not None and assets_prev and assets_prev > 0:
        roa_prev = prior_net_income / assets_prev * 100.0

    div_yield = decimal_to_pct(_extract_scalar(info, "dividendYield"))
    ev_raw = _extract_scalar(info, "enterpriseValue")
    ebitda = _extract_scalar(info, "ebitda")
    total_revenue = _extract_scalar(info, "totalRevenue")
    ev_ebitda = _extract_scalar(info, "enterpriseToEbitda")
    ev_sales = _extract_scalar(info, "enterpriseToRevenue")
    if ev_ebitda is None and ev_raw is not None and ebitda and ebitda > 0:
        ev_ebitda = ev_raw / ebitda
    if ev_sales is None and ev_raw is not None and total_revenue and total_revenue > 0:
        ev_sales = ev_raw / total_revenue

    return {
        "roa_ttm": roa,
        "roa_prev": roa_prev,
        "ocf_ttm": ocf,
        "net_income_ttm": net_income,
        "total_assets_now": assets_now,
        "total_assets_prev": assets_prev,
        "lt_debt_ratio_now": debt_now / assets_now if debt_now is not None and assets_now else None,
        "lt_debt_ratio_prev": debt_prev / assets_prev if debt_prev is not None and assets_prev else None,
        "current_ratio_now": current_ratio_now,
        "current_ratio_prev": current_ratio_prev,
        "shares_now": _extract_scalar(info, "sharesOutstanding") or (shares_values[0] if shares_values else None),
        "shares_prev": shares_values[balance_offset] if len(shares_values) > balance_offset else None,
        "gross_margin_now": gross_margin,
        "gross_margin_prev": gross_margin_prev,
        "fcf_ttm": fcf,
        "fcf_yield_pct": fcf / market_cap * 100.0 if fcf is not None and market_cap and market_cap > 0 else None,
        "ev_raw": ev_raw,
        "ev_ebitda": ev_ebitda,
        "ev_sales": ev_sales,
        "div_yield": div_yield,
    }

# ─── Google Finance scraper ───────────────────────────────────────────────────
def _parse_gf_number(raw):
    """Parse Google Finance number strings: 1.23T, 4.56B, 78.9M, 12.34%, etc."""
    if not raw:
        return None
    raw = raw.strip().replace(",", "")
    raw = re.sub(r"[₹$€£\u20b9]", "", raw)
    multiplier = 1.0
    if raw.endswith("T"):   multiplier = 1e12; raw = raw[:-1]
    elif raw.endswith("B"): multiplier = 1e9;  raw = raw[:-1]
    elif raw.endswith("M"): multiplier = 1e6;  raw = raw[:-1]
    elif raw.endswith("K"): multiplier = 1e3;  raw = raw[:-1]
    elif raw.endswith("%"): raw = raw[:-1]
    try:
        return float(raw) * multiplier
    except ValueError:
        return None

GF_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://www.google.com/",
}

GF_LABEL_MAP = {
    "p/e ratio":          "pe",
    "price/earnings":     "pe",
    "forward p/e":        "fwd_pe",
    "fwd p/e":            "fwd_pe",
    "market cap":         "mc",
    "mkt cap":            "mc",
    "52-week high":       "hi52",
    "52 week high":       "hi52",
    "52-week low":        "lo52",
    "52 week low":        "lo52",
    "return on equity":   "roe",
    "roe":                "roe",
    "operating margin":   "op_margin",
    "net margin":         "net_margin",
    "eps growth":         "eps_growth",
    "earnings per share": "eps",
    "peg ratio":          "peg",
    "revenue growth":     "rev_growth",
    "beta":               "beta",
    "div yield":          "div_yield",
    "dividend yield":     "div_yield",
}

def _scrape_google_finance(base_ticker: str) -> dict:
    """
    Scrape Google Finance for a single NSE ticker.
    base_ticker = 'RELIANCE' (no .NS suffix).
    Returns dict with keys: price, pe, fwd_pe, mc, hi52, lo52,
                            roe, op_margin, peg, eps_growth, etc.
    """
    result = {}
    url = "https://www.google.com/finance/quote/{}:NSE".format(
        urllib.parse.quote(base_ticker))
    try:
        resp = requests.get(url, headers=GF_HEADERS, timeout=15)
        if resp.status_code != 200:
            return result
        soup = BeautifulSoup(resp.text, "html.parser")

        # ── Price ─────────────────────────────────────────────────────────
        price = None
        # Try data-last-price attribute first (most reliable)
        tag = soup.find(attrs={"data-last-price": True})
        if tag:
            try:
                price = float(tag["data-last-price"])
            except Exception:
                pass

        # Fallback: YMlKec fxKbKc class
        if price is None:
            for sel in ["div.YMlKec.fxKbKc", "div.YMlKec", "span.IsqQVc"]:
                tag = soup.select_one(sel)
                if tag:
                    raw = re.sub(r"[^\d.]", "", tag.get_text(strip=True).replace(",", ""))
                    try:
                        price = float(raw)
                        if price > 0:
                            break
                    except ValueError:
                        pass

        if price and price > 0:
            result["price"] = price

        # ── Stats table ───────────────────────────────────────────────────
        # Google Finance key stats are in paired label/value divs
        # Multiple class patterns used across different GF versions
        label_map = {}

        # Pattern 1: gyFHrc containers with mfs7Fc label + P6K39c value
        for div in soup.find_all("div", class_=re.compile(r"gyFHrc")):
            label_tag = div.find(class_=re.compile(r"mfs7Fc|NydbP|roXhBd"))
            value_tag = div.find(class_=re.compile(r"P6K39c|YMlKec|Hz4BAd"))
            if label_tag and value_tag:
                label = label_tag.get_text(strip=True).lower().strip()
                value = value_tag.get_text(strip=True)
                if label and value:
                    label_map[label] = value

        # Pattern 2: table rows with th/td
        for row in soup.find_all("tr"):
            cells = row.find_all(["th", "td"])
            if len(cells) == 2:
                label = cells[0].get_text(strip=True).lower().strip()
                value = cells[1].get_text(strip=True)
                if label and value and label not in label_map:
                    label_map[label] = value

        # Pattern 3: data-attrid spans (structured data)
        for span in soup.find_all(attrs={"data-attrid": True}):
            attrid = span.get("data-attrid", "").lower()
            value  = span.get_text(strip=True)
            if attrid and value:
                label_map[attrid] = value

        # Map labels to our keys
        for label, raw_val in label_map.items():
            for gf_key, our_key in GF_LABEL_MAP.items():
                if gf_key in label and our_key not in result:
                    parsed = _parse_gf_number(raw_val)
                    if parsed is not None:
                        result[our_key] = parsed
                    break

        # ── 52W range string "Lo – Hi" ────────────────────────────────────
        if "hi52" not in result or "lo52" not in result:
            for label, raw_val in label_map.items():
                if "52" in label:
                    for sep in ["–", "-", "—", "to"]:
                        if sep in raw_val:
                            parts = raw_val.split(sep, 1)
                            if len(parts) == 2:
                                lo = _parse_gf_number(parts[0].strip())
                                hi = _parse_gf_number(parts[1].strip())
                                if lo and hi and lo < hi:
                                    result["lo52"] = lo
                                    result["hi52"] = hi
                                    break
                    break

        # ── Normalise pct fields ──────────────────────────────────────────
        # Google Finance shows ROE/OpMargin as "12.34%" → already parsed as 12.34
        # But if value came as 0.1234 (decimal), convert it
        for k in ("roe", "op_margin", "net_margin", "eps_growth"):
            if k in result:
                v = result[k]
                if abs(v) < 5.0:   # looks like a decimal fraction
                    result[k] = v * 100.0

    except Exception:
        pass

    return result


@st.cache_data(ttl=900)
def fetch_google_finance_batch(base_tickers: tuple) -> dict:
    """
    Fetch Google Finance for a list of base tickers (no .NS suffix).
    Returns { base_ticker: {price, pe, fwd_pe, mc, ...} }
    15-min cache — shorter than yfinance because GF is scraped.
    """
    out  = {t: {} for t in base_tickers}
    tl   = list(base_tickers)
    prog = st.progress(0)
    stat = st.empty()

    for i, t in enumerate(tl):
        stat.text("Google Finance: {}/{} — {}...".format(i + 1, len(tl), t))
        out[t] = _scrape_google_finance(t)
        prog.progress((i + 1) / len(tl))
        time.sleep(0.4)   # polite — Google blocks aggressive scrapers

    prog.empty()
    stat.empty()
    return out

# ─── yfinance safe info fetch ─────────────────────────────────────────────────
def _get_yf_info_safe(ticker_obj) -> dict:
    """
    4-method cascade to get the richest possible info dict from yfinance.
    Returns {} if all methods fail.
    """
    # Method 1: .info (standard — richest when it works)
    try:
        info = ticker_obj.info
        if isinstance(info, dict) and len(info) > 5:
            return info
    except Exception:
        pass

    # Method 2: .get_info() (newer yfinance API)
    try:
        info = ticker_obj.get_info()
        if isinstance(info, dict) and len(info) > 5:
            return info
    except Exception:
        pass

    # Method 3: fast_info → synthetic dict (lightweight, always works)
    try:
        fi      = ticker_obj.fast_info
        info    = {}
        fi_map  = {
            "last_price":          "currentPrice",
            "previous_close":      "previousClose",
            "market_cap":          "marketCap",
            "fifty_two_week_high": "fiftyTwoWeekHigh",
            "fifty_two_week_low":  "fiftyTwoWeekLow",
            "pe_ratio":            "trailingPE",
            "forward_pe":          "forwardPE",
            "shares":              "sharesOutstanding",
        }
        for fi_attr, info_key in fi_map.items():
            val = getattr(fi, fi_attr, None)
            if val is not None:
                try:
                    info[info_key] = float(val)
                except Exception:
                    pass
        if len(info) >= 2:
            return info
    except Exception:
        pass

    # Method 4: history → price only (last resort)
    try:
        hist = ticker_obj.history(
            period="2d", interval="1d", auto_adjust=True, actions=False)
        if not hist.empty and "Close" in hist.columns:
            price = float(hist["Close"].dropna().iloc[-1])
            return {"currentPrice": price}
    except Exception:
        pass

    return {}

# ─── Merge yfinance + Google Finance ─────────────────────────────────────────
def _merge_fd(yf_data: dict, gf_data: dict) -> dict:
    """
    Merge yfinance (primary) and Google Finance (fallback) dicts.
    yfinance is always preferred when present.
    Google Finance fills any None/NaN/zero gaps.
    Internal _src_ keys track which source provided each field.
    """
    merged = dict(yf_data)

    fallback_fields = [
        "price", "mc", "hi52", "lo52",
        "pe", "fwd_pe", "peg",
        "roe", "op_margin", "eps_growth",
    ]

    for field in fallback_fields:
        yf_val = yf_data.get(field)
        gf_val = gf_data.get(field)
        yf_missing = (
            yf_val is None or
            (isinstance(yf_val, float) and (np.isnan(yf_val) or yf_val == 0))
        )
        if yf_missing and gf_val is not None:
            merged[field]             = gf_val
            merged["_src_" + field]   = "GFinance"

    return merged

# ─── Dual-source fundamentals fetch ──────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_yf_fundamentals(tickers: tuple) -> dict:
    """
    Stage 1 : yfinance (parallel, 4 workers per chunk of 10)
    Stage 2 : Google Finance for tickers missing ≥2 critical fields
    Stage 3 : Full Google Finance fallback if yfinance <30% price coverage
    Stage 4 : Merge best-of-both + build data_src audit string
    """
    out   = {t: {} for t in tickers}
    tl    = list(tickers)
    bases = [t.replace(".NS", "") for t in tl]

    # ── Stage 1: yfinance ─────────────────────────────────────────────────
    def one_yf(t):
        try:
            ticker_obj = yf.Ticker(t)
            info       = _get_yf_info_safe(ticker_obj)

            price  = _extract_scalar(info, "currentPrice", "regularMarketPrice", "previousClose")
            mc     = _extract_scalar(info, "marketCap")
            hi52   = _extract_scalar(info, "fiftyTwoWeekHigh")
            lo52   = _extract_scalar(info, "fiftyTwoWeekLow")
            pe     = _extract_scalar(info, "trailingPE")
            fwd_pe = _extract_scalar(info, "forwardPE")
            peg_yf = _extract_scalar(info, "pegRatio")

            roe      = decimal_to_pct(_extract_scalar(info, "returnOnEquity"))
            roic_roa = decimal_to_pct(_extract_scalar(info, "returnOnAssets"))
            om       = decimal_to_pct(_extract_scalar(info, "operatingMargins"))
            de_raw   = _extract_scalar(info, "debtToEquity")

            roic_true = _compute_true_roic(ticker_obj)
            roic      = roic_true if roic_true is not None else roic_roa

            ic = _interest_coverage_from_financials(ticker_obj)
            if ic is None:
                ebitda  = _extract_scalar(info, "ebitda")
                int_exp = _extract_scalar(info, "interestExpense")
                if ebitda and int_exp and int_exp != 0:
                    ic = min(abs(ebitda / int_exp), 100.0)

            eps_r, eps_o = _quarterly_eps(ticker_obj)
            earn_traj = eps_growth = None
            if eps_r is not None and eps_o is not None and abs(eps_o) > 0.001:
                raw        = (eps_r - eps_o) / abs(eps_o)
                earn_traj  = max(-1.0, min(1.0, raw / 2.0))
                eps_growth = raw * 100.0

            if earn_traj is None:
                eps_curr = _extract_scalar(info, "trailingEps")
                eps_fwd  = _extract_scalar(info, "forwardEps")
                if eps_curr and eps_fwd and abs(eps_curr) > 0.001:
                    raw        = (eps_fwd - eps_curr) / abs(eps_curr)
                    earn_traj  = max(-1.0, min(1.0, raw / 2.0))
                    eps_growth = raw * 100.0

            rev4 = _quarterly_revenues(ticker_obj)
            quality_inputs = _yahoo_quality_inputs(ticker_obj, info, mc)

            peg = peg_method = None
            if peg_yf and 0 < peg_yf <= 500:
                peg        = peg_yf
                peg_method = "Yahoo"
            else:
                pe_for_peg = fwd_pe or pe
                if eps_growth and pe_for_peg and float(eps_growth) >= MIN_GROWTH_PCT_FOR_PEG:
                    peg        = pe_for_peg / float(eps_growth)
                    peg_method = "Yahoo EPS growth"
            if peg and (peg <= 0 or peg > 500):
                peg = None

            return t, {
                "price":        price,
                "mc":           mc,
                "hi52":         hi52,
                "lo52":         lo52,
                "pe":           pe     if (pe     and 0 < pe     <= 10000) else None,
                "fwd_pe":       fwd_pe if (fwd_pe and 0 < fwd_pe <= 10000) else None,
                "peg":          peg,
                "peg_method":   peg_method or "—",
                "roe":          roe,
                "roic":         roic,
                "op_margin":    om,
                "int_coverage": ic,
                "debt_eq":      de_raw,
                "earn_traj":    earn_traj,
                "eps_growth":   eps_growth,
                "rev4":         rev4,
                **quality_inputs,
                "_roic_true":   roic_true,   # internal flag for source audit
                "_roic_roa":    roic_roa,
            }
        except Exception as e:
            print("YF ERROR {}: {}: {}".format(t, type(e).__name__, e))
            return t, {}

    CHUNK = 10; SLEEP = 0.5
    chunks = [tl[i:i+CHUNK] for i in range(0, len(tl), CHUNK)]
    prog   = st.progress(0)
    stat   = st.empty()
    yf_raw = {}

    for ci, chunk in enumerate(chunks):
        stat.text("yfinance: {}/{} tickers...".format(
            min(ci * CHUNK, len(tl)), len(tl)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for t, d in ex.map(one_yf, chunk):
                yf_raw[t] = d
        prog.progress((ci + 1) / len(chunks))
        if ci < len(chunks) - 1:
            time.sleep(SLEEP)
    prog.empty()
    stat.empty()

    # ── Stage 2: targeted Google Finance for weak tickers ─────────────────
    CRITICAL      = ["price", "pe", "mc"]
    needs_gf      = [
        t for t in tl
        if sum(1 for f in CRITICAL
               if yf_raw.get(t, {}).get(f) is not None) < 2
    ]

    # ── Stage 3: full GF fallback if yfinance coverage is catastrophic ────
    yf_has_price  = sum(1 for t in tl if yf_raw.get(t, {}).get("price") is not None)
    full_gf_mode  = (yf_has_price < len(tl) * 0.30 and len(tl) > 0)

    gf_raw = {}
    if full_gf_mode:
        st.warning(
            "yfinance returned price for only {}/{} tickers ({:.0f}%). "
            "Running full Google Finance fetch for all {} tickers...".format(
                yf_has_price, len(tl),
                yf_has_price / len(tl) * 100 if len(tl) > 0 else 0,
                len(tl)))
        gf_batch = fetch_google_finance_batch(tuple(bases))
        gf_raw   = {b + ".NS": v for b, v in gf_batch.items()}

    elif needs_gf:
        st.info(
            "ℹ️ yfinance missing critical data for {} ticker(s). "
            "Fetching from Google Finance...".format(len(needs_gf)))
        needs_bases = [t.replace(".NS", "") for t in needs_gf]
        gf_batch    = fetch_google_finance_batch(tuple(needs_bases))
        gf_raw      = {b + ".NS": v for b, v in gf_batch.items()}

    # ── Stage 4: merge + build data_src audit ─────────────────────────────
    for t in tl:
        yf_d   = yf_raw.get(t, {})
        gf_d   = gf_raw.get(t, {})
        merged = _merge_fd(yf_d, gf_d)

        # Build data_src audit string
        parts = []

        def _src_tag(field, label):
            if merged.get(field) is not None:
                src = merged.get("_src_" + field, "Yahoo")
                parts.append("{}:{}".format(label, src))

        _src_tag("pe",    "PE")
        _src_tag("fwd_pe","FwdPE")

        if merged.get("peg") is not None:
            pm  = merged.get("peg_method", "Yahoo")
            src = merged.get("_src_peg", "Yahoo")
            parts.append("PEG:{}({})".format(src, pm))

        if merged.get("_roic_true") is not None:
            parts.append("ROIC:Computed")
        elif merged.get("_roic_roa") is not None:
            parts.append("ROIC:ROA-proxy")
        elif merged.get("roic") is not None:
            parts.append("ROIC:GFinance")

        _src_tag("int_coverage", "IC")

        if merged.get("earn_traj") is not None:
            parts.append("ET:Yahoo")

        merged["data_src"] = " | ".join(parts) if parts else (
            "GFinance" if gf_d else "Yahoo")

        # Strip internal keys before storing
        merged = {k: v for k, v in merged.items()
                  if not k.startswith("_")}
        out[t] = merged

    return out

# ─── Momentum ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_nifty_3mo_return():
    for ticker in ("^CRSLDX", "^NSEI"):
        try:
            history = yf.Ticker(ticker).history(
                period="12mo", interval="1d", auto_adjust=True, actions=False
            )
            if history is None or history.empty or "Close" not in history:
                continue
            closes = to_num(history["Close"]).dropna()
            monthly = closes.resample("ME").last().dropna()
            if len(monthly) < 4:
                continue
            price_now = safe_float(monthly.iloc[-1])
            price_3mo = safe_float(monthly.iloc[-4])
            if price_now is not None and price_3mo is not None and price_3mo > 0:
                return (price_now / price_3mo - 1.0) * 100.0
        except Exception:
            continue
    return None

def compute_elite_momentum(monthly, closes, price, hi52, nifty_3mo=None):
    components = {
        "skip_month_raw": None,
        "hi52_proximity": None,
        "vs_ma200": None,
        "rel_strength_nifty": None,
    }
    price = safe_float(price)
    hi52 = safe_float(hi52)
    if monthly is None or len(monthly) < 2 or price is None or price <= 0:
        return None, components
    price_monthly = safe_float(monthly.iloc[-1])
    if price_monthly is None or price_monthly <= 0:
        return None, components

    def monthly_return(months):
        index = -(months + 1)
        if abs(index) > len(monthly):
            return None
        previous = safe_float(monthly.iloc[index])
        return (
            (price_monthly / previous - 1.0) * 100.0
            if previous is not None and previous > 0 else None
        )

    ret_1mo, ret_3mo, ret_6mo = (
        monthly_return(months) for months in (1, 3, 6)
    )
    daily_returns = to_num(closes).pct_change().dropna().tail(90)
    trailing_vol = (
        float(daily_returns.std() * np.sqrt(252) * 100.0)
        if len(daily_returns) >= 15 else None
    )
    skip_month = None
    if ret_6mo is not None and ret_1mo is not None:
        skip_raw = ret_6mo - ret_1mo
        scaled = skip_raw / trailing_vol if trailing_vol and trailing_vol > 0 else skip_raw
        skip_month = float(np.clip(scaled / 2.0, -1.0, 1.0))
    components["skip_month_raw"] = skip_month

    if hi52 is not None and hi52 > 0:
        components["hi52_proximity"] = float(
            np.clip(1.0 + (price - hi52) / hi52 / 0.30, 0.0, 1.0)
        )

    close_values = to_num(closes).dropna()
    if len(close_values) >= 200:
        moving_average = float(close_values.tail(200).mean())
        if moving_average > 0:
            components["vs_ma200"] = float(
                np.clip((price - moving_average) / moving_average / 0.30, -1.0, 1.0)
            )
    elif len(close_values) >= 50:
        moving_average = float(close_values.tail(50).mean())
        if moving_average > 0:
            components["vs_ma200"] = float(
                np.clip((price - moving_average) / moving_average / 0.20, -1.0, 1.0)
            )

    if nifty_3mo is not None and ret_3mo is not None:
        components["rel_strength_nifty"] = float(
            np.clip((ret_3mo - nifty_3mo) / 20.0, -1.0, 1.0)
        )
    weights = (
        ("skip_month_raw", 0.40),
        ("hi52_proximity", 0.25),
        ("vs_ma200", 0.20),
        ("rel_strength_nifty", 0.15),
    )
    available_weight = sum(
        weight for key, weight in weights if components[key] is not None
    )
    if available_weight == 0:
        return None, components
    composite = sum(
        components[key] * weight
        for key, weight in weights if components[key] is not None
    ) / available_weight
    return float(composite), components

@st.cache_data(ttl=3600)
def fetch_momentum_batch(tickers):
    """Fetch momentum metrics using a bulk Yahoo Finance download.

    Bulk download is far more reliable than per-ticker history calls and avoids
    Yahoo's per-ticker rate limits. Falls back to single-ticker history only when
    a ticker is missing from the bulk result.
    """
    tl  = list(tickers)
    out = {t: {} for t in tl}
    if not tl:
        return out
    nifty_3mo = fetch_nifty_3mo_return()

    # One bulk call for ~1 year of daily closes for all tickers.
    bulk = None
    try:
        bulk = yf.download(
            tickers=" ".join(tl),
            period="1y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception:
        bulk = None

    is_multi = False
    if bulk is not None and not bulk.empty and isinstance(bulk.columns, pd.MultiIndex):
        is_multi = True

    def _close_series(t):
        """Return a clean daily close Series for ticker t from the bulk download."""
        if bulk is None or bulk.empty:
            return None
        try:
            if len(tl) == 1:
                close = bulk.get("Close")
            elif is_multi:
                if t not in bulk.columns.get_level_values(0):
                    return None
                close = bulk[t].get("Close")
            else:
                close = bulk.get("Close")
            if close is None or close.empty:
                return None
            s = to_num(close).dropna()
            return s if len(s) >= 2 else None
        except Exception:
            return None

    def _process_single(t):
        s = _close_series(t)
        if s is None or len(s) < 22:
            # Per-ticker fallback if the bulk download omitted this ticker.
            try:
                s = yf.Ticker(t).history(
                    period="1y", interval="1d",
                    auto_adjust=True, actions=False)["Close"]
                s = to_num(s).dropna()
            except Exception:
                return t, {}
        if s is None or len(s) < 22:
            return t, {}

        px_now = float(s.iloc[-1])
        hi52, lo52 = float(s.max()), float(s.min())
        monthly = s.resample("ME").last().dropna()

        def ret_mo(months):
            idx = -(months + 1)
            if abs(idx) > len(monthly):
                return None
            previous = float(monthly.iloc[idx])
            return (
                (float(monthly.iloc[-1]) / previous - 1.0) * 100.0
                if previous > 0 else None
            )

        r1, r3, r6 = (ret_mo(months) for months in (1, 3, 6))
        daily_returns = s.pct_change().dropna().tail(90)
        trailing_vol = (
            float(daily_returns.std() * np.sqrt(252) * 100.0)
            if len(daily_returns) >= 15 else None
        )
        mom, components = compute_elite_momentum(
            monthly, s, px_now, hi52, nifty_3mo
        )

        return t, {
            "price": px_now,
            "hi52": hi52,
            "lo52": lo52,
            "ret_1mo": r1,
            "ret_3mo": r3,
            "ret_6mo": r6,
            "trailing_vol": trailing_vol,
            "momentum_score": mom,
            **components,
        }

    CHUNK = 20
    prog = st.progress(0)
    stat = st.empty()
    for i, t in enumerate(tl):
        if i % CHUNK == 0:
            stat.text("Fetching momentum: {}/{} tickers...".format(i, len(tl)))
            prog.progress(min(1.0, i / len(tl)))
        t_res, d = _process_single(t)
        out[t_res] = d
    prog.empty()
    stat.empty()
    return out

# ─── Elite scoring ────────────────────────────────────────────────────────────
def winsorise(series: pd.Series, lower=0.01, upper=0.99) -> pd.Series:
    series = to_num(series)
    valid = series.dropna()
    if valid.empty:
        return series.copy()
    return series.clip(lower=valid.quantile(lower), upper=valid.quantile(upper))

def mad_zscore(series: pd.Series) -> pd.Series:
    series = to_num(series)
    valid = series.dropna()
    if valid.empty:
        return pd.Series(0.0, index=series.index)
    median = valid.median()
    mad = (valid - median).abs().median()
    if mad == 0:
        return pd.Series(0.0, index=series.index)
    return (series - median) / (1.4826 * mad)

def elite_factor_score(series: pd.Series, ascending=True) -> pd.Series:
    series = to_num(series)
    if series.dropna().empty:
        return pd.Series(0.0, index=series.index)
    winsorized = winsorise(series.copy())
    if ascending:
        winsorized = -winsorized
    z_score = mad_zscore(winsorized).clip(-3.0, 3.0)
    z_min, z_max = z_score.min(), z_score.max()
    scaled = (
        (z_score - z_min) / (z_max - z_min) * 100.0
        if z_max > z_min else pd.Series(50.0, index=series.index)
    )
    return scaled.fillna(0.0)

def missing_factor_penalty(row, factor_cols):
    missing = sum(1 for col in factor_cols if pd.isna(row.get(col)))
    if missing >= 3:
        return 0.70
    if missing == 2:
        return 0.85
    if missing == 1:
        return 0.95
    return 1.00

def compute_piotroski_fscore(data: dict) -> tuple:
    score = 0
    components = {}
    roa = sf(data.get("roa_ttm"))
    ocf = sf(data.get("ocf_ttm"))
    net_income = sf(data.get("net_income_ttm"))

    p1 = int(roa is not None and roa > 0)
    components["P1_ROA_pos"] = p1
    score += p1
    p2 = int(ocf is not None and ocf > 0)
    components["P2_OCF_pos"] = p2
    score += p2

    roa_prev = sf(data.get("roa_prev"))
    p3 = int(roa is not None and roa_prev is not None and roa > roa_prev)
    components["P3_ROA_improving"] = p3
    score += p3
    p4 = int(ocf is not None and net_income is not None and ocf > net_income)
    components["P4_accruals_ok"] = p4
    score += p4

    debt_now = sf(data.get("lt_debt_ratio_now"))
    debt_prev = sf(data.get("lt_debt_ratio_prev"))
    l1 = int(debt_now is not None and debt_prev is not None and debt_now < debt_prev)
    components["L1_leverage_down"] = l1
    score += l1
    ratio_now = sf(data.get("current_ratio_now"))
    ratio_prev = sf(data.get("current_ratio_prev"))
    l2 = int(ratio_now is not None and ratio_prev is not None and ratio_now > ratio_prev)
    components["L2_liquidity_up"] = l2
    score += l2
    shares_now = sf(data.get("shares_now"))
    shares_prev = sf(data.get("shares_prev"))
    l3 = int(
        shares_now is not None and shares_prev is not None
        and shares_now <= shares_prev * 1.02
    )
    components["L3_no_dilution"] = l3
    score += l3

    margin_now = sf(data.get("gross_margin_now"))
    margin_prev = sf(data.get("gross_margin_prev"))
    o1 = int(
        margin_now is not None and margin_prev is not None
        and margin_now > margin_prev
    )
    components["O1_gross_margin_up"] = o1
    score += o1
    revenue_growth = sf(data.get("rev_growth_pct"))
    o2 = int(revenue_growth is not None and revenue_growth > 0)
    components["O2_asset_turn_up"] = o2
    score += o2
    return score, components

def compute_sloan_ratio(net_income, ocf, total_assets_now, total_assets_prev):
    values = [sf(value) for value in (net_income, ocf, total_assets_now, total_assets_prev)]
    if any(value is None for value in values):
        return None
    net_income, ocf, assets_now, assets_prev = values
    average_assets = (assets_now + assets_prev) / 2.0
    if average_assets <= 0:
        return None
    return (net_income - ocf) / average_assets

def compute_quality_score_elite(
    roic, roe, int_coverage, op_margin,
    gross_margin_now=None, gross_margin_prev=None,
    fcf_ni_ratio=None, piotroski_f=None, sloan_ratio=None, sector=None,
):
    roic, roe, int_coverage, op_margin = map(
        sf, (roic, roe, int_coverage, op_margin)
    )
    gross_margin_now, gross_margin_prev, piotroski_f, sloan_ratio = map(
        sf, (gross_margin_now, gross_margin_prev, piotroski_f, sloan_ratio)
    )
    profitability = (
        roe if sector in ROE_PRIMARY_SECTORS
        else (roic if roic is not None else roe)
    )
    if profitability is not None:
        score = (
            min(100.0, np.log1p(profitability) / np.log1p(30.0) * 100.0)
            if profitability > 0 else 0.0
        )
    else:
        score = 0.0
    scores = [score]
    weights = [0.25]

    scores.append(
        min(100.0, max(0.0, int_coverage / 10.0 * 100.0))
        if int_coverage is not None else 0.0
    )
    weights.append(0.15)
    if sector not in ROE_PRIMARY_SECTORS:
        scores.append(
            min(100.0, max(0.0, op_margin / 40.0 * 100.0))
            if op_margin is not None else 0.0
        )
        weights.append(0.15)
    if gross_margin_now is not None:
        gross_score = min(100.0, max(0.0, gross_margin_now / 60.0 * 100.0))
        if gross_margin_prev and gross_margin_now > gross_margin_prev:
            gross_score = min(100.0, gross_score * 1.10)
        scores.append(gross_score)
    else:
        scores.append(0.0)
    weights.append(0.20)
    scores.append(
        piotroski_f / 9.0 * 100.0 if piotroski_f is not None else 0.0
    )
    weights.append(0.15)
    if sloan_ratio is not None:
        clipped_sloan = max(-0.15, min(0.05, sloan_ratio))
        scores.append((0.05 - clipped_sloan) / 0.20 * 100.0)
    else:
        scores.append(0.0)
    weights.append(0.10)
    total_weight = sum(weights)
    return sum(value * weight for value, weight in zip(scores, weights)) / total_weight

def compute_valuation_subscore(eligible: pd.DataFrame) -> pd.Series:
    eligible = eligible.copy()
    for column in ("FCF Yield%", "EV/EBITDA", "Fwd P/E", "P/E"):
        if column not in eligible:
            eligible[column] = np.nan
        eligible[column] = to_num(eligible[column])
    scores = pd.DataFrame(index=eligible.index)
    weights = []
    if eligible["FCF Yield%"].notna().sum() >= 5:
        scores["fcf"] = elite_factor_score(eligible["FCF Yield%"], ascending=False)
        weights.append(("fcf", 0.40))
    if eligible["EV/EBITDA"].notna().sum() >= 5:
        scores["evebitda"] = elite_factor_score(eligible["EV/EBITDA"], ascending=True)
        weights.append(("evebitda", 0.35))
    pe_input = eligible["Fwd P/E"].fillna(eligible["P/E"])
    if pe_input.notna().sum() >= 5:
        scores["pe"] = elite_factor_score(pe_input, ascending=True)
        weights.append(("pe", 0.25))
    if not weights:
        return pd.Series(50.0, index=eligible.index)
    total_weight = sum(weight for _, weight in weights)
    composite = sum(
        scores[name] * (weight / total_weight)
        for name, weight in weights if name in scores.columns
    )
    return composite.fillna(0.0)

def compute_rank_by_sector(scr):
    scr = scr.copy()
    if "Sector" not in scr:
        scr["Sector"] = "Unknown"
    if "Eligible" not in scr:
        scr["Eligible"] = True
    for column in (
        "P/E", "Fwd P/E", "PEG", "Quality Score", "Earn Traj",
        "FCF Yield%", "EV/EBITDA", "Momentum Score",
    ):
        if column not in scr:
            scr[column] = np.nan
        scr[column] = to_num(scr[column])
    scr["Eligible"] = scr["Eligible"].fillna(False).astype(bool)
    scr["Score"] = np.nan
    scr["Rank"] = np.nan

    for sector in scr["Sector"].dropna().unique():
        eligible = scr.loc[
            (scr["Sector"] == sector) & scr["Eligible"]
        ].copy()
        if eligible.empty:
            continue
        weights = SECTOR_FACTOR_WEIGHTS.get(sector, DEFAULT_FACTOR_WEIGHTS)
        eligible["_valuation"] = compute_valuation_subscore(eligible)
        eligible["_peg"] = elite_factor_score(eligible["PEG"], ascending=True)
        eligible["_s_mom"] = elite_factor_score(
            eligible["Momentum Score"], ascending=False
        )
        eligible["_earn_traj"] = elite_factor_score(
            eligible["Earn Traj"], ascending=False
        )
        quality = eligible["Quality Score"]
        q_min, q_max = quality.min(), quality.max()
        eligible["_quality"] = (
            (quality - q_min) / (q_max - q_min) * 100.0
            if pd.notna(q_min) and pd.notna(q_max) and q_max > q_min
            else quality.fillna(0.0)
        ).fillna(0.0)
        raw = (
            weights["valuation"] * eligible["_valuation"]
            + weights["quality"] * eligible["_quality"]
            + weights["peg"] * eligible["_peg"]
            + weights["earn_traj"] * eligible["_earn_traj"]
            + weights["momentum"] * eligible["_s_mom"]
        )
        factors = ["P/E", "PEG", "Quality Score", "Earn Traj", "Momentum Score"]
        raw *= eligible.apply(
            lambda row: missing_factor_penalty(row, factors), axis=1
        )
        eligible["Score"] = raw
        eligible = eligible.sort_values("Score", ascending=False)
        eligible["Rank"] = range(1, len(eligible) + 1)
        scr.loc[eligible.index, "Score"] = eligible["Score"]
        scr.loc[eligible.index, "Rank"] = eligible["Rank"]
    return scr

def compute_conviction_scores_elite(scr: pd.DataFrame) -> pd.DataFrame:
    scr = scr.copy()
    if "Sector" not in scr:
        scr["Sector"] = "Unknown"
    for column in (
        "P/E", "Fwd P/E", "PEG", "Quality Score", "Earn Traj",
        "Momentum Score", "Score",
    ):
        if column not in scr:
            scr[column] = np.nan
        scr[column] = to_num(scr[column])
    for column in ("Piotroski F", "Sloan Ratio"):
        if column not in scr:
            scr[column] = np.nan
        scr[column] = to_num(scr[column])
    key_factors = [
        "P/E", "Fwd P/E", "PEG", "Quality Score", "Momentum Score", "Earn Traj"
    ]
    scr["_completeness"] = scr[key_factors].notna().sum(axis=1) / len(key_factors)
    sector_medians = scr.groupby("Sector")["P/E"].median()
    scr["_sector_med_pe"] = scr["Sector"].map(sector_medians)

    def signal_agreement(row):
        signals = []
        pe, median = row.get("P/E"), row.get("_sector_med_pe")
        if pd.notna(pe) and pd.notna(median) and median > 0:
            signals.append(
                1.0 if pe < median * 0.9 else (-1.0 if pe > median * 1.1 else 0.0)
            )
        momentum = row.get("Momentum Score")
        if pd.notna(momentum):
            signals.append(float(np.clip(float(momentum), -1.0, 1.0)))
        earnings = row.get("Earn Traj")
        if pd.notna(earnings):
            signals.append(float(earnings))
        return (
            float(np.clip(1.0 - float(np.std(signals)) / 1.5, 0.0, 1.0))
            if len(signals) >= 2 else 0.5
        )

    scr["_signal_agreement"] = scr.apply(signal_agreement, axis=1)

    def anomaly_multiplier(row):
        multiplier = 1.0
        piotroski = row.get("Piotroski F")
        if pd.notna(piotroski) and float(piotroski) <= 2:
            multiplier *= 0.70
        sloan = row.get("Sloan Ratio")
        if pd.notna(sloan) and float(sloan) > SLOAN_ACCRUALS_THRESHOLD:
            multiplier *= 0.85
        return multiplier

    scr["_anomaly_mult"] = scr.apply(anomaly_multiplier, axis=1)
    raw_conviction = (
        scr["Score"]
        * (0.5 + 0.5 * scr["_completeness"])
        * (0.7 + 0.3 * scr["_signal_agreement"])
        * scr["_anomaly_mult"]
    )
    minimum, maximum = raw_conviction.min(), raw_conviction.max()
    scr["Conviction Score"] = (
        (raw_conviction - minimum) / (maximum - minimum) * 100.0
        if pd.notna(minimum) and pd.notna(maximum) and maximum > minimum
        else pd.Series(50.0, index=scr.index)
    )
    return scr.drop(
        columns=["_completeness", "_signal_agreement", "_anomaly_mult", "_sector_med_pe"]
    )

def compute_cross_sectional_scores(scr: pd.DataFrame) -> pd.DataFrame:
    scr = scr.copy()
    for column in (
        "Fwd P/E", "P/E", "Quality Score", "PEG", "Earn Traj", "Momentum Score"
    ):
        if column not in scr:
            scr[column] = np.nan
        scr[column] = to_num(scr[column])
    cross_sectional = (
        0.25 * elite_factor_score(
            scr["Fwd P/E"].fillna(scr["P/E"]), ascending=True
        )
        + 0.25 * elite_factor_score(scr["Quality Score"], ascending=False)
        + 0.20 * elite_factor_score(scr["PEG"], ascending=True)
        + 0.15 * elite_factor_score(scr["Earn Traj"], ascending=False)
        + 0.15 * elite_factor_score(scr["Momentum Score"], ascending=False)
    )
    minimum, maximum = cross_sectional.min(), cross_sectional.max()
    scr["CS Score"] = (
        (cross_sectional - minimum) / (maximum - minimum) * 100.0
        if pd.notna(minimum) and pd.notna(maximum) and maximum > minimum
        else pd.Series(50.0, index=scr.index)
    )
    return scr

def compute_quality_score(roic, roe, int_coverage, op_margin, sector=None, **kwargs):
    return compute_quality_score_elite(
        roic, roe, int_coverage, op_margin, sector=sector, **kwargs
    )

def compute_conviction_scores(scr):
    return compute_conviction_scores_elite(scr)

def _sector_quality_thresholds(sector):
    return SECTOR_QUALITY_THRESHOLDS.get(sector, QUALITY_THRESHOLDS)

def quality_flag(roic, roe, ic, om, sloan_ratio=None, sector=None):
    flags = []
    thresholds = _sector_quality_thresholds(sector)
    profitability = (
        roe if sector in ROE_PRIMARY_SECTORS
        else (roic if roic is not None and not pd.isna(roic) else roe)
    )
    label = "ROE" if sector in ROE_PRIMARY_SECTORS else (
        "ROIC" if roic is not None and not pd.isna(roic) else "ROE"
    )
    if profitability is not None and not pd.isna(profitability):
        if float(profitability) < thresholds["roic_min"]:
            flags.append(f"{label}<{thresholds['roic_min']:.0f}%")
    if ic is not None and not pd.isna(ic) and float(ic) < thresholds["int_coverage_min"]:
        flags.append(f"IntCov<{thresholds['int_coverage_min']:.0f}x")
    if sector not in ROE_PRIMARY_SECTORS:
        if om is not None and not pd.isna(om) and float(om) < thresholds["op_margin_min"]:
            flags.append(f"Margin<{thresholds['op_margin_min']:.0f}%")
    if (
        sloan_ratio is not None and not pd.isna(sloan_ratio)
        and float(sloan_ratio) > SLOAN_ACCRUALS_THRESHOLD
    ):
        flags.append("HighAccruals")
    return ", ".join(flags) if flags else "Pass"

# ─── Build screener table ─────────────────────────────────────────────────────
def build_screener_table(universe_df, yf_fundamentals, momentum_map):
    rows = []
    for _, r in universe_df.iterrows():
        t = r["Ticker"]
        base = r["Base"]
        sec = r["Sector"]
        fd = yf_fundamentals.get(t, {})
        mom = momentum_map.get(t, {})

        price = to_num(mom.get("price"))
        if pd.isna(price):
            price = to_num(fd.get("price"))
        mc = to_num(fd.get("mc"))
        hi52 = to_num(mom.get("hi52"))
        lo52 = to_num(mom.get("lo52"))
        if pd.isna(hi52):
            hi52 = to_num(fd.get("hi52"))
        if pd.isna(lo52):
            lo52 = to_num(fd.get("lo52"))
        pe = to_num(fd.get("pe"))
        fwd_pe = to_num(fd.get("fwd_pe"))
        peg = to_num(fd.get("peg"))
        roic = to_num(fd.get("roic"))
        roe = to_num(fd.get("roe"))
        ic = to_num(fd.get("int_coverage"))
        op_margin = to_num(fd.get("op_margin"))
        debt_equity = to_num(fd.get("debt_eq"))
        earn_traj = to_num(fd.get("earn_traj"))

        pos52 = np.nan
        if pd.notna(price) and pd.notna(hi52) and pd.notna(lo52) and hi52 != lo52:
            pos52 = float(np.clip((price - lo52) / (hi52 - lo52) * 100.0, 0.0, 105.0))

        rev4 = fd.get("rev4", [None] * 4)
        rq1, rq2, rq3, rq4 = [to_num(value) for value in rev4]
        growth = to_num(revenue_growth_pct_cagr([rq1, rq2, rq3, rq4]))

        financials = dict(fd)
        financials["rev_growth_pct"] = sf(growth)
        piotroski_f, _ = compute_piotroski_fscore(financials)
        sloan_ratio = compute_sloan_ratio(
            fd.get("net_income_ttm"),
            fd.get("ocf_ttm"),
            fd.get("total_assets_now"),
            fd.get("total_assets_prev"),
        )
        fcf_ttm = sf(fd.get("fcf_ttm"))
        net_income = sf(fd.get("net_income_ttm"))
        fcf_ni_ratio = (
            fcf_ttm / net_income
            if fcf_ttm is not None and net_income not in (None, 0) else None
        )
        fcf_yield = sf(fd.get("fcf_yield_pct"))
        if fcf_yield is None and fcf_ttm is not None and sf(mc) not in (None, 0):
            fcf_yield = fcf_ttm / sf(mc) * 100.0

        gross_margin_now = sf(fd.get("gross_margin_now"))
        gross_margin_prev = sf(fd.get("gross_margin_prev"))
        quality_score = compute_quality_score_elite(
            roic, roe, ic, op_margin,
            gross_margin_now=gross_margin_now,
            gross_margin_prev=gross_margin_prev,
            fcf_ni_ratio=fcf_ni_ratio,
            piotroski_f=piotroski_f,
            sloan_ratio=sloan_ratio,
            sector=sec,
        )

        ret_1mo = to_num(mom.get("ret_1mo"))
        ret_3mo = to_num(mom.get("ret_3mo"))
        ret_6mo = to_num(mom.get("ret_6mo"))
        momentum_score = to_num(mom.get("momentum_score"))
        trailing_vol = to_num(mom.get("trailing_vol"))

        def to_lcr(v):
            return float(v) / 1e12 if pd.notna(v) else None

        def to_tcr(v):
            return float(v) / 1e11 if pd.notna(v) else None

        rows.append({
            "Ticker": base,
            "YF Ticker": t,
            "Sector": sec,
            "Price (Rs)": price,
            COL_MC: to_lcr(mc),
            "Mkt Cap Raw": mc,
            "P/E": pe,
            "Fwd P/E": fwd_pe,
            "PEG": peg,
            "PEG Method": fd.get("peg_method", "—"),
            "Earn Traj": earn_traj,
            "52W Pos%": to_num(pos52),
            "ROIC%": roic,
            "ROE%": roe,
            "Int Coverage": ic,
            "Op Margin%": op_margin,
            "Debt/Eq": debt_equity,
            "Quality Score": to_num(quality_score),
            "Momentum Score": momentum_score,
            "Skip Mo": to_num(mom.get("skip_month_raw")),
            "52W Prox": to_num(mom.get("hi52_proximity")),
            "vs MA200": to_num(mom.get("vs_ma200")),
            "Rel Str Nifty": to_num(mom.get("rel_strength_nifty")),
            "Ret 1Mo%": ret_1mo,
            "Ret 3Mo%": ret_3mo,
            "Ret 6Mo%": ret_6mo,
            "Trailing Vol%": trailing_vol,
            "Eligible": True,
            "Data Sources": fd.get("data_src", "Yahoo"),
            COL_RQ1: to_tcr(rq1),
            COL_RQ2: to_tcr(rq2),
            COL_RQ3: to_tcr(rq3),
            COL_RQ4: to_tcr(rq4),
            "Rev Growth% (CAGR)": growth,
            "EV/EBITDA": to_num(fd.get("ev_ebitda")),
            "FCF Yield%": to_num(fcf_yield),
            "EV/Sales": to_num(fd.get("ev_sales")),
            "Div Yield%": to_num(fd.get("div_yield")),
            "Piotroski F": to_num(piotroski_f),
            "Sloan Ratio": to_num(sloan_ratio),
            "FCF/NI Ratio": to_num(fcf_ni_ratio),
        })

    scr = pd.DataFrame(rows)
    if scr.empty:
        return scr

    total_mc = scr["Mkt Cap Raw"].sum()
    scr["MC% of Index"] = (
        scr["Mkt Cap Raw"] / total_mc * 100.0 if total_mc > 0 else None)

    num_cols = [
        "Price (Rs)", COL_MC, "P/E", "Fwd P/E", "PEG", "52W Pos%",
        "ROIC%", "ROE%", "Int Coverage", "Op Margin%", "Debt/Eq",
        "Quality Score", "Earn Traj", "Momentum Score",
        "Skip Mo", "52W Prox", "vs MA200", "Rel Str Nifty",
        "Ret 1Mo%", "Ret 3Mo%", "Ret 6Mo%", "Trailing Vol%",
        "MC% of Index", COL_RQ1, COL_RQ2, COL_RQ3, COL_RQ4,
        "Rev Growth% (CAGR)",
        "EV/EBITDA", "FCF Yield%", "EV/Sales", "Div Yield%",
        "Piotroski F", "Sloan Ratio", "FCF/NI Ratio",
    ]
    for c in num_cols:
        if c in scr.columns:
            scr[c] = to_num(scr[c])

    scr = compute_rank_by_sector(scr)
    sector_medians = scr[scr["P/E"] > 0].groupby("Sector")["P/E"].median()
    scr["P/E vs Sector Med"] = (
        scr["P/E"] / scr["Sector"].map(sector_medians)
    ).where((scr["P/E"] > 0) & scr["Sector"].map(sector_medians).notna())
    scr = compute_conviction_scores_elite(scr)
    scr = compute_cross_sectional_scores(scr)
    scr["Overall Score"] = scr[
        ["Score", "CS Score", "Conviction Score"]
    ].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).mean(axis=1, skipna=True)
    return scr

# ─── KPI panel ────────────────────────────────────────────────────────────────
def render_sector_kpi_panel(scr, sector_sel, index_label):
    def _kpi(label, value, sub, color="#ffffff"):
        return (
            "<div style='background:#1e1e2e;border-radius:10px;padding:14px 16px;"
            "text-align:center;margin:2px;'>"
            "<div style='color:#aaa;font-size:11px;margin-bottom:4px;'>{}</div>"
            "<div style='color:{};font-size:20px;font-weight:700;'>{}</div>"
            "<div style='color:#666;font-size:10px;margin-top:3px;'>{}</div>"
            "</div>"
        ).format(label, color, value, sub)

    is_all    = (sector_sel == "All Sectors")
    label     = "{} — All Sectors".format(index_label) if is_all \
                else "{} — {}".format(index_label, sector_sel)
    total_mc  = scr["Mkt Cap Raw"].sum()
    sdata     = scr.copy() if is_all else scr[scr["Sector"] == sector_sel].copy()
    sector_mc = sdata["Mkt Cap Raw"].sum()
    pct       = 100.0 if is_all else (
        sector_mc / total_mc * 100.0 if total_mc > 0 else 0.0)

    med_pe   = sdata["P/E"].median()
    med_fwd  = sdata["Fwd P/E"].median()
    med_qual = sdata["Quality Score"].median()
    med_peg  = sdata["PEG"].median()

    st.markdown(
        "<div style='background:#12122a;border:1px solid #2a2a4a;border-radius:12px;"
        "padding:16px 20px;margin-bottom:16px;margin-top:12px;'>"
        "<span style='color:#aaa;font-size:13px;'>Analysis  </span>"
        "<span style='color:#fff;font-size:14px;font-weight:700;'>{}</span>"
        "</div>".format(label),
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(_kpi("Sector Mkt Cap",  fmt_mc_inr(sector_mc), "Rs Lakh Cr"),
                unsafe_allow_html=True)
    c2.markdown(_kpi("Index Mkt Cap",   fmt_mc_inr(total_mc),  "Rs Lakh Cr"),
                unsafe_allow_html=True)
    c3.markdown(_kpi("Sector Share",
                     "{:.1f}%".format(pct),
                     "{} stocks".format(len(sdata))),
                unsafe_allow_html=True)
    pe_fwd_str = (
        "{:.1f}→{:.1f}".format(med_pe, med_fwd)
        if pd.notna(med_pe) and pd.notna(med_fwd)
        else ("{:.1f}".format(med_pe) if pd.notna(med_pe) else "N/A")
    )
    c4.markdown(_kpi("Median P/E → Fwd", pe_fwd_str,
                     "trailing → forward", "#facc15"),
                unsafe_allow_html=True)
    c5.markdown(_kpi("Median Quality",
                     "{:.0f}/100".format(med_qual) if pd.notna(med_qual) else "N/A",
                     "profitability, Piotroski, accruals", "#4ade80"),
                unsafe_allow_html=True)
    c6.markdown(_kpi("Median PEG",
                     "{:.2f}".format(med_peg) if pd.notna(med_peg) else "N/A",
                     "price/earnings/growth", "#a78bfa"),
                unsafe_allow_html=True)

    if not is_all:
        top3   = sdata[sdata["Rank"].notna()].sort_values("Rank").head(3)
        badges = "  ".join(
            "<span style='background:#1a2a4a;color:#93c5fd;padding:3px 10px;"
            "border-radius:6px;font-weight:700;font-size:13px;'>{} "
            "<span style='color:#4ade80;font-size:11px;'>#{}</span></span>".format(
                row["Ticker"], int(row["Rank"]))
            for _, row in top3.iterrows()
        )
        st.markdown(
            "<div style='background:#1e1e2e;border-radius:10px;padding:14px 16px;"
            "margin-bottom:8px;'>"
            "<div style='color:#aaa;font-size:11px;margin-bottom:8px;'>"
            "Top Ranked in Sector</div>"
            "<div>{}</div></div>".format(
                badges or
                "<span style='color:#555;'>No ranked stocks</span>"),
            unsafe_allow_html=True,
        )

        W = SECTOR_FACTOR_WEIGHTS.get(sector_sel, DEFAULT_FACTOR_WEIGHTS)
        weight_text = "  |  ".join(
            "{}: {:.0f}%".format(k.replace("_", " ").title(), v * 100)
            for k, v in W.items()
        )
        st.markdown(
            "<div style='background:#0a0a1a;border:1px solid #1e3a5f;"
            "border-radius:8px;padding:10px 16px;margin-bottom:12px;'>"
            "<span style='color:#475569;font-size:11px;font-weight:700;"
            "text-transform:uppercase;letter-spacing:0.05em;'>"
            "Active weights — {}: </span>"
            "<span style='color:#93c5fd;font-size:12px;'>{}</span></div>".format(
                sector_sel, weight_text),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-bottom:12px;'></div>", unsafe_allow_html=True)

# ─── Shared screener UI ───────────────────────────────────────────────────────
def render_screener_ui(scr, index_label):
    f1, f2, f3, f4, f5 = st.columns(5)
    all_sectors = sorted(scr["Sector"].dropna().unique().tolist())

    sector_sel = f1.selectbox("Sector", ["All Sectors"] + all_sectors,
                              key=index_label + "_sec")
    sort_by    = f2.selectbox("Sort by", [
        "Overall Score high to low", "Sector then Rank", "Score high to low",
        "CS Score high to low", "Conviction high to low",
        "MC% of Index high to low", "Price low to high", "Price high to low",
        "Mkt Cap high to low", "PE low to high", "Fwd PE low to high",
        "PEG low to high", "Quality Score high", "ROIC high to low",
        "ROE high to low", "Earn Traj high to low", "Momentum Score high",
        "52W Pos low to high", "Rev Growth high to low",
    ], key=index_label + "_sort")
    mc_min_l   = f3.number_input("Min Mkt Cap (LCr)", value=0.0, step=1.0,
                                 key=index_label + "_mc")
    pe_max     = f4.number_input("Max PE",            value=9999, step=10,
                                 key=index_label + "_pe")
    qual_min   = f5.number_input("Min Quality Score", value=0.0, step=5.0,
                                 min_value=0.0, max_value=100.0,
                                 key=index_label + "_qual")

    f6, _, _, _, _ = st.columns(5)
    peg_max = f6.number_input("Max PEG", value=999.0, step=1.0,
                              key=index_label + "_peg")

    render_sector_kpi_panel(scr, sector_sel, index_label)

    filt = scr.copy()
    if sector_sel != "All Sectors":
        filt = filt[filt["Sector"] == sector_sel]
    filt = filt[(filt[COL_MC].isna())          | (filt[COL_MC]          >= mc_min_l)]
    filt = filt[(filt["P/E"].isna())           | (filt["P/E"]           <= pe_max)]
    filt = filt[(filt["PEG"].isna())           | (filt["PEG"]           <= peg_max)]
    filt = filt[(filt["Quality Score"].isna()) | (filt["Quality Score"] >= qual_min)]

    sort_map = {
        "Overall Score high to low": (["Overall Score"],    [False]),
        "Sector then Rank":         (["Sector", "Rank"],        [True,  True]),
        "Score high to low":        (["Score"],                 [False]),
        "CS Score high to low":     (["CS Score"],              [False]),
        "Conviction high to low":   (["Conviction Score"],      [False]),
        "MC% of Index high to low": (["MC% of Index"],          [False]),
        "Price low to high":        (["Price (Rs)"],            [True]),
        "Price high to low":        (["Price (Rs)"],            [False]),
        "Mkt Cap high to low":      ([COL_MC],                  [False]),
        "PE low to high":           (["P/E"],                   [True]),
        "Fwd PE low to high":       (["Fwd P/E"],               [True]),
        "PEG low to high":          (["PEG"],                   [True]),
        "Quality Score high":       (["Quality Score"],         [False]),
        "ROIC high to low":         (["ROIC%"],                 [False]),
        "ROE high to low":          (["ROE%"],                  [False]),
        "Earn Traj high to low":    (["Earn Traj"],             [False]),
        "Momentum Score high":      (["Momentum Score"],        [False]),
        "52W Pos low to high":      (["52W Pos%"],              [True]),
        "Rev Growth high to low":   (["Rev Growth% (CAGR)"],    [False]),
    }
    sc, sa = sort_map.get(sort_by, (["Sector", "Rank"], [True, True]))
    filt   = filt.sort_values(sc, ascending=sa, na_position="last")

    is_all    = (sector_sel == "All Sectors")
    kpi_label = (
        "{} — All Sectors".format(index_label) if is_all
        else "{} — {}".format(index_label, sector_sel)
    )
    st.caption("Showing **{}** of **{}** stocks · {} · Sort: {}".format(
        len(filt), len(scr), kpi_label, sort_by))

    disp      = filt.copy()
    round_cols = [
        "P/E", "Fwd P/E", "PEG", "Earn Traj", "52W Pos%",
        "ROIC%", "ROE%", "Int Coverage", "Op Margin%", "Debt/Eq",
        "Quality Score", "Momentum Score", "Skip Mo", "52W Prox",
        "vs MA200", "Rel Str Nifty",
        "Ret 1Mo%", "Ret 3Mo%", "Ret 6Mo%", "Trailing Vol%",
        "Score", "CS Score", "Conviction Score", "Overall Score",
        "Piotroski F", "Sloan Ratio", "EV/EBITDA", "FCF Yield%",
        "EV/Sales", "Div Yield%", "Rev Growth% (CAGR)",
        "MC% of Index", "Price (Rs)", COL_MC,
        COL_RQ1, COL_RQ2, COL_RQ3, COL_RQ4,
    ]
    for c in round_cols:
        if c in disp.columns:
            disp[c] = disp[c].round(2)

    disp["Quality Flag"] = disp.apply(
        lambda r: quality_flag(
            r.get("ROIC%"), r.get("ROE%"),
            r.get("Int Coverage"), r.get("Op Margin%"),
            sloan_ratio=r.get("Sloan Ratio"),
            sector=r.get("Sector"),
        ), axis=1)
    disp["Rank"] = disp["Rank"].apply(
        lambda v: int(v) if pd.notna(v) else pd.NA)

    COLS = [
        "Ticker", "Sector", "Price (Rs)", "52W Pos%", COL_MC, "MC% of Index",
        "P/E", "Fwd P/E", "PEG", "PEG Method", "Earn Traj",
        "ROIC%", "ROE%", "Int Coverage", "Op Margin%", "Debt/Eq",
        "Quality Score", "Quality Flag", "Piotroski F", "Sloan Ratio",
        "EV/EBITDA", "FCF Yield%", "EV/Sales", "Div Yield%",
        "Momentum Score", "Skip Mo", "52W Prox", "vs MA200", "Rel Str Nifty",
        "Ret 1Mo%", "Ret 3Mo%", "Ret 6Mo%", "Trailing Vol%",
        "Score", "CS Score", "Conviction Score", "Overall Score", "Rank",
        COL_RQ1, COL_RQ2, COL_RQ3, COL_RQ4, "Rev Growth% (CAGR)",
        "Data Sources",
    ]
    disp_final = disp[[c for c in COLS if c in disp.columns]].copy()
    st.dataframe(disp_final, width="stretch", height=620)

    st.download_button(
        label="Download CSV",
        data=disp_final.to_csv(index=False).encode("utf-8"),
        file_name="{}_{}.csv".format(
            index_label.replace(" ", "_"),
            datetime.now().strftime("%Y%m%d_%H%M")),
        mime="text/csv",
        key=index_label + "_csv",
    )

    st.markdown("""
**PEG:** Price/Earnings-to-Growth. PEG < 1.0 = potentially undervalued for its growth rate.
Only computed when EPS growth ≥ 5%. Source: Yahoo direct or calculated from EPS growth.

**Earn Traj:** (Forward EPS − Trailing EPS) / |Trailing EPS|. Positive = analysts expect earnings growth.
+0.20 = ~20% EPS improvement forecast. Range: −1.0 (severe decline) to +1.0 (strong recovery).

**MC% of Index:** This stock's market cap as % of total index market cap.

**Score:** Elite sector-relative score combining valuation, quality, PEG, earnings trajectory, and Momentum. India-specific backtesting supports a positive Momentum weight.

**ROIC%:** True Return on Invested Capital = NOPAT / (Equity + Debt − Cash).
For Financials (banks/NBFCs), ROE is used instead and Op Margin is excluded from Quality Score.

**Overall Score:** Mean of Score, CS Score, and Conviction Score. **Piotroski F** is a 0–9 fundamental-health checklist; **Sloan Ratio** measures accruals.

**Rev Growth% (CAGR):** 3-period CAGR across 4 quarters — removes seasonal distortion.

**Data Sources:** Per-row audit trail. Yahoo = yfinance. GFinance = Google Finance fallback.
""")

# ══════════════════════════════════════════════════════════════════════════════
# REFERENCE GUIDE
# ══════════════════════════════════════════════════════════════════════════════
def render_reference_guide():
    st.markdown("## Reference Sheet — How Every Metric Works")
    st.caption(
        "Formulas, numeric examples, scoring logic, benchmarks, and a full column glossary. "
        "Elite scoring — dual-source (yfinance + Google Finance), statement-derived quality inputs."
    )

    tab_over, tab_val, tab_qual, tab_peg, tab_etraj, tab_mom, tab_score, tab_gloss, tab_examples, tab_gaps = st.tabs([
        "Overview", "Valuation", "Quality", "PEG", "Earn Traj",
        "Momentum", "Scoring & Rank", "Full Column Glossary", "Worked Examples", "Data Gaps",
    ])

    with tab_over:
        st.markdown("""
### What this screener does
This dashboard ranks stocks using five scored factors:
1. **Valuation** — how cheap or expensive a stock is relative to its earnings and growth.
2. **Quality** — how profitable and conservatively financed the business is.
3. **PEG** — price/earnings relative to expected earnings growth.
4. **Earnings Trajectory** — whether forward earnings are expected to rise or fall.
5. **Momentum** — price trend and relative strength versus the Nifty benchmark.

Every stock is scored **within its sector**, because a bank and a tech company should not be compared with the same P/E yardstick.
India's 15-year Nifty 500 backtest found a Momentum Score IC of 0.026 (t=2.5) at 1 month and 0.050 at 3 months. Momentum therefore has a positive sector-specific weight in India; results are subject to survivorship bias because the test uses current constituents.

### Key jargon
- **Market cap (Mkt Cap)** — total value of all outstanding shares.
- **Lakh Crore (LCr)** — Indian numbering unit; 1 LCr = ₹100,000 crore.
- **Sector-relative scoring** — percentiles are calculated using only the stock's sector peers.
- **Risk-adjusted return** — return divided by volatility; a 20% gain with 5% volatility is better than a 20% gain with 50% volatility.
""")

    with tab_val:
        st.markdown("""
### Valuation metrics
| Column | Definition | Why it matters |
|---|---|---|
| **P/E** | Price per share / trailing 12-month EPS. | Lower often means cheaper, but very low can signal distress. |
| **Fwd P/E** | Price / next-12-month estimated EPS. | Looks at future earnings rather than past earnings. |
| **P/E vs Sector Med** | Stock P/E ÷ median P/E of its sector. | 1.0 = sector median; <1 cheaper than peers; >1 pricier. |
| **Mkt Cap (LCr)** | Total market value, in lakh crore. | Size classification; large-caps tend to be more stable. |
| **MC% of Index** | Stock market cap ÷ total index market cap × 100. | How much the stock influences the Nifty 50/500 index. |

### Typical P/E ranges by sector
| Sector | Typical median P/E |
|---|---|
| Information Technology | 24–32 |
| Consumer Staples (FMCG) | 40–55 |
| Financials / Banking | 12–18 |
| Energy / Oil & Gas | 8–14 |
| Industrials | 20–30 |
| Health Care / Pharma | 22–35 |
| Materials / Metals | 8–15 |
| Utilities | 12–18 |
| Consumer Discretionary | 25–45 |

**Important:** P/E is sector-specific. A utility with P/E 20 and a tech stock with P/E 20 mean different things, which is why scoring is done inside each sector.
""")

    with tab_qual:
        st.markdown("""
### Quality metrics
| Column | Definition | Why it matters |
|---|---|---|
| **ROIC%** | Return on Invested Capital: NOPAT / (Equity + Debt − Cash) × 100. | Measures how efficiently the company turns capital into profit. Higher = better. |
| **ROE%** | Return on Equity: Net Income / Shareholders' Equity × 100. | Profit generated per unit of shareholder money. Primary metric for Financials. |
| **Int Coverage** | EBIT / Interest Expense. | Ability to pay interest on debt. >3x is generally safe. |
| **Op Margin%** | Operating Income / Revenue × 100. | Profit per rupee of sales before interest and taxes. Higher = pricing power. |
| **Debt/Eq** | Total Debt / Shareholders' Equity. | Leverage check. Very high means heavy reliance on debt. |
| **Piotroski F** | 0–9 checklist of profitability, cash flow, leverage, liquidity, dilution, margin, and growth signals. | Higher indicates stronger fundamental trends. |
| **Sloan Ratio** | (Net income − operating cash flow) / average total assets. | Lower accruals generally indicate higher earnings quality. |
| **Quality Score** | Composite 0–100 of profitability, interest coverage, gross margin, Piotroski F, and Sloan Ratio. | One-number summary of fundamental health. |
| **Quality Flag** | Labels for sector-adjusted quality thresholds and high accruals. | Pass = no threshold flags. |

### ROIC benchmarks
| ROIC | Assessment |
|---|---|
| 25%+ | Best-in-class |
| 15% | Excellent |
| 8% | Minimum threshold |
| Below 8% | Flagged |

### Interest coverage
- **Below 3x** → flagged: the company may struggle to cover interest payments.
- **Above 5x** → generally comfortable.
""")

    with tab_peg:
        st.markdown("""
### PEG — Price/Earnings-to-Growth
**Formula:** `P/E / Annual EPS Growth Rate (%)`

| PEG | Signal |
|---|---|
| Below 1.0 | Potentially undervalued |
| 1.0–2.0 | Fairly valued |
| Above 2.0 | Expensive |

- Only computed when EPS growth ≥ 5%.
- Lower is generally better.
- The **PEG Method** column tells you which source was used: Yahoo pegRatio, Yahoo EPS growth, or an Earn Traj proxy.

**Example:** P/E = 20, EPS growth = 15% → PEG = 20 / 15 = 1.33.
""")

    with tab_etraj:
        st.markdown("""
### Earn Traj — Earnings Trajectory
**Formula:** `(Forward EPS − Trailing EPS) / |Trailing EPS|` clipped to [−1.0, +1.0]

| Range | Signal |
|---|---|
| +0.5 to +1.0 | Strong expected growth |
| +0.1 to +0.3 | Moderate growth |
| Near 0 | Flat earnings |
| −0.1 to −0.5 | Earnings pressure |

- Shows whether analysts expect earnings to improve or deteriorate.
- The clip stops extreme values (e.g., from a tiny loss to a big profit) from distorting the score.

**Example:** Trailing EPS = ₹10, Forward EPS = ₹13 → Earn Traj = (13 − 10) / 10 = +0.30.
""")

    with tab_mom:
        st.markdown("""
### Momentum metrics
| Column | Definition | Why it matters |
|---|---|---|
| **Ret 1Mo%** | Price return over the last ~1 month. | Short-term trend. |
| **Ret 3Mo%** | Price return over the last ~3 months. | Medium-term trend. |
| **Ret 6Mo%** | Price return over the last ~6 months. | Longer-term trend. |
| **Trailing Vol%** | Annualised standard deviation of daily returns. | Measures how much the price jumps around. |
| **52W Pos%** | `(Current Price − 52W Low) / (52W High − 52W Low) × 100`. | 0% = 52-week low; 100% = 52-week high. |
| **Momentum Score** | Weighted composite of Skip Mo (40%), 52W Prox (25%), vs MA200 (20%), and Nifty relative strength (15%), renormalized over available inputs. | Price-trend signal with a positive, sector-specific weight in Score. |

Momentum is part of India's Score, CS Score, and Conviction Score. The India/US formula difference is deliberate and evidence-based: India-specific backtesting found signal, while the U.S. backtest found near-zero IC.
""")

    with tab_score:
        st.markdown("""
### Scoring & Rank
| Column | Definition | Why it matters |
|---|---|---|
| **Score** | Sector-relative 0–100 composite of Valuation, Quality, PEG, Earn Traj, and Momentum, with sector-specific weights. | Main within-sector ranking signal. |
| **CS Score** | Cross-sectional composite of valuation, quality, PEG, earnings trajectory, and Momentum. | Helps compare candidates across sectors. |
| **Conviction Score** | Score adjusted for factor completeness, signal agreement (including Momentum), Piotroski F, and Sloan Ratio. | Higher indicates a more complete, consistent signal. |
| **Overall Score** | Mean of Score, CS Score, and Conviction Score. | Combined ranking signal. |
| **Rank** | Position within the stock's sector after sorting by Score descending. | 1 = best in sector. |
| **MC% of Index** | Market-cap weight in the Nifty 50/500 index. | Shows index influence. |

### Sector-adaptive weights
Every sector has its own factor weights because some signals are more predictive than others. The weights reflect India-specific 15-year Nifty 500 results.

| Sector | Valuation | Quality | PEG | Earn Traj | Momentum |
|---|---|---|---|---|---|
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

### Missing factor penalty
| Missing factors | Score multiplier |
|---|---|
| 0 | ×1.00 |
| 1 | ×0.95 |
| 2 | ×0.85 |
| 3+ | ×0.70 |
""")

    with tab_gloss:
        st.markdown("""
### Full column glossary
| Column | Definition | Interpretation |
|---|---|---|
| **Ticker** | NSE trading symbol. | e.g. RELIANCE, INFY. |
| **Sector** | Industry classification from the Nifty universe. | Used for peer-relative scoring. |
| **Price (Rs)** | Latest closing price in Indian Rupees. | |
| **Mkt Cap (LCr)** | Market cap in lakh crore (LCr). | 1 LCr = ₹100,000 crore. |
| **MC% of Index** | Stock weight in the Nifty 50/500 index. | Sum across all stocks = 100%. |
| **Score** | Sector-relative composite of valuation, quality, PEG, and Earn Traj. | Higher = stronger within-sector ranking. |
| **CS Score** | Cross-sectional composite of valuation, quality, PEG, and Earn Traj. | Enables comparison across sectors. |
| **Overall Score** | Mean of Score, CS Score, and Conviction Score. | Combined score across the three views. |
| **P/E** | Trailing price-to-earnings. | Lower can be cheaper; compare within sector. |
| **P/E vs Sector Med** | Stock P/E ÷ sector median P/E. | <1 cheaper than peers; >1 pricier. |
| **Fwd P/E** | Forward price-to-earnings. | Based on estimated future earnings. |
| **PEG** | P/E / EPS growth rate. | <1 potentially undervalued; >2 expensive. |
| **PEG Method** | Source used to compute PEG. | Audit trail. |
| **Earn Traj** | Normalised earnings direction. | +1 strong growth, −1 decline. |
| **ROIC%** | Return on invested capital. | Efficiency of capital use; >8% target. |
| **ROE%** | Return on equity. | Profit per unit of shareholder equity. |
| **Int Coverage** | EBIT / interest expense. | Debt safety; >3x preferred. |
| **Op Margin%** | Operating profit margin. | Pricing power; >5% target (ex-Financials). |
| **Debt/Eq** | Debt-to-equity ratio. | Lower is generally safer. |
| **Quality Score** | Composite 0–100 profitability, coverage, gross-margin, Piotroski, and accrual score. | Higher = stronger fundamentals. |
| **Quality Flag** | Threshold failure labels. | Pass = all good. |
| **Piotroski F** | 0–9 fundamental-health checklist. | Higher = more positive accounting signals. |
| **Sloan Ratio** | Net income less operating cash flow divided by average assets. | Lower generally indicates fewer accruals. |
| **EV/EBITDA** | Enterprise value / EBITDA. | Lower is generally cheaper. |
| **FCF Yield%** | Free cash flow / market capitalization. | Higher is generally cheaper. |
| **EV/Sales** | Enterprise value / revenue. | Lower is generally cheaper. |
| **Div Yield%** | Dividend yield from Yahoo Finance. | Cash distribution context. |
| **Momentum Score** | Weighted composite of Skip Mo, 52W Prox, vs MA200, and relative strength vs the Nifty benchmark. | Positive, sector-specific contribution to Score and CS Score. |
| **Skip Mo** | Volatility-adjusted 6-month return less 1-month return, scaled to [−1, 1]. | Informational price trend component. |
| **52W Prox** | Scaled distance from the 52-week high. | Informational price trend component. |
| **vs MA200** | Scaled distance from the 200-day moving average (50-day fallback). | Informational price trend component. |
| **Rel Str Nifty** | 3-month stock return relative to the Nifty benchmark. | Informational price trend component. |
| **Ret 1Mo%** | ~1-month price return. | Short-term trend. |
| **Ret 3Mo%** | ~3-month price return. | Medium-term trend. |
| **Ret 6Mo%** | ~6-month price return. | Longer-term trend. |
| **Trailing Vol%** | Annualised volatility. | Risk measure. |
| **52W Pos%** | Position in 52-week range. | 100% = 52-week high. |
| **Rank** | Sector rank by Score. | 1 = best in sector. |
| **Conviction Score** | Confidence-adjusted Score. | Higher = more reliable. |
| **Rev Growth% (CAGR)** | Revenue CAGR across the last 4 quarters. | Growth measure. |
| **Rev Q1...Q4 (1000Cr)** | Quarterly revenue in ₹1,000 crore units. | e.g. 0.46 = ₹460 crore. |
| **Data Sources** | Audit trail of which source filled each metric. | Yahoo, GFinance, Computed. |
""")

    with tab_examples:
        st.markdown("""
### Worked examples — how the numbers are calculated

#### P/E (Price-to-Earnings)
**Formula:** `P/E = Stock Price / Earnings Per Share (EPS)`

- If **Apple** stock price = **$200** and trailing 12-month EPS = **$8**, then:
  - P/E = 200 / 8 = **25**
- A P/E of 25 means investors are paying $25 for every $1 of past-year earnings.
- Compare this to Apple's sector median. If Tech sector median P/E = 28, then P/E vs Sector Med = 25 / 28 = **0.89** → cheaper than peers.

#### Fwd P/E (Forward P/E)
**Formula:** `Fwd P/E = Stock Price / Expected Next-12-Month EPS`

- If stock price = $200 and expected EPS = $10, then:
  - Fwd P/E = 200 / 10 = **20**
- Lower than trailing P/E → expected earnings growth.

#### PEG
**Formula:** `PEG = P/E / Annual EPS Growth Rate`

- If P/E = 25 and expected EPS growth = 15%, then:
  - PEG = 25 / 15 = **1.67**
- Below 1.0 is attractive; 1.0–2.0 is fair; above 2.0 is expensive.

#### ROIC% (Return on Invested Capital)
**Formula:** `ROIC = Net Operating Profit After Tax / (Equity + Debt − Cash) × 100`

- Suppose a company has:
  - NOPAT = ₹500 crore
  - Equity = ₹2,000 crore, Debt = ₹1,000 crore, Cash = ₹200 crore
  - Invested Capital = 2,000 + 1,000 − 200 = **₹2,800 crore**
  - ROIC = 500 / 2,800 × 100 = **17.9%**
- >15% is excellent; <8% is flagged.

#### ROE% (Return on Equity)
**Formula:** `ROE = Net Income / Shareholders' Equity × 100`

- Net Income = ₹200 crore, Equity = ₹1,000 crore
  - ROE = 200 / 1,000 × 100 = **20%**
- For Financials, ROE is the primary quality metric instead of ROIC.

#### Int Coverage (Interest Coverage)
**Formula:** `Int Coverage = EBIT / Interest Expense`

- EBIT = ₹300 crore, Interest Expense = ₹50 crore
  - Int Coverage = 300 / 50 = **6x**
- >3x is safe; <3x is flagged.

#### Op Margin% (Operating Margin)
**Formula:** `Op Margin = Operating Income / Revenue × 100`

- Operating Income = ₹400 crore, Revenue = ₹2,000 crore
  - Op Margin = 400 / 2,000 × 100 = **20%**
- >5% is the default threshold (higher for some sectors).

#### Earn Traj (Earnings Trajectory)
**Formula:** `(Forward EPS − Trailing EPS) / |Trailing EPS|`, clipped to [−1, +1]

- Trailing EPS = ₹10, Forward EPS = ₹13
  - Earn Traj = (13 − 10) / 10 = **+0.30**
- A positive number means expected earnings growth; negative means expected decline.

#### Momentum Score
**Formula:** `(6-month return − 1-month return) / Trailing Volatility`

- 6-month return = +18%, 1-month return = +5%, Trailing Volatility = 25%
  - Skip-month raw = 18 − 5 = 13%
  - Momentum Score = 13 / 25 = **0.52**
- Higher values indicate a smoother, stronger uptrend.

#### Rev Growth% (CAGR)
**Formula:** `(Newest Quarter Revenue / Revenue 4 Quarters Ago)^(1/3) − 1 × 100`

- Q4 (newest) = ₹120 crore, Q1 (4 quarters ago) = ₹100 crore
  - CAGR = (120 / 100)^(1/3) − 1 = **6.3%**
- Shows 3-quarter compound revenue growth.

#### MC% of Index
**Formula:** `Stock Market Cap / Total Index Market Cap × 100`

- Reliance market cap = ₹18 lakh crore, total Nifty 50 market cap = ₹180 lakh crore
  - MC% of Index = 18 / 180 × 100 = **10%**
- Reliance makes up 10% of the index.

#### Debt/Eq
**Formula:** `Total Debt / Shareholders' Equity`

- Debt = ₹500 crore, Equity = ₹1,000 crore
  - Debt/Eq = 500 / 1,000 = **0.5**
- <1 is generally conservative; >2 is high leverage.
""")

    with tab_gaps:
        st.markdown("""
### Why some cells are empty
Empty cells in the screener simply mean **the data was not available** for that ticker from the sources we queried.

Common reasons:
| Reason | What it means |
|---|---|
| **New listing / recent IPO** | The ticker has no full-year price or earnings history yet. |
| **Yahoo Finance rate limiting** | Heavy batch requests can be throttled. The new bulk momentum download reduces this, but gaps can still happen. |
| **No reported earnings** | Some small-cap or loss-making companies do not report the required quarterly data. |
| **Different fiscal years** | Quarterly revenue timestamps may not line up, causing Rev Growth to be blank. |
| **Google Finance fallback not triggered** | Fallbacks are used only when Yahoo returns nothing; they do not always fill every field. |

### How to interpret empty values
- **Missing P/E** → the company may be loss-making or data was unavailable.
- **Missing Momentum** → price history was too short or the bulk download did not return prices for that ticker.
- **Missing ROIC/ROE/Op Margin** → financial-statement data was incomplete.
- **A blank is not a zero.** It means "we don't know," so the score for that factor is penalised rather than treated as bad.
""")

    st.markdown("---")
    st.markdown(
        "**Data sources:** yfinance (primary) + Google Finance (fallback). "
        "Universe: Wikipedia NIFTY_50 / NIFTY_500. "
        "ROIC computed from quarterly financials. "
        "_Nothing here is financial advice._"
    )

if __name__ == "__main__":

    # ══════════════════════════════════════════════════════════════════════════════
    # APP SETUP
    # ══════════════════════════════════════════════════════════════════════════════
    st.set_page_config(
        page_title="Indian Stock Screener v10.1",
        layout="wide",
        page_icon="₹",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        "<style>"
        "div[data-testid='stDataFrame'] table{font-size:13px;}"
        ".stDataFrame thead th{background:#1a1a2e;color:#93c5fd;font-weight:700;}"
        "</style>",
        unsafe_allow_html=True,
    )

    st.markdown("## India Stock Screener v10.1")
    st.caption(
        "yfinance + Google Finance fallback · Wikipedia universe · "
        "Sector-adaptive 5-factor scoring · True ROIC · INR"
    )

    pg1, pg2, pg3, pg4 = st.tabs([
        "Nifty 50", "Nifty 500", "Stock Comparison", "Reference Sheet"])

    # ══════════════════════════════════════════════════════════════════════════════
    # PAGE 1 — NIFTY 50
    # ══════════════════════════════════════════════════════════════════════════════
    with pg1:
        col_r, col_t = st.columns([1, 6])
        with col_r:
            if st.button("🔄 Refresh", key="n50_refresh"):
                st.cache_data.clear()
                st.rerun()
        with col_t:
            st.caption("Last loaded: {} · 1hr cache · Google Finance supplements yfinance gaps".format(
                datetime.now().strftime("%I:%M %p")))

        with st.spinner("Loading Nifty 50 universe..."):
            u50 = get_nifty50_universe()
        tickers50 = tuple(u50["Ticker"].tolist())

        with st.spinner("Fetching fundamentals ({} stocks) — yfinance + Google Finance...".format(
                len(tickers50))):
            fd50 = fetch_yf_fundamentals(tickers50)

        with st.spinner("Fetching momentum ({} stocks)...".format(len(tickers50))):
            mom50 = fetch_momentum_batch(tickers50)

        # Coverage banner
        total_t   = len(tickers50)
        has_price = sum(1 for t in tickers50 if fd50.get(t, {}).get("price")        is not None)
        has_pe    = sum(1 for t in tickers50 if fd50.get(t, {}).get("pe")           is not None)
        has_fwd   = sum(1 for t in tickers50 if fd50.get(t, {}).get("fwd_pe")       is not None)
        has_peg   = sum(1 for t in tickers50 if fd50.get(t, {}).get("peg")          is not None)
        has_roic  = sum(1 for t in tickers50 if fd50.get(t, {}).get("roic")         is not None)
        has_ic    = sum(1 for t in tickers50 if fd50.get(t, {}).get("int_coverage") is not None)
        has_et    = sum(1 for t in tickers50 if fd50.get(t, {}).get("earn_traj")    is not None)
        has_mom   = sum(1 for t in tickers50 if mom50.get(t, {}).get("momentum_score") is not None)
        gf_count  = sum(
            1 for t in tickers50
            if "GFinance" in fd50.get(t, {}).get("data_src", ""))

        col_cov = "info" if has_price >= total_t * 0.7 else "warning"
        getattr(st, col_cov)(
            "Coverage — "
            "Price: {}/{} ({:.0f}%) · P/E: {}/{} ({:.0f}%) · "
            "Fwd P/E: {}/{} ({:.0f}%) · PEG: {}/{} ({:.0f}%) · "
            "ROIC: {}/{} ({:.0f}%) · Int Coverage: {}/{} ({:.0f}%) · "
            "Earn Traj: {}/{} ({:.0f}%) · Momentum: {}/{} ({:.0f}%) "
            "| 🔵 Google Finance supplemented: {} ticker(s)".format(
                has_price, total_t, has_price / total_t * 100,
                has_pe,    total_t, has_pe    / total_t * 100,
                has_fwd,   total_t, has_fwd   / total_t * 100,
                has_peg,   total_t, has_peg   / total_t * 100,
                has_roic,  total_t, has_roic  / total_t * 100,
                has_ic,    total_t, has_ic    / total_t * 100,
                has_et,    total_t, has_et    / total_t * 100,
                has_mom,   total_t, has_mom   / total_t * 100,
                gf_count,
            )
        )

        with st.spinner("Building screener table..."):
            scr50 = build_screener_table(u50, fd50, mom50)
        st.session_state["scr50"] = scr50

        if scr50.empty:
            st.error("No data returned. Try clicking Refresh.")
        else:
            render_screener_ui(scr50, "Nifty 50")

    # ══════════════════════════════════════════════════════════════════════════════
    # PAGE 2 — NIFTY 500
    # ══════════════════════════════════════════════════════════════════════════════
    with pg2:
        st.markdown("### Nifty 500 Screener")
        st.info(
            "First load: ~10–15 min (500 stocks × yfinance + Google Finance fallback). "
            "Cached 6 hours after that.")

        col_r2, col_t2 = st.columns([1, 6])
        with col_r2:
            load_500 = st.button("Load Nifty 500", key="n500_load")
            if st.button("Refresh Cache", key="n500_refresh"):
                st.cache_data.clear()
                st.rerun()
        with col_t2:
            st.caption("Last loaded: {} · 6hr cache".format(
                datetime.now().strftime("%I:%M %p")))

        if load_500 or st.session_state.get("n500_loaded", False):
            st.session_state["n500_loaded"] = True

            with st.spinner("Loading Nifty 500 universe..."):
                u500 = get_nifty500_universe()
            st.success("Universe: {} stocks".format(len(u500)))
            tickers500 = tuple(u500["Ticker"].tolist())

            with st.spinner("Fetching fundamentals for {} stocks...".format(len(tickers500))):
                fd500 = fetch_yf_fundamentals(tickers500)
            with st.spinner("Fetching momentum for {} stocks...".format(len(tickers500))):
                mom500 = fetch_momentum_batch(tickers500)

            total_t   = len(tickers500)
            has_price = sum(1 for t in tickers500 if fd500.get(t, {}).get("price")        is not None)
            has_pe    = sum(1 for t in tickers500 if fd500.get(t, {}).get("pe")           is not None)
            has_fwd   = sum(1 for t in tickers500 if fd500.get(t, {}).get("fwd_pe")       is not None)
            has_peg   = sum(1 for t in tickers500 if fd500.get(t, {}).get("peg")          is not None)
            has_roic  = sum(1 for t in tickers500 if fd500.get(t, {}).get("roic")         is not None)
            has_ic    = sum(1 for t in tickers500 if fd500.get(t, {}).get("int_coverage") is not None)
            has_et    = sum(1 for t in tickers500 if fd500.get(t, {}).get("earn_traj")    is not None)
            has_mom   = sum(1 for t in tickers500 if mom500.get(t, {}).get("momentum_score") is not None)
            gf_count  = sum(
                1 for t in tickers500
                if "GFinance" in fd500.get(t, {}).get("data_src", ""))

            col_cov = "info" if has_price >= total_t * 0.6 else "warning"
            getattr(st, col_cov)(
                "Coverage — "
                "Price: {}/{} ({:.0f}%) · P/E: {}/{} ({:.0f}%) · "
                "Fwd P/E: {}/{} ({:.0f}%) · PEG: {}/{} ({:.0f}%) · "
                "ROIC: {}/{} ({:.0f}%) · Int Coverage: {}/{} ({:.0f}%) · "
                "Earn Traj: {}/{} ({:.0f}%) · Momentum: {}/{} ({:.0f}%) "
                "| 🔵 Google Finance supplemented: {} ticker(s)".format(
                    has_price, total_t, has_price / total_t * 100,
                    has_pe,    total_t, has_pe    / total_t * 100,
                    has_fwd,   total_t, has_fwd   / total_t * 100,
                    has_peg,   total_t, has_peg   / total_t * 100,
                    has_roic,  total_t, has_roic  / total_t * 100,
                    has_ic,    total_t, has_ic    / total_t * 100,
                    has_et,    total_t, has_et    / total_t * 100,
                    has_mom,   total_t, has_mom   / total_t * 100,
                    gf_count,
                )
            )

            with st.spinner("Building screener table..."):
                scr500 = build_screener_table(u500, fd500, mom500)
            st.session_state["scr500"] = scr500

            if scr500.empty:
                st.error("No data returned.")
            else:
                render_screener_ui(scr500, "Nifty 500")

    # ══════════════════════════════════════════════════════════════════════════════
    # PAGE 3 — STOCK COMPARISON
    # ══════════════════════════════════════════════════════════════════════════════
    with pg3:
        st.markdown("### Stock Comparison")
        st.caption(
            "Compare 2–5 stocks side by side. "
            "Green = best value · Red = worst value · Price has no colouring."
        )

        # Use session_state so comparison works even if pg1 tab wasn't rendered
        all_tickers_for_comp = []
        if "scr50" in st.session_state and not st.session_state["scr50"].empty:
            all_tickers_for_comp = sorted(
                st.session_state["scr50"]["Ticker"].dropna().tolist())

        col_pick, col_hint = st.columns([3, 2])
        with col_pick:
            selected = st.multiselect(
                "Select 2–5 stocks to compare",
                options=all_tickers_for_comp,
                default=all_tickers_for_comp[:3] if len(all_tickers_for_comp) >= 3
                        else all_tickers_for_comp,
                max_selections=5,
                key="comp_select",
            )
        with col_hint:
            manual = st.text_input(
                "Or type NSE symbols (comma-separated)",
                placeholder="e.g. RELIANCE, TCS, INFY",
                key="comp_manual",
            )
            if manual.strip():
                manual_list = [x.strip().upper() for x in manual.split(",") if x.strip()]
                selected    = list(dict.fromkeys(selected + manual_list))[:5]

        if len(selected) < 2:
            st.warning("Select at least 2 stocks to compare.")
        else:
            comp_tickers = tuple(
                (s if s.endswith(".NS") else s + ".NS") for s in selected)

            with st.spinner("Fetching data for {} stocks...".format(len(comp_tickers))):
                comp_fd  = fetch_yf_fundamentals(comp_tickers)
                comp_mom = fetch_momentum_batch(comp_tickers)

            COMP_METRICS = [
                ("Price (Rs)",     lambda fd, m: fd.get("price"),                   None),
                ("Mkt Cap (LCr)",  lambda fd, m: fd.get("mc") / 1e12
                                   if fd.get("mc") else None,                        "higher"),
                ("P/E",            lambda fd, m: fd.get("pe"),                       "lower"),
                ("Fwd P/E",        lambda fd, m: fd.get("fwd_pe"),                   "lower"),
                ("PEG",            lambda fd, m: fd.get("peg"),                       "lower"),
                ("Earn Traj",      lambda fd, m: fd.get("earn_traj"),                "higher"),
                ("ROE%",           lambda fd, m: fd.get("roe"),                      "higher"),
                ("ROIC%",          lambda fd, m: fd.get("roic"),                     "higher"),
                ("Op Margin%",     lambda fd, m: fd.get("op_margin"),                "higher"),
                ("Int Coverage",   lambda fd, m: fd.get("int_coverage"),             "higher"),
                ("Debt/Eq",        lambda fd, m: fd.get("debt_eq"),                  "lower"),
                ("52W Pos%",       lambda fd, m: (
                    float(np.clip(
                        (fd.get("price") - fd.get("lo52")) /
                        (fd.get("hi52") - fd.get("lo52")) * 100, 0, 105))
                    if all(fd.get(k) for k in ["price", "hi52", "lo52"])
                    and fd.get("hi52") != fd.get("lo52") else None),                 "higher"),
                ("Ret 1Mo%",       lambda fd, m: m.get("ret_1mo"),                  "higher"),
                ("Ret 3Mo%",       lambda fd, m: m.get("ret_3mo"),                  "higher"),
                ("Ret 6Mo%",       lambda fd, m: m.get("ret_6mo"),                  "higher"),
                ("Momentum Score", lambda fd, m: m.get("momentum_score"),           "higher"),
                ("Trailing Vol%",  lambda fd, m: m.get("trailing_vol"),             "lower"),
            ]

            display_names = [t.replace(".NS", "") for t in comp_tickers]
            raw_vals      = {m[0]: {} for m in COMP_METRICS}

            for t in comp_tickers:
                fd   = comp_fd.get(t, {})
                mom  = comp_mom.get(t, {})
                name = t.replace(".NS", "")
                for metric_name, extractor, _ in COMP_METRICS:
                    v = extractor(fd, mom)
                    raw_vals[metric_name][name] = (
                        round(float(v), 2)
                        if v is not None and not (isinstance(v, float) and np.isnan(v))
                        else None
                    )

            header_cells = "".join(
                "<th style='padding:10px 14px;background:#1a1a2e;color:#93c5fd;"
                "font-weight:700;text-align:right;border-bottom:2px solid #2a2a4a;'>{}</th>".format(n)
                for n in display_names)
            header_row = (
                "<tr><th style='padding:10px 14px;background:#1a1a2e;color:#aaa;"
                "text-align:left;border-bottom:2px solid #2a2a4a;'>Metric</th>"
                + header_cells + "</tr>"
            )

            body_rows = []
            for metric_name, _, direction in COMP_METRICS:
                vals = raw_vals[metric_name]
                nums = {k: v for k, v in vals.items() if v is not None}
                best_key = worst_key = None
                if direction and len(nums) >= 2:
                    if direction == "higher":
                        best_key  = max(nums, key=nums.__getitem__)
                        worst_key = min(nums, key=nums.__getitem__)
                    else:
                        best_key  = min(nums, key=nums.__getitem__)
                        worst_key = max(nums, key=nums.__getitem__)

                metric_cell = (
                    "<td style='padding:9px 14px;color:#aaa;font-size:13px;"
                    "border-bottom:1px solid #1e1e2e;white-space:nowrap;'>{}</td>".format(
                        metric_name))
                value_cells = []
                for name in display_names:
                    v      = vals.get(name)
                    disp_v = "{:.2f}".format(v) if v is not None else "—"
                    if direction is None or best_key is None:
                        style = "color:#fff;"
                    elif name == best_key:
                        style = "color:#4ade80;font-weight:700;"
                    elif name == worst_key:
                        style = "color:#f87171;font-weight:700;"
                    else:
                        style = "color:#fff;"
                    value_cells.append(
                        "<td style='padding:9px 14px;text-align:right;font-size:13px;"
                        "border-bottom:1px solid #1e1e2e;{}'>{}</td>".format(
                            style, disp_v))
                body_rows.append(
                    "<tr>{}{}</tr>".format(metric_cell, "".join(value_cells)))

            table_html = (
                "<div style='overflow-x:auto;'>"
                "<table style='width:100%;border-collapse:collapse;"
                "font-family:Arial,sans-serif;background:#0d0d1a;"
                "border-radius:10px;overflow:hidden;'>"
                "<thead>{}</thead><tbody>{}</tbody></table></div>"
            ).format(header_row, "".join(body_rows))

            st.markdown(table_html, unsafe_allow_html=True)
            st.markdown(
                "<div style='margin-top:8px;color:#555;font-size:11px;'>"
                "Green = best · Red = worst · Price has no colouring"
                "</div>",
                unsafe_allow_html=True,
            )

            # Radar chart
            st.markdown("#### Radar: Normalised Metric Comparison")
            st.caption("Each metric normalised 0–100 within selected stocks.")

            radar_metrics    = ["P/E", "PEG", "ROE%", "ROIC%", "Op Margin%",
                                "Int Coverage", "Earn Traj", "Momentum Score"]
            lower_better_set = {"P/E", "PEG", "Debt/Eq"}

            radar_data = {}
            for t in comp_tickers:
                fd  = comp_fd.get(t, {})
                mom = comp_mom.get(t, {})
                radar_data[t.replace(".NS", "")] = {
                    "P/E":            fd.get("pe"),
                    "PEG":            fd.get("peg"),
                    "ROE%":           fd.get("roe"),
                    "ROIC%":          fd.get("roic"),
                    "Op Margin%":     fd.get("op_margin"),
                    "Int Coverage":   fd.get("int_coverage"),
                    "Earn Traj":      fd.get("earn_traj"),
                    "Momentum Score": mom.get("momentum_score"),
                }

            radar_df = pd.DataFrame(radar_data).T
            norm_df  = radar_df.copy()
            for col in radar_df.columns:
                series  = pd.to_numeric(radar_df[col], errors="coerce")
                col_min = series.min(); col_max = series.max()
                if pd.isna(col_min) or col_min == col_max:
                    norm_df[col] = 50.0
                    continue
                if col in lower_better_set:
                    norm_df[col] = (col_max - series) / (col_max - col_min) * 100.0
                else:
                    norm_df[col] = (series - col_min) / (col_max - col_min) * 100.0

            N      = len(radar_metrics)
            CX     = 300; CY = 260; R = 200
            COLORS = ["#93c5fd", "#4ade80", "#fbbf24", "#f87171", "#a78bfa"]

            def polar(angle_idx, value, n, cx, cy, r):
                angle = math.pi / 2 - (2 * math.pi * angle_idx / n)
                frac  = max(0.0, min(1.0, value / 100.0))
                return cx + r * frac * math.cos(angle), cy - r * frac * math.sin(angle)

            svg = []
            for pct in [0.25, 0.5, 0.75, 1.0]:
                pts = []
                for i in range(N):
                    angle = math.pi / 2 - (2 * math.pi * i / N)
                    pts.append("{:.1f},{:.1f}".format(
                        CX + R * pct * math.cos(angle),
                        CY - R * pct * math.sin(angle)))
                svg.append(
                    "<polygon points='{}' fill='none' "
                    "stroke='#2a2a4a' stroke-width='1'/>".format(" ".join(pts)))

            for i, m in enumerate(radar_metrics):
                angle   = math.pi / 2 - (2 * math.pi * i / N)
                x2, y2  = CX + R * math.cos(angle), CY - R * math.sin(angle)
                lx, ly  = CX + (R + 28) * math.cos(angle), CY - (R + 28) * math.sin(angle)
                svg.append(
                    "<line x1='{:.1f}' y1='{:.1f}' x2='{:.1f}' y2='{:.1f}' "
                    "stroke='#2a2a4a' stroke-width='1'/>".format(CX, CY, x2, y2))
                anchor = ("middle" if abs(math.cos(angle)) < 0.3
                          else ("start" if math.cos(angle) > 0 else "end"))
                svg.append(
                    "<text x='{:.1f}' y='{:.1f}' fill='#aaa' font-size='11' "
                    "text-anchor='{}' dominant-baseline='middle' "
                    "font-family='Arial'>{}</text>".format(lx, ly, anchor, m))

            for si, name in enumerate(norm_df.index):
                color = COLORS[si % len(COLORS)]
                pts   = []
                for i, m in enumerate(radar_metrics):
                    v    = norm_df.loc[name, m]
                    v    = 0.0 if pd.isna(v) else float(v)
                    x, y = polar(i, v, N, CX, CY, R)
                    pts.append("{:.1f},{:.1f}".format(x, y))
                svg.append(
                    "<polygon points='{}' fill='{}' fill-opacity='0.15' "
                    "stroke='{}' stroke-width='2'/>".format(
                        " ".join(pts), color, color))
                for i, m in enumerate(radar_metrics):
                    v    = norm_df.loc[name, m]
                    v    = 0.0 if pd.isna(v) else float(v)
                    x, y = polar(i, v, N, CX, CY, R)
                    svg.append(
                        "<circle cx='{:.1f}' cy='{:.1f}' r='4' fill='{}' "
                        "stroke='#000' stroke-width='1'/>".format(x, y, color))

            leg_y = 540
            for si, name in enumerate(norm_df.index):
                color = COLORS[si % len(COLORS)]
                lx    = 80 + si * 110
                svg.append(
                    "<rect x='{}' y='{}' width='12' height='12' "
                    "fill='{}' rx='2'/>".format(lx, leg_y, color))
                svg.append(
                    "<text x='{}' y='{}' fill='#fff' font-size='12' "
                    "font-family='Arial' dominant-baseline='middle'>{}</text>".format(
                        lx + 16, leg_y + 6, name))

            st.markdown(
                "<div style='display:flex;justify-content:center;'>"
                "<svg width='600' height='580' "
                "style='background:#0d0d1a;border-radius:12px;'>"
                + "".join(svg) +
                "</svg></div>",
                unsafe_allow_html=True,
            )

            comp_export = pd.DataFrame({
                m[0]: {t.replace(".NS", ""): raw_vals[m[0]].get(t.replace(".NS", ""))
                       for t in comp_tickers}
                for m in COMP_METRICS
            }).T
            st.download_button(
                label="Download Comparison CSV",
                data=comp_export.to_csv().encode("utf-8"),
                file_name="comparison_{}.csv".format(
                    datetime.now().strftime("%Y%m%d_%H%M")),
                mime="text/csv",
                key="comp_csv",
            )

    # ══════════════════════════════════════════════════════════════════════════════
    # PAGE 4 — REFERENCE SHEET
    # ══════════════════════════════════════════════════════════════════════════════
    with pg4:
        render_reference_guide()
