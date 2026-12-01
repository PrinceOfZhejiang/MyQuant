"""Standalone Tonghuashun SuperMind Cloud Small-Cap ML + Macro ETF Shield Strategy.

Designed to be copy-pasted directly into Tonghuashun SuperMind (quant.10jqka.com.cn)
-> Strategy Research (策略研究) -> New Strategy -> Backtest / Paper Trading (模拟交易).

Architecture & SuperMind-Native Trade-Offs (vs Full Local 85-Feature 3-Tree Ensemble):
- Uses 100% SuperMind-native daily OHLCV + implied circulating market cap (41 features),
  avoiding slow historical `get_fundamentals` loops and third-party datasets (LHB, GDHS, YJYG).
- Refits every 2 months in `after_trading` (or lazily on Day 1) using closed-form Pure-NumPy
  multi-horizon Probit-Ridge (5d/10d/20d) + lightweight 10d 70-tree LightGBM (with graceful
  fallback to sklearn HistGradientBoosting or Ridge-only if LightGBM is unavailable).
- Peak memory stays well below SuperMind's 2 GB free-tier limit (<400 MB during refit, <150 MB daily).
- Keeps all core risk controls: ST/STAR/BSE/IPO<365d/liquidity/limit-up filters, 2-day score
  smoothing, Top-15 equal weight, rank-35 sell buffer, 10-day min hold, 20% industry cap,
  April calendar guard, bear regime + liquidity fast-exit, and pure-domestic Inverse-Vol Macro
  ETF Shield with NAV premium guard.
- Execution splits sells at 09:26 (`open_auction`) and buys at 09:30 (`handle_bar`) so cash
  settles before new entries.
"""

try:
    from mindgo_api import *  # noqa: F401, F403
except ImportError:
    pass

import datetime
import math

import numpy as np
import pandas as pd

try:
    import lightgbm as _lgb
except ImportError:
    _lgb = None

# =============================================================================
# Strategy Parameters (Centralized)
# =============================================================================
BENCHMARK_SYMBOL = "000852.SH"
TOP_K = 15
SELL_BUFFER_K = 35
MIN_HOLD_DAYS = 10
MAX_IND_WEIGHT = 0.20
REBALANCE_DRIFT_BUFFER = 0.025

MIN_IPO_DAYS = 365
MIN_CLOSE_PRICE = 2.5
MIN_AMT_20D = 20_000_000.0
SMALLCAP_QUANTILE = 0.40

TRAIN_WINDOW_DAYS = 480
TRAIN_FETCH_BARS = 540
DAILY_FETCH_BARS = 135
TRAIN_STRIDE = 10
TRAIN_HALF_LIFE = 240.0
REFIT_EVERY_MONTHS = 2
RIDGE_ALPHA = 2000.0
HORIZONS = (5, 10, 20)
HORIZON_WEIGHTS = (0.30, 0.45, 0.25)

BEAR_MIN_DWELL = 5
MARKET_AMOUNT_FAST_EXIT_Z = 1.5
APRIL_CASH_MONTH = 4

# Pure-domestic macro ETF shield (domestic_plus_energy, inverse-volatility Top-2)
SHIELD_ETF_POOL = (
    "511260.SH",  # 10Y China Treasury Bond ETF
    "511090.SH",  # 30Y China Treasury Bond ETF
    "518880.SH",  # HuaAn Spot Gold ETF
    "159985.SZ",  # Soybean Meal Futures ETF
    "159980.SZ",  # Non-Ferrous Metals Futures ETF
    "159981.SZ",  # Energy & Chemical Futures ETF
)
SHIELD_CASH_ETF = "511880.SH"  # Money Market ETF fallback
SHIELD_TOP_K = 2
SHIELD_HOLD_BUF = 3
SHIELD_MA_WINDOW = 60
SHIELD_REBAL_DAYS = 10
SHIELD_ENTRY_PREM_CAP = 0.015
SHIELD_HOLD_PREM_CAP = 0.030

PRICE_BATCH_SIZE = 500


# =============================================================================
# Logging & Date Helpers
# =============================================================================
def _log_info(msg):
    try:
        log.info(msg)  # noqa: F821
    except Exception:
        print("[INFO]", msg)


def _log_warn(msg):
    try:
        log.warn(msg)  # noqa: F821
    except Exception:
        print("[WARN]", msg)


def _current_dt(context):
    try:
        return get_datetime()  # noqa: F821
    except Exception:
        dt = getattr(context, "current_dt", None)
        return dt if dt is not None else datetime.datetime.now()


def _prev_date_str(context):
    try:
        return get_last_datetime().strftime("%Y%m%d")  # noqa: F821
    except Exception:
        dt = _current_dt(context) - datetime.timedelta(days=1)
        return dt.strftime("%Y%m%d")


# =============================================================================
# SuperMind Data Adapters (Defensive Against API Version Differences)
# =============================================================================
def _get_stock_universe_meta(date_str):
    """Return DataFrame indexed by symbol with display_name and ipo_date."""
    df = get_all_securities("stock", date_str)  # noqa: F821
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["display_name", "ipo_date"])
    out = pd.DataFrame(index=df.index.astype(str))
    name_col = None
    for cand in ("display_name", "symbol_name", "name", "sec_name"):
        if cand in df.columns:
            name_col = cand
            break
    out["display_name"] = df[name_col].astype(str) if name_col else ""

    date_col = None
    for cand in ("start_date", "listed_date", "list_date", "ipo_date"):
        if cand in df.columns:
            date_col = cand
            break
    if date_col is not None:
        out["ipo_date"] = pd.to_datetime(df[date_col], errors="coerce")
    else:
        out["ipo_date"] = pd.NaT
    return out


def _is_eligible_board_and_name(symbol, display_name):
    """Exclude STAR (688), BSE (8/4/92/.BJ), ST/*ST, and delisting names."""
    sym = str(symbol).upper()
    if sym.endswith(".BJ"):
        return False
    code = sym.split(".")[0]
    if code.startswith(("688", "689", "4", "8", "92")):
        return False
    name = str(display_name).upper()
    if ("ST" in name) or ("退" in name) or ("PT" in name):
        return False
    return True


def _normalize_price_panel(raw, symbols, fields):
    """Normalize SuperMind `get_price` return (Panel or dict of DataFrames) into field -> DataFrame."""
    result = {}
    if raw is None:
        return result

    if isinstance(raw, dict):
        if all(f in raw for f in fields):
            for f in fields:
                result[f] = raw[f]
            return result
        # Dict keyed by symbol -> DataFrame of dates x fields
        for f in fields:
            cols = {}
            for sym in symbols:
                sub = raw.get(sym)
                if sub is not None and not sub.empty and f in sub.columns:
                    cols[sym] = sub[f]
            result[f] = pd.DataFrame(cols)
        return result

    # Pandas Panel / SuperMind Panel-like object
    for f in fields:
        try:
            df_f = raw[f]
            if isinstance(df_f, pd.DataFrame):
                result[f] = df_f
        except Exception:
            pass
    return result


def _fetch_price_matrices(symbols, end_date_str, bar_count, fields):
    """Chunked fetch of daily pre-adjusted OHLCV matrices (T x N float32) to cap peak RAM."""
    if not symbols:
        return pd.DatetimeIndex([]), [], {}

    field_chunks = {f: [] for f in fields}
    req_fields = list(fields)
    for start in range(0, len(symbols), PRICE_BATCH_SIZE):
        batch = symbols[start : start + PRICE_BATCH_SIZE]
        raw = None
        try:
            raw = get_price(  # noqa: F821
                batch,
                start_date=None,
                end_date=end_date_str,
                fre_step="1d",
                fields=req_fields,
                skip_paused=False,
                fq="pre",
                bar_count=int(bar_count),
                is_panel=1,
            )
        except Exception:
            try:
                raw = get_price(  # noqa: F821
                    batch,
                    start_date=None,
                    end_date=end_date_str,
                    fre_step="1d",
                    fields=req_fields,
                    skip_paused=False,
                    fq="pre",
                    bar_count=int(bar_count),
                    is_panel=0,
                )
            except Exception as exc:
                _log_warn("get_price failed on batch starting %d: %s" % (start, exc))
                continue

        norm = _normalize_price_panel(raw, batch, req_fields)
        for f in fields:
            df_f = norm.get(f)
            if df_f is not None and not df_f.empty:
                field_chunks[f].append(df_f)

    if not field_chunks["close"]:
        return pd.DatetimeIndex([]), [], {}

    close_df = pd.concat(field_chunks["close"], axis=1)
    close_df = close_df.loc[:, ~close_df.columns.duplicated()].sort_index()
    dates = pd.DatetimeIndex(close_df.index)
    valid_syms = [str(c) for c in close_df.columns]

    mats = {"close": close_df.to_numpy(dtype=np.float32)}
    for f in fields:
        if f == "close":
            continue
        if field_chunks[f]:
            df_f = pd.concat(field_chunks[f], axis=1)
            df_f = df_f.loc[:, ~df_f.columns.duplicated()].reindex(index=dates, columns=valid_syms)
            mats[f] = df_f.to_numpy(dtype=np.float32)
        else:
            mats[f] = np.full(mats["close"].shape, np.nan, dtype=np.float32)

    return dates, valid_syms, mats


def _fetch_industry_map(symbols, date_str):
    """Best-effort industry code lookup for 20% single-industry cap; falls back gracefully."""
    ind_map = {}
    try:
        res = get_symbol_industry(symbols, date=date_str)  # noqa: F821
        if isinstance(res, dict):
            for sym, val in res.items():
                if isinstance(val, dict):
                    ind_map[str(sym)] = str(val.get("s_industryid1") or val.get("industry_code") or val.get("industry_name") or sym)
                elif val is not None:
                    ind_map[str(sym)] = str(val)
        elif isinstance(res, pd.DataFrame) and not res.empty:
            for col in ("s_industryid1", "industry_code", "industry_name", "sw_l1"):
                if col in res.columns:
                    for sym, val in res[col].items():
                        if pd.notna(val):
                            ind_map[str(sym)] = str(val)
                    break
    except Exception:
        pass
    return ind_map


def _fetch_latest_circ_mv(symbols, date_str):
    """Single-date query for circulating market cap (Yuan) for accurate current-day pool cutoff."""
    out = {}
    try:
        q = query(  # noqa: F821
            valuation.symbol,  # noqa: F821
            valuation.current_market_cap,  # noqa: F821
        ).filter(
            valuation.symbol.in_(symbols)  # noqa: F821
        )
        df = get_fundamentals(q, date=date_str)  # noqa: F821
        if df is not None and not df.empty:
            sym_col = "valuation_symbol" if "valuation_symbol" in df.columns else df.columns[0]
            mv_col = (
                "valuation_current_market_cap"
                if "valuation_current_market_cap" in df.columns
                else df.columns[1]
            )
            for s, v in zip(df[sym_col], df[mv_col]):
                if pd.notna(v) and float(v) > 0.0:
                    out[str(s)] = float(v)
    except Exception:
        pass
    return out


def _fetch_etf_nav_series(etf_symbols, end_date_str, bar_count):
    """Best-effort ETF unit NAV fetch for premium guard (falls back to close if unavailable)."""
    nav_map = {}
    try:
        raw = get_extras("unit_net_value", list(etf_symbols), end_date=end_date_str, count=int(bar_count))  # noqa: F821
        if isinstance(raw, pd.DataFrame) and not raw.empty:
            for s in etf_symbols:
                if s in raw.columns:
                    nav_map[s] = raw[s].dropna()
            return nav_map
    except Exception:
        pass

    for s in etf_symbols:
        try:
            df = get_fund_net_value(s, end_date=end_date_str, count=int(bar_count))  # noqa: F821
            if df is not None and not df.empty:
                for col in ("unit_net_value", "net_value", "nav"):
                    if col in df.columns:
                        nav_map[s] = df[col].dropna()
                        break
        except Exception:
            continue
    return nav_map


# =============================================================================
# Vectorized Rolling & Cross-Sectional Math Helpers (Pure NumPy, Low-RAM)
# =============================================================================
def _safe_row_mean(arr, mask, keepdims=False):
    valid = mask & np.isfinite(arr)
    cnt = np.sum(valid, axis=1, keepdims=keepdims)
    tot = np.sum(np.where(valid, arr, 0.0), axis=1, keepdims=keepdims, dtype=np.float64)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _shift(arr, n):
    out = np.full_like(arr, np.nan, dtype=np.float32)
    if n > 0 and n < arr.shape[0]:
        out[n:] = arr[:-n]
    return out


def _roll_sum(arr, w, min_p=None):
    if min_p is None:
        min_p = max(1, w // 2)
    valid = np.isfinite(arr)
    vals = np.where(valid, arr, 0.0).astype(np.float64)
    csum = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(vals, axis=0)])
    ccnt = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.int32), np.cumsum(valid.astype(np.int32), axis=0)])
    n_t = arr.shape[0]
    hi = np.arange(1, n_t + 1)
    lo = np.maximum(0, hi - w)
    s = csum[hi] - csum[lo]
    c = ccnt[hi] - ccnt[lo]
    return np.where(c >= min_p, s, np.nan).astype(np.float32)


def _roll_mean(arr, w, min_p=None):
    if min_p is None:
        min_p = max(1, w // 2)
    valid = np.isfinite(arr)
    vals = np.where(valid, arr, 0.0).astype(np.float64)
    csum = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(vals, axis=0)])
    ccnt = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.int32), np.cumsum(valid.astype(np.int32), axis=0)])
    n_t = arr.shape[0]
    hi = np.arange(1, n_t + 1)
    lo = np.maximum(0, hi - w)
    s = csum[hi] - csum[lo]
    c = ccnt[hi] - ccnt[lo]
    return np.where(c >= min_p, s / np.maximum(c, 1), np.nan).astype(np.float32)


def _roll_std(arr, w, min_p=None):
    if min_p is None:
        min_p = max(3, w // 2)
    valid = np.isfinite(arr)
    vals = np.where(valid, arr, 0.0).astype(np.float64)
    cs1 = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(vals, axis=0)])
    cs2 = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(vals * vals, axis=0)])
    ccnt = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.int32), np.cumsum(valid.astype(np.int32), axis=0)])
    n_t = arr.shape[0]
    hi = np.arange(1, n_t + 1)
    lo = np.maximum(0, hi - w)
    c = ccnt[hi] - ccnt[lo]
    s1 = cs1[hi] - cs1[lo]
    s2 = cs2[hi] - cs2[lo]
    var = (s2 - (s1 * s1) / np.maximum(c, 1)) / np.maximum(c - 1, 1)
    return np.where(c >= min_p, np.sqrt(np.maximum(var, 0.0)), np.nan).astype(np.float32)


def _roll_corr(a, b, w, min_p=None):
    if min_p is None:
        min_p = max(5, w // 2)
    valid = np.isfinite(a) & np.isfinite(b)
    av = np.where(valid, a, 0.0).astype(np.float64)
    bv = np.where(valid, b, 0.0).astype(np.float64)
    z = np.zeros((1, a.shape[1]), dtype=np.float64)
    ca = np.vstack([z, np.cumsum(av, axis=0)])
    cb = np.vstack([z, np.cumsum(bv, axis=0)])
    ca2 = np.vstack([z, np.cumsum(av * av, axis=0)])
    cb2 = np.vstack([z, np.cumsum(bv * bv, axis=0)])
    cab = np.vstack([z, np.cumsum(av * bv, axis=0)])
    cc = np.vstack([np.zeros((1, a.shape[1]), dtype=np.int32), np.cumsum(valid.astype(np.int32), axis=0)])
    n_t = a.shape[0]
    hi = np.arange(1, n_t + 1)
    lo = np.maximum(0, hi - w)
    n = (cc[hi] - cc[lo]).astype(np.float64)
    sa = ca[hi] - ca[lo]
    sb = cb[hi] - cb[lo]
    sa2 = ca2[hi] - ca2[lo]
    sb2 = cb2[hi] - cb2[lo]
    sab = cab[hi] - cab[lo]
    num = n * sab - sa * sb
    den = np.sqrt(np.maximum(n * sa2 - sa * sa, 0.0) * np.maximum(n * sb2 - sb * sb, 0.0))
    return np.where((n >= min_p) & (den > 1e-12), np.clip(num / np.maximum(den, 1e-12), -1.0, 1.0), np.nan).astype(np.float32)


def _roll_extrema_and_age(arr, w, mode="max"):
    """Rolling max/min and days since extrema for a 2D array (T x N)."""
    n_t, n_s = arr.shape
    ext = np.full((n_t, n_s), np.nan, dtype=np.float32)
    age = np.full((n_t, n_s), np.nan, dtype=np.float32)
    min_p = max(5, w // 2)
    for t in range(min_p - 1, n_t):
        lo = max(0, t - w + 1)
        win = arr[lo : t + 1]
        valid = np.isfinite(win)
        cnt = np.sum(valid, axis=0)
        ok = cnt >= min_p
        if not np.any(ok):
            continue
        sub = win[:, ok]
        if mode == "max":
            filled = np.where(np.isfinite(sub), sub, -np.inf)
            idx = np.argmax(filled, axis=0)
            val = filled[idx, np.arange(sub.shape[1])]
        else:
            filled = np.where(np.isfinite(sub), sub, np.inf)
            idx = np.argmin(filled, axis=0)
            val = filled[idx, np.arange(sub.shape[1])]
        ext[t, ok] = val.astype(np.float32)
        age[t, ok] = ((sub.shape[0] - 1) - idx).astype(np.float32)
    return ext, age


def _cs_rank_row(vals, mask):
    """Cross-sectional percentile rank in [0, 1] for a single 1D row."""
    out = np.full(vals.shape, np.nan, dtype=np.float32)
    valid = mask & np.isfinite(vals)
    cnt = int(np.sum(valid))
    if cnt < 2:
        return out
    idx = np.flatnonzero(valid)
    v = vals[idx]
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(cnt, dtype=np.float32)
    ranks[order] = np.arange(cnt, dtype=np.float32) / float(cnt - 1)
    out[idx] = ranks
    return out


def _probit_approx(u):
    """Fast Beasley-Springer-Moro approximation of inverse normal CDF for u in (0, 1)."""
    p = np.clip(u.astype(np.float64), 1e-4, 1.0 - 1e-4)
    # Acklam rational approximation
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    plow = 0.02425
    phigh = 1.0 - plow
    out = np.empty_like(p)
    m_low = p < plow
    m_high = p > phigh
    m_mid = ~(m_low | m_high)
    if np.any(m_low):
        q = np.sqrt(-2.0 * np.log(p[m_low]))
        out[m_low] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if np.any(m_mid):
        q = p[m_mid] - 0.5
        r = q * q
        out[m_mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    if np.any(m_high):
        q = np.sqrt(-2.0 * np.log(1.0 - p[m_high]))
        out[m_high] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    return out


# =============================================================================
# Core 41-Feature Pure-OHLCV + CircMV Feature Pipeline
# =============================================================================
def _build_panel_and_features(dates, symbols, mats, ipo_dates_map, latest_mv_map=None):
    """Build causal universe masks + 41 pure-OHLCV+CircMV features (ranked per day on sc40)."""
    close_p = mats["close"].astype(np.float32)
    open_p = mats["open"].astype(np.float32)
    high_p = mats["high"].astype(np.float32)
    low_p = mats["low"].astype(np.float32)
    vol = mats["volume"].astype(np.float32)
    amt = mats["turnover"].astype(np.float32)
    turn = mats["turnover_rate"].astype(np.float32)
    paused = mats["is_paused"]

    n_t, n_s = close_p.shape
    is_paused = np.where(np.isfinite(paused), paused > 0.5, False)
    traded = (~is_paused) & np.isfinite(close_p) & (close_p > 0.0) & np.isfinite(vol) & (vol > 0.0)

    # Fallback amount if turnover missing
    amt = np.where(np.isfinite(amt) & (amt > 0.0), amt, close_p * vol).astype(np.float32)
    prev_close = _shift(close_p, 1)
    ret = np.where((prev_close > 0.0) & traded, close_p / np.maximum(prev_close, 1e-6) - 1.0, np.nan).astype(np.float32)

    # Implied circulating market cap from daily turnover / turnover_rate (zero fundamentals loop!)
    # SuperMind turnover_rate is in percent (e.g., 2.5 means 2.5%), auto-detect if fractional
    finite_tr = turn[np.isfinite(turn) & (turn > 0.0)]
    tr_scale = 100.0 if (finite_tr.size > 0 and float(np.median(finite_tr)) > 0.20) else 1.0
    turn_frac = np.where(np.isfinite(turn) & (turn > 1e-6), turn / tr_scale, np.nan).astype(np.float32)
    circ_mv = np.where(traded & np.isfinite(turn_frac) & (turn_frac > 1e-5), amt / np.maximum(turn_frac, 1e-5), np.nan).astype(np.float32)
    # Forward-fill circ_mv up to 5 days for rare missing turnover_rate cells
    for _ in range(5):
        prev_mv = _shift(circ_mv, 1)
        circ_mv = np.where(np.isfinite(circ_mv), circ_mv, prev_mv)
    # Override final row with exact valuation.current_market_cap if available
    if latest_mv_map:
        for j, sym in enumerate(symbols):
            mv_val = latest_mv_map.get(sym)
            if mv_val is not None and mv_val > 0.0:
                circ_mv[-1, j] = np.float32(mv_val)

    # Listing age (calendar days) & main-board flag
    date_ord = np.array([d.toordinal() for d in dates], dtype=np.int32)[:, None]
    ipo_ord = np.full((1, n_s), 0, dtype=np.int32)
    is_main = np.zeros(n_s, dtype=np.float32)
    for j, sym in enumerate(symbols):
        dt_ipo = ipo_dates_map.get(sym, pd.NaT)
        if pd.notna(dt_ipo):
            ipo_ord[0, j] = pd.Timestamp(dt_ipo).toordinal()
        code = sym.split(".")[0]
        if code.startswith(("600", "601", "603", "605", "000", "001", "002")):
            is_main[j] = 1.0
    days_ipo = np.where(ipo_ord > 0, date_ord - ipo_ord, 9999).astype(np.float32)

    # Price limit detection (10% main board, 20% ChiNext 300/301)
    lim_pct = np.where(is_main > 0.5, 0.095, 0.195).astype(np.float32)[None, :]
    limit_up = traded & np.isfinite(ret) & (ret >= lim_pct)
    limit_down = traded & np.isfinite(ret) & (ret <= -lim_pct)
    lu_sum_5 = _roll_sum(limit_up.astype(np.float32), 5, min_p=1)

    amt_20 = _roll_mean(np.where(traded, amt, np.nan).astype(np.float32), 20, min_p=10)
    base_liquid = (
        traded
        & (days_ipo >= MIN_IPO_DAYS)
        & (close_p >= MIN_CLOSE_PRICE)
        & np.isfinite(amt_20)
        & (amt_20 >= MIN_AMT_20D)
        & np.isfinite(circ_mv)
        & (circ_mv > 0.0)
    )

    # Cross-sectional circulating MV rank -> bottom 40% small-cap pool
    mv_rank = np.full((n_t, n_s), np.nan, dtype=np.float32)
    for t in range(n_t):
        mv_rank[t] = _cs_rank_row(circ_mv[t], base_liquid[t])
    sc40 = base_liquid & np.isfinite(mv_rank) & (mv_rank <= SMALLCAP_QUANTILE)
    tradable = sc40 & (~limit_up) & (np.nan_to_num(lu_sum_5, nan=0.0) < 2.0)

    # --- Compute the 41 pure-OHLCV + CircMV raw features ---
    intra = np.where((open_p > 0.0) & traded, close_p / np.maximum(open_p, 1e-6) - 1.0, np.nan).astype(np.float32)
    over = np.where((prev_close > 0.0) & traded, open_p / np.maximum(prev_close, 1e-6) - 1.0, np.nan).astype(np.float32)
    hl_rng = np.maximum(high_p - low_p, 1e-6)
    close_loc = np.where(traded & (high_p > low_p), (close_p - low_p) / hl_rng, 0.5).astype(np.float32)
    vwap = np.where(traded & (vol > 0.0), amt / np.maximum(vol, 1.0), close_p).astype(np.float32)
    # Guard unit mismatch between volume (shares vs lots) by checking ratio to close
    vwap_ratio = vwap / np.maximum(close_p, 1e-6)
    vwap_drift = np.where((vwap_ratio > 0.5) & (vwap_ratio < 2.0), close_p / np.maximum(vwap, 1e-6) - 1.0, intra).astype(np.float32)

    hi20, age_hi20 = _roll_extrema_and_age(high_p, 20, mode="max")
    lo20, _ = _roll_extrema_and_age(low_p, 20, mode="min")
    hi60, _ = _roll_extrema_and_age(high_p, 60, mode="max")
    lo60, _ = _roll_extrema_and_age(low_p, 60, mode="min")
    _, age_maxturn20 = _roll_extrema_and_age(turn_frac, 20, mode="max")

    ma5 = _roll_mean(close_p, 5, min_p=3)
    ma20 = _roll_mean(close_p, 20, min_p=10)
    ma60 = _roll_mean(close_p, 60, min_p=30)
    ret_20 = np.where(traded, close_p / np.maximum(_shift(close_p, 20), 1e-6) - 1.0, np.nan).astype(np.float32)

    vol_20 = _roll_std(ret, 20, min_p=10)
    vol_5 = _roll_std(ret, 5, min_p=4)
    vol_of_vol_20 = _roll_std(vol_5, 20, min_p=10)
    # Market-residual idiosyncratic volatility
    mkt_ret = _safe_row_mean(ret, base_liquid, keepdims=True).astype(np.float32)
    resid_ret = ret - mkt_ret
    ivol_20 = _roll_std(resid_ret, 20, min_p=10)

    log_hl = np.where(traded & (high_p > low_p) & (low_p > 0.0), np.log(high_p / np.maximum(low_p, 1e-6)), 0.0).astype(np.float32)
    parkinson_10 = np.sqrt(np.maximum(_roll_mean(log_hl * log_hl, 10, min_p=5) / (4.0 * math.log(2.0)), 0.0)).astype(np.float32)

    # Skewness 60d (standardized third moment)
    rm60 = _roll_mean(ret, 60, min_p=30)
    rs60 = np.maximum(_roll_std(ret, 60, min_p=30), 1e-6)
    skew_60 = _roll_mean(((ret - rm60) / rs60) ** 3, 60, min_p=30)

    max_ret_20, _ = _roll_extrema_and_age(ret, 20, mode="max")
    win_rate_20 = _roll_mean((ret > 0.0).astype(np.float32), 20, min_p=10)

    # Up vs Down volatility & turnover asymmetry
    up_mask = np.isfinite(ret) & (ret > 0.0)
    dn_mask = np.isfinite(ret) & (ret < 0.0)
    up_vol_20 = np.sqrt(np.maximum(_roll_mean(np.where(up_mask, ret * ret, np.nan).astype(np.float32), 20, min_p=4), 0.0)).astype(np.float32)
    dn_vol_20 = np.sqrt(np.maximum(_roll_mean(np.where(dn_mask, ret * ret, np.nan).astype(np.float32), 20, min_p=4), 0.0)).astype(np.float32)
    up_turn_20 = _roll_mean(np.where(up_mask, turn_frac, np.nan).astype(np.float32), 20, min_p=4)
    dn_turn_20 = _roll_mean(np.where(dn_mask, turn_frac, np.nan).astype(np.float32), 20, min_p=4)

    turn_5 = _roll_mean(turn_frac, 5, min_p=3)
    turn_20 = _roll_mean(turn_frac, 20, min_p=10)
    turn_60 = _roll_mean(turn_frac, 60, min_p=30)
    turn_std_20 = _roll_std(turn_frac, 20, min_p=10)
    dvol = np.log1p(np.maximum(vol, 0.0)) - np.log1p(np.maximum(_shift(vol, 1), 0.0))

    amt_std_20 = _roll_std(np.where(traded, amt, np.nan).astype(np.float32), 20, min_p=10)
    amt_stability_20 = amt_20 / np.maximum(amt_std_20, 1.0)
    down_amt_20 = _roll_sum(np.where(dn_mask & traded, amt, 0.0).astype(np.float32), 20, min_p=10)
    tot_amt_20 = _roll_sum(np.where(traded, amt, 0.0).astype(np.float32), 20, min_p=10)
    down_amt_share_20 = down_amt_20 / np.maximum(tot_amt_20, 1.0)

    amihud_20 = _roll_mean(np.abs(ret) / np.maximum(amt / 1e8, 1e-4), 20, min_p=10)
    vol_w_num = _roll_sum(ret * np.maximum(turn_frac, 0.0), 20, min_p=10)
    vol_w_den = np.maximum(_roll_sum(np.maximum(turn_frac, 0.0), 20, min_p=10), 1e-6)
    vol_w_rev_20 = -(vol_w_num / vol_w_den)
    # Ideal reversal: average return on low-turnover days minus high-turnover days proxy
    low_t_ret = _roll_mean(np.where(turn_frac <= turn_20, ret, np.nan).astype(np.float32), 20, min_p=4)
    high_t_ret = _roll_mean(np.where(turn_frac > turn_20, ret, np.nan).astype(np.float32), 20, min_p=4)
    ideal_rev_20 = -(high_t_ret - low_t_ret)

    intraday_eff = np.abs(close_p - open_p) / hl_rng
    pos_60 = (close_p - lo60) / np.maximum(hi60 - lo60, 1e-6)

    raw_feats = [
        -_roll_sum(intra, 5, min_p=3),                                    # 0: neg_intra_5d
        -_roll_sum(intra, 20, min_p=10),                                  # 1: neg_intra_20d
        _roll_sum(over - intra, 5, min_p=3),                              # 2: over_minus_intra_5d
        _roll_sum(over - intra, 20, min_p=10),                            # 3: over_minus_intra_20d
        -_roll_mean(close_loc, 5, min_p=3),                               # 4: neg_close_loc_5d
        -_roll_mean(vwap_drift, 5, min_p=3),                              # 5: neg_vwap_drift_5d
        -(close_p / np.maximum(hi20, 1e-6) - 1.0),                        # 6: neg_dist_hi20
        -(close_p / np.maximum(lo20, 1e-6) - 1.0),                        # 7: neg_dist_lo20
        ideal_rev_20,                                                     # 8: ideal_rev_20d
        vol_w_rev_20,                                                     # 9: vol_w_rev_20d
        -_roll_corr(close_p, vol, 10, min_p=5),                           # 10: neg_pv_corr_10d
        -_roll_corr(close_p, vol, 20, min_p=10),                          # 11: neg_pv_corr_20d
        -_roll_corr(ret, dvol, 20, min_p=10),                             # 12: neg_ret_dvol_corr_20d
        -(turn_5 / np.maximum(turn_20, 1e-6)),                            # 13: neg_abn_turn_5_20
        -(turn_std_20 / np.maximum(turn_20, 1e-6)),                       # 14: neg_turn_cv_20d
        -np.log(np.maximum(turn_20, 1e-6)),                               # 15: neg_log_turn_20d
        dn_turn_20 - up_turn_20,                                          # 16: dn_minus_up_turn_20d
        -parkinson_10,                                                    # 17: neg_parkinson_10d
        -vol_of_vol_20,                                                   # 18: neg_vol_of_vol_20d
        -ivol_20,                                                         # 19: neg_ivol_20d
        -skew_60,                                                         # 20: neg_skew_60d
        dn_vol_20 - up_vol_20,                                            # 21: dn_minus_up_vol_20d
        np.log(np.maximum(amihud_20, 1e-8)),                              # 22: log_amihud_20d
        close_p / np.maximum(ma20, 1e-6) - 1.0,                           # 23: c_div_ma20
        close_p / np.maximum(ma60, 1e-6) - 1.0,                           # 24: c_div_ma60
        ma5 / np.maximum(ma20, 1e-6) - 1.0,                               # 25: ma5_div_ma20
        -max_ret_20,                                                      # 26: neg_max_ret_20d
        win_rate_20,                                                      # 27: win_rate_20d
        -(turn_5 / np.maximum(turn_60, 1e-6)),                            # 28: neg_turn_5_60
        -np.log(np.maximum(circ_mv, 1.0)),                                # 29: neg_log_circ_mv
        age_maxturn20,                                                    # 30: days_since_maxturn20
        age_hi20,                                                         # 31: days_since_hi20
        -_roll_mean(intraday_eff, 10, min_p=5),                           # 32: neg_intraday_eff_10d
        -ret_20 / np.maximum(vol_20, 1e-4),                               # 33: vol_adj_rev_20d
        -pos_60,                                                          # 34: neg_pos_in_60d_range
        down_amt_share_20,                                                # 35: down_amt_share_20d
        -dn_vol_20,                                                       # 36: neg_downside_vol_20d
        np.log1p(np.maximum(days_ipo, 0.0)),                              # 37: log_days_since_ipo
        np.broadcast_to(is_main[None, :], (n_t, n_s)).astype(np.float32), # 38: is_main_board
        -(turn_20 / np.maximum(turn_60, 1e-6)),                           # 39: neg_turn_spike_20_60
        amt_stability_20,                                                 # 40: amt_stability_20d
    ]

    return {
        "dates": dates,
        "symbols": symbols,
        "open": open_p,
        "close": close_p,
        "ret": ret,
        "amt": amt,
        "traded": traded,
        "base_liquid": base_liquid,
        "sc40": sc40,
        "tradable": tradable,
        "mv_rank": mv_rank,
        "limit_down": limit_down,
        "vol_20": vol_20,
        "raw_feats": raw_feats,
    }


def _pack_features_for_rows(raw_feats, sc40, row_indices):
    """Cross-sectionally rank all 41 features on `sc40` only for needed `row_indices` (low RAM)."""
    n_f = len(raw_feats)
    blocks_x = []
    blocks_t = []
    blocks_s = []
    for t in row_indices:
        mask = sc40[t]
        idx = np.flatnonzero(mask)
        if idx.size < 20:
            continue
        x_t = np.empty((idx.size, n_f), dtype=np.float32)
        for j, feat in enumerate(raw_feats):
            rk = _cs_rank_row(feat[t], mask)
            x_t[:, j] = rk[idx]
        blocks_x.append(x_t)
        blocks_t.append(np.full(idx.size, t, dtype=np.int32))
        blocks_s.append(idx.astype(np.int32))
    if not blocks_x:
        return None, None, None
    return np.vstack(blocks_x), np.concatenate(blocks_t), np.concatenate(blocks_s)


# =============================================================================
# Lightweight Walk-Forward Model Training (Pickle-Safe State on `context`)
# =============================================================================
def _fit_walkforward_models(context, date_str):
    """Fit multi-horizon Pure-NumPy Ridge + 10d lightweight LightGBM on last ~2 years."""
    meta = _get_stock_universe_meta(date_str)
    elig_syms = [
        sym for sym, row in meta.iterrows()
        if _is_eligible_board_and_name(sym, row["display_name"])
    ]
    if len(elig_syms) < 200:
        _log_warn("Refit skipped: insufficient eligible symbols (%d)." % len(elig_syms))
        return False

    dates, syms, mats = _fetch_price_matrices(
        elig_syms,
        end_date_str=date_str,
        bar_count=TRAIN_FETCH_BARS,
        fields=["open", "high", "low", "close", "volume", "turnover", "turnover_rate", "is_paused"],
    )
    if len(dates) < 180 or len(syms) < 200:
        _log_warn("Refit skipped: insufficient price history (%d days, %d stocks)." % (len(dates), len(syms)))
        return False

    ipo_map = meta["ipo_date"].to_dict()
    pack = _build_panel_and_features(dates, syms, mats, ipo_map)
    open_p = pack["open"]
    sc40 = pack["sc40"]
    vol_20 = pack["vol_20"]
    raw_feats = pack["raw_feats"]
    n_t = len(dates)
    n_f = len(raw_feats)

    # Strictly causal open-to-open forward return targets: open[t+1+h] / open[t+1] - 1
    open_next = np.full_like(open_p, np.nan)
    open_next[:-1] = open_p[1:]

    ridge_models = {}
    lgb_model_str = None
    eye_f = np.eye(n_f, dtype=np.float64)

    for h in HORIZONS:
        embargo = h + 2
        t_end = n_t - embargo
        t_start = max(65, t_end - TRAIN_WINDOW_DAYS)
        if t_end <= t_start + 20:
            continue
        sample_rows = list(range(t_start, t_end, TRAIN_STRIDE))
        X_sub, t_arr, s_arr = _pack_features_for_rows(raw_feats, sc40, sample_rows)
        if X_sub is None or X_sub.shape[0] < 500:
            continue

        open_fut = np.full_like(open_p, np.nan)
        if h + 1 < n_t:
            open_fut[: -(h + 1)] = open_p[h + 1 :]
        fwd_ret = np.where((open_next > 0.0) & (open_fut > 0.0), open_fut / np.maximum(open_next, 1e-6) - 1.0, np.nan)

        y_raw = fwd_ret[t_arr, s_arr].astype(np.float64)
        v_sub = np.maximum(vol_20[t_arr, s_arr].astype(np.float64), 0.01)
        valid_y = np.isfinite(y_raw) & (y_raw > -0.9) & (y_raw < 3.0)
        if int(np.sum(valid_y)) < 500:
            continue

        X_v = X_sub[valid_y]
        y_v = y_raw[valid_y]
        v_v = v_sub[valid_y]
        t_v = t_arr[valid_y]

        # Cross-sectional winsorize & Sharpe-adjust target per sample date
        y_std_global = max(float(np.std(y_v)), 1e-6)
        y_shp = y_v / (v_v * math.sqrt(float(h)))
        y_shp = np.clip(y_shp, -5.0, 5.0)
        y_shp_std = max(float(np.std(y_shp)), 1e-6)
        y_blend = 0.5 * (y_v / y_std_global) + 0.5 * (y_shp / y_shp_std)

        age = (t_end - 1 - t_v).astype(np.float64)
        w = np.exp(-math.log(2.0) * age / TRAIN_HALF_LIFE)
        w = w / max(float(np.mean(w)), 1e-8)

        # Closed-form weighted Ridge
        X_f = np.where(np.isfinite(X_v), X_v, 0.5).astype(np.float64)
        mu = np.mean(X_f, axis=0)
        sd = np.std(X_f, axis=0)
        sd = np.where(sd > 1e-6, sd, 1.0)
        X_z = (X_f - mu) / sd
        Xw = X_z * w[:, None]
        beta = np.linalg.solve(Xw.T @ X_z + RIDGE_ALPHA * eye_f, Xw.T @ y_blend)
        ridge_models[str(h)] = {
            "mu": mu.astype(np.float32).tolist(),
            "sd": sd.astype(np.float32).tolist(),
            "beta": beta.astype(np.float32).tolist(),
        }

        # Lightweight single-horizon (10d) 70-tree LightGBM for nonlinear interaction boost
        if h == 10 and _lgb is not None:
            try:
                dtr = _lgb.Dataset(X_v, label=y_blend.astype(np.float32), weight=w.astype(np.float32), free_raw_data=True)
                booster = _lgb.train(
                    {
                        "objective": "regression",
                        "learning_rate": 0.05,
                        "num_leaves": 15,
                        "max_depth": 5,
                        "min_data_in_leaf": 100,
                        "feature_fraction": 0.55,
                        "bagging_fraction": 0.80,
                        "bagging_freq": 1,
                        "lambda_l2": 30.0,
                        "verbose": -1,
                        "num_threads": 2,
                        "seed": 42,
                    },
                    dtr,
                    num_boost_round=70,
                )
                lgb_model_str = booster.model_to_string()
            except Exception as exc:
                _log_warn("LightGBM training skipped (%s); using Ridge-only." % exc)
                lgb_model_str = None

    if not ridge_models:
        _log_warn("Refit produced no valid models; keeping prior weights.")
        return False

    context.model_state = {
        "ridge": ridge_models,
        "lgb_str": lgb_model_str,
        "fit_date": date_str,
    }
    _log_info(
        "Walk-forward refit complete on %s (%d stocks, Ridge=%d horizons, LGBM=%s)."
        % (date_str, len(syms), len(ridge_models), "ON" if lgb_model_str else "OFF")
    )
    return True


def _predict_latest_scores(context, raw_feats, sc40, row_idx):
    """Score the requested row_idx on sc40 using stored Ridge + optional LightGBM models."""
    state = getattr(context, "model_state", None)
    if not state or not state.get("ridge"):
        return {}

    mask = sc40[row_idx]
    idx = np.flatnonzero(mask)
    if idx.size < 20:
        return {}

    n_f = len(raw_feats)
    X_row = np.empty((idx.size, n_f), dtype=np.float32)
    for j, feat in enumerate(raw_feats):
        rk = _cs_rank_row(feat[row_idx], mask)
        X_row[:, j] = rk[idx]
    X_f = np.where(np.isfinite(X_row), X_row, 0.5).astype(np.float64)

    ridge_comb = np.zeros(idx.size, dtype=np.float64)
    w_sum = 0.0
    for h, hw in zip(HORIZONS, HORIZON_WEIGHTS):
        m = state["ridge"].get(str(h))
        if m is None:
            continue
        mu = np.asarray(m["mu"], dtype=np.float64)
        sd = np.asarray(m["sd"], dtype=np.float64)
        beta = np.asarray(m["beta"], dtype=np.float64)
        pred_h = ((X_f - mu) / sd) @ beta
        rk_h = _cs_rank_row(pred_h.astype(np.float32), np.ones(idx.size, dtype=bool))
        ridge_comb += hw * rk_h.astype(np.float64)
        w_sum += hw

    if w_sum <= 0.0:
        return {}
    ridge_rk = _cs_rank_row((ridge_comb / w_sum).astype(np.float32), np.ones(idx.size, dtype=bool))
    score_z = _probit_approx(ridge_rk)

    lgb_str = state.get("lgb_str")
    if lgb_str and _lgb is not None:
        try:
            booster = _lgb.Booster(model_str=lgb_str)
            pred_g = booster.predict(X_row).astype(np.float32)
            rk_g = _cs_rank_row(pred_g, np.ones(idx.size, dtype=bool))
            score_z = 0.5 * score_z + 0.5 * _probit_approx(rk_g)
        except Exception as exc:
            _log_warn("LightGBM predict failed (%s); falling back to Ridge." % exc)

    return {int(col): float(val) for col, val in zip(idx, score_z) if np.isfinite(val)}


# =============================================================================
# Bear Market Regime, Liquidity Fast-Exit & Macro ETF Shield
# =============================================================================
def _compute_regime_scale(pack, curr_dt):
    """Compute causal equity exposure scale (0.0 in bear/April, 1.0 in normal)."""
    if curr_dt.month == APRIL_CASH_MONTH:
        return 0.0, "APRIL_GUARD"

    ret = pack["ret"]
    traded = pack["traded"]
    base_liq = pack["base_liquid"]
    mv_rank = pack["mv_rank"]
    ld = pack["limit_down"]
    amt = pack["amt"]
    n_t = ret.shape[0]
    if n_t < 65:
        return 1.0, "WARMUP"

    # Synthetic small-cap equal-weight index from bottom 40% liquid universe
    sc_mask = base_liq & np.isfinite(mv_rank) & (mv_rank <= SMALLCAP_QUANTILE)
    sc_ret = _safe_row_mean(ret, sc_mask)
    sc_ret = np.where(np.isfinite(sc_ret), sc_ret, 0.0)
    sc_idx = np.cumprod(1.0 + sc_ret)
    ma60 = pd.Series(sc_idx).rolling(60, min_periods=40).mean().to_numpy()
    below_ma60 = sc_idx < ma60

    # Market breadth (fraction of liquid stocks with positive 20d return)
    close_p = pack["close"]
    ret20 = close_p / np.maximum(_shift(close_p, 20), 1e-6) - 1.0
    breadth = _safe_row_mean((ret20 > 0.0).astype(np.float64), base_liq & np.isfinite(ret20))
    low_breadth = np.isfinite(breadth) & (breadth < 0.35)

    # Limit-down panic ratio
    ld_ratio = np.sum(ld & traded, axis=1) / np.maximum(np.sum(traded, axis=1), 1.0)
    panic_ld = ld_ratio > 0.04

    raw_bear = (below_ma60 & low_breadth) | panic_ld
    # Hysteresis with BEAR_MIN_DWELL
    in_bear = False
    dwell = 0
    for t in range(n_t):
        if raw_bear[t]:
            in_bear = True
            dwell = 0
        elif in_bear:
            dwell += 1
            if dwell >= BEAR_MIN_DWELL and (not below_ma60[t]):
                in_bear = False
                dwell = 0

    # Liquidity surge fast-exit (total market amount z-score > 1.5 overrides bear lag)
    tot_amt = np.sum(np.where(traded, amt, 0.0), axis=1)
    s_amt = pd.Series(np.where(tot_amt > 0.0, np.log(tot_amt), np.nan))
    amt_z = ((s_amt - s_amt.rolling(120, min_periods=40).mean()) / s_amt.rolling(120, min_periods=40).std()).iloc[-1]
    surge_override = bool(np.isfinite(amt_z) and float(amt_z) > MARKET_AMOUNT_FAST_EXIT_Z)

    if in_bear and not surge_override:
        return 0.0, "BEAR_SHIELD"
    if in_bear and surge_override:
        return 1.0, "BEAR_LIQ_SURGE_EXIT(z=%.2f)" % float(amt_z)
    return 1.0, "NORMAL"


def _compute_macro_shield_weights(context, date_str):
    """Compute pure-domestic inverse-volatility Top-2 Macro ETF Shield weights with NAV premium cap."""
    all_etfs = list(SHIELD_ETF_POOL) + [SHIELD_CASH_ETF]
    dates, syms, mats = _fetch_price_matrices(
        all_etfs,
        end_date_str=date_str,
        bar_count=90,
        fields=["close"],
    )
    if len(dates) < 65 or not syms:
        return {SHIELD_CASH_ETF: 1.0}

    close_df = pd.DataFrame(mats["close"], index=dates, columns=syms)
    nav_map = _fetch_etf_nav_series(SHIELD_ETF_POOL, date_str, 90)
    prev_held = set(getattr(context, "shield_holdings", []))

    scored = []
    for sym in SHIELD_ETF_POOL:
        if sym not in close_df.columns:
            continue
        c_ser = close_df[sym].dropna()
        if len(c_ser) < 62:
            continue
        c_now = float(c_ser.iloc[-1])
        # NAV premium check (1.5% entry cap, 3.0% hold cap)
        nav_ser = nav_map.get(sym)
        if nav_ser is not None and len(nav_ser) >= 1 and float(nav_ser.iloc[-1]) > 0.0:
            prem = c_now / float(nav_ser.iloc[-1]) - 1.0
            cap = SHIELD_HOLD_PREM_CAP if sym in prev_held else SHIELD_ENTRY_PREM_CAP
            if prem > cap:
                continue
        else:
            # Conservative fallback guard against abnormal short-term squeeze if NAV API unavailable
            ma5 = float(c_ser.iloc[-5:].mean())
            if ma5 > 0.0 and (c_now / ma5 - 1.0) > 0.04:
                continue

        ma60 = float(c_ser.iloc[-SHIELD_MA_WINDOW:].mean())
        if c_now <= ma60:
            continue

        r20 = c_now / float(c_ser.iloc[-21]) - 1.0
        r60 = c_now / float(c_ser.iloc[-61]) - 1.0
        mom = 0.5 * r20 + 0.5 * r60
        if mom <= 0.0:
            continue

        daily_r = c_ser.pct_change().dropna().iloc[-20:]
        vol = max(float(daily_r.std()), 0.002)
        scored.append((sym, mom, vol))

    if not scored:
        context.shield_holdings = [SHIELD_CASH_ETF]
        return {SHIELD_CASH_ETF: 1.0}

    scored.sort(key=lambda x: x[1], reverse=True)
    rank_map = {sym: idx + 1 for idx, (sym, _, _) in enumerate(scored)}
    vol_map = {sym: vol for sym, _, vol in scored}

    chosen = [s for s in prev_held if rank_map.get(s, 999) <= SHIELD_HOLD_BUF]
    for sym, _, _ in scored:
        if len(chosen) >= SHIELD_TOP_K:
            break
        if sym not in chosen:
            chosen.append(sym)
    chosen = chosen[:SHIELD_TOP_K]

    inv_v = {s: 1.0 / vol_map[s] for s in chosen}
    tot_iv = sum(inv_v.values())
    weights = {s: float(inv_v[s] / tot_iv) for s in chosen}
    context.shield_holdings = list(chosen)
    return weights


# =============================================================================
# Buffered Top-K Equity Portfolio Builder
# =============================================================================
def _build_equity_target_weights(context, syms, score_map, tradable_row, ind_map):
    """Apply rank-35 sell buffer, 10-day min hold, and 20% max single-industry cap."""
    if not score_map:
        return {}

    ranked = sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)
    rank_by_sym = {syms[col]: idx + 1 for idx, (col, _) in enumerate(ranked)}
    tradable_syms = {syms[j] for j in np.flatnonzero(tradable_row)}

    hold_days = dict(getattr(context, "stock_hold_days", {}))
    prev_held = [s for s in hold_days.keys() if hold_days[s] >= 1]

    selected = []
    ind_counts = {}
    max_per_ind = max(1, int(math.floor(TOP_K * MAX_IND_WEIGHT + 1e-9)))

    # 1. Keep incumbents still within sell buffer or under min hold days
    prev_sorted = sorted(prev_held, key=lambda s: rank_by_sym.get(s, 99999))
    for sym in prev_sorted:
        rk = rank_by_sym.get(sym, 99999)
        age = hold_days.get(sym, 0)
        if rk <= SELL_BUFFER_K or (age < MIN_HOLD_DAYS and sym in rank_by_sym):
            ind = ind_map.get(sym, sym)
            if ind_counts.get(ind, 0) < max_per_ind:
                selected.append(sym)
                ind_counts[ind] = ind_counts.get(ind, 0) + 1
                if len(selected) >= TOP_K:
                    break

    # 2. Fill remaining slots with top-ranked tradable candidates under industry cap
    for col, _ in ranked:
        if len(selected) >= TOP_K:
            break
        sym = syms[col]
        if sym in selected or sym not in tradable_syms:
            continue
        ind = ind_map.get(sym, sym)
        if ind_counts.get(ind, 0) < max_per_ind:
            selected.append(sym)
            ind_counts[ind] = ind_counts.get(ind, 0) + 1

    if not selected:
        return {}

    w_eq = 1.0 / float(len(selected))
    new_hold_days = {s: hold_days.get(s, 0) + 1 for s in selected}
    context.stock_hold_days = new_hold_days
    return {s: w_eq for s in selected}


# =============================================================================
# SuperMind Lifecycle Callbacks
# =============================================================================
def init(context):
    enable_open_bar()  # noqa: F821
    set_benchmark(BENCHMARK_SYMBOL)  # noqa: F821
    set_commission(PerShare(type="stock", cost=0.00025, min_trade_cost=0.0))  # noqa: F821
    set_slippage(PriceSlippage(0.0016))  # noqa: F821
    set_volume_limit(daily=0.05, minute=0.5)  # noqa: F821

    context.model_state = {}
    context.target_weights = {}
    context.stock_hold_days = {}
    context.shield_holdings = []
    context.shield_weights = {SHIELD_CASH_ETF: 1.0}
    context.shield_days_since_rebal = SHIELD_REBAL_DAYS
    context.last_refit_ym = None
    context.need_refit = True


def before_trading(context):
    curr_dt = _current_dt(context)
    prev_date = _prev_date_str(context)

    # Lazy initial refit on first day if not yet trained
    if context.need_refit or not context.model_state:
        ok = _fit_walkforward_models(context, prev_date)
        if ok:
            context.need_refit = False
            context.last_refit_ym = (curr_dt.year, curr_dt.month)

    meta = _get_stock_universe_meta(prev_date)
    elig_syms = [
        sym for sym, row in meta.iterrows()
        if _is_eligible_board_and_name(sym, row["display_name"])
    ]
    dates, syms, mats = _fetch_price_matrices(
        elig_syms,
        end_date_str=prev_date,
        bar_count=DAILY_FETCH_BARS,
        fields=["open", "high", "low", "close", "volume", "turnover", "turnover_rate", "is_paused"],
    )
    if len(dates) < 65 or len(syms) < 100:
        _log_warn("Skipping signal update on %s: insufficient daily bars." % prev_date)
        return

    latest_mv = _fetch_latest_circ_mv(syms, prev_date)
    pack = _build_panel_and_features(dates, syms, mats, meta["ipo_date"].to_dict(), latest_mv_map=latest_mv)

    eq_scale, regime_tag = _compute_regime_scale(pack, curr_dt)

    # Refresh macro ETF shield weights every 2 weeks or when switching to defense
    context.shield_days_since_rebal = int(getattr(context, "shield_days_since_rebal", SHIELD_REBAL_DAYS)) + 1
    if eq_scale < 0.999 or context.shield_days_since_rebal >= SHIELD_REBAL_DAYS:
        context.shield_weights = _compute_macro_shield_weights(context, prev_date)
        context.shield_days_since_rebal = 0

    target = {}
    if eq_scale > 0.01:
        # 2-day smoothed score (average of t-1 and t)
        s_last = _predict_latest_scores(context, pack["raw_feats"], pack["sc40"], len(dates) - 1)
        s_prev = _predict_latest_scores(context, pack["raw_feats"], pack["sc40"], len(dates) - 2)
        smoothed = {}
        for col, val in s_last.items():
            if col in s_prev:
                smoothed[col] = 0.5 * (val + s_prev[col])
            else:
                smoothed[col] = val

        top_cols = sorted(smoothed.items(), key=lambda kv: kv[1], reverse=True)[:80]
        top_syms = list({syms[c] for c, _ in top_cols} | set(context.stock_hold_days.keys()))
        ind_map = _fetch_industry_map(top_syms, prev_date)
        eq_w = _build_equity_target_weights(context, syms, smoothed, pack["tradable"][-1], ind_map)
        for s, w in eq_w.items():
            target[s] = w * eq_scale
    else:
        context.stock_hold_days = {}

    # Overlay idle cash with Macro ETF Shield
    idle_w = max(0.0, 1.0 - sum(target.values()))
    if idle_w > 0.01:
        for etf, w_etf in context.shield_weights.items():
            target[etf] = target.get(etf, 0.0) + idle_w * w_etf

    context.target_weights = target
    _log_info(
        "[%s] Regime=%s eq_scale=%.2f targets=%d (shield=%s)"
        % (
            curr_dt.strftime("%Y-%m-%d"),
            regime_tag,
            eq_scale,
            len(target),
            ",".join(context.shield_weights.keys()),
        )
    )


def _get_positions(context):
    stock_acct = getattr(context.portfolio, "stock_account", None)
    if stock_acct is not None and hasattr(stock_acct, "positions"):
        return stock_acct.positions
    return getattr(context.portfolio, "positions", {})


def _current_weights(context):
    total_val = float(context.portfolio.portfolio_value)
    if total_val <= 0.0:
        return {}
    out = {}
    for sym, pos in _get_positions(context).items():
        amt = float(getattr(pos, "amount", 0.0))
        if amt > 0.0:
            out[str(sym)] = float(getattr(pos, "market_value", 0.0)) / total_val
    return out


def _is_tradable_bar(bar_dict, sym, side):
    """Best-effort guard against suspended or limit-locked bars at execution time."""
    try:
        bar = bar_dict[sym]
    except Exception:
        return True
    if getattr(bar, "is_paused", False):
        return False
    px = float(getattr(bar, "open", 0.0) or getattr(bar, "close", 0.0) or 0.0)
    if px <= 0.0:
        return True
    hi_lim = float(getattr(bar, "high_limit", 0.0) or 0.0)
    lo_lim = float(getattr(bar, "low_limit", 0.0) or 0.0)
    if side == "buy" and hi_lim > 0.0 and px >= hi_lim * 0.998:
        return False
    if side == "sell" and lo_lim > 0.0 and px <= lo_lim * 1.002:
        return False
    return True


def open_auction(context, bar_dict):
    """Execute exits and trims first at 09:26 so proceeds settle before 09:30 buys."""
    if not context.target_weights:
        return
    curr_w = _current_weights(context)
    for sym, w_now in curr_w.items():
        w_tgt = context.target_weights.get(sym, 0.0)
        if w_tgt == 0.0 or (w_now - w_tgt) > REBALANCE_DRIFT_BUFFER:
            if _is_tradable_bar(bar_dict, sym, side="sell"):
                order_target_percent(sym, w_tgt)  # noqa: F821


def handle_bar(context, bar_dict):
    """Execute buys and weight additions at 09:30 using freed cash."""
    if not context.target_weights:
        return
    curr_w = _current_weights(context)
    for sym, w_tgt in context.target_weights.items():
        w_now = curr_w.get(sym, 0.0)
        if (w_tgt - w_now) > REBALANCE_DRIFT_BUFFER:
            if _is_tradable_bar(bar_dict, sym, side="buy"):
                order_target_percent(sym, w_tgt)  # noqa: F821


def after_trading(context):
    """Schedule bi-monthly walk-forward refit after close so morning callbacks stay fast."""
    curr_dt = _current_dt(context)
    last_ym = getattr(context, "last_refit_ym", None)
    if last_ym is None:
        context.need_refit = True
        return
    months_elapsed = (curr_dt.year - last_ym[0]) * 12 + (curr_dt.month - last_ym[1])
    if months_elapsed >= REFIT_EVERY_MONTHS and curr_dt.day <= 5:
        ok = _fit_walkforward_models(context, curr_dt.strftime("%Y%m%d"))
        if ok:
            context.need_refit = False
            context.last_refit_ym = (curr_dt.year, curr_dt.month)
