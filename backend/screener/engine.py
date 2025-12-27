# backend/screener/engine.py
from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple, Set
from dataclasses import dataclass
from datetime import datetime, timedelta, date
import math
import os
import hashlib
from zoneinfo import ZoneInfo
import copy

import numpy as np
import pandas as pd

from sqlalchemy.orm import Session
from sqlalchemy import select, and_, delete
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import ProgrammingError, IntegrityError

from backend.db import models as m
from backend.db.presets_dao import load_effective_preset

# === Timezone: WIB (Asia/Jakarta) ===
TZ_WIB = ZoneInfo(os.getenv("EXCHANGE_TZ", "Asia/Jakarta"))

# === sumber data harga + resample ===
from backend.fetcher.yf_client import fetch_prices_if_needed
from backend.fetcher.resample import (
    is_derived_interval,
    derive_source_interval,
    resample_ohlcv_to,
)

# === indikator: SSoT hanya di indicators.py ===
from backend.screener.indicators import (
    build_features,
    DEFAULT_CFG,                  # default config indikator
    CATALOG,                      # metadata indikator -> tipe param
    REQUIRED_COLS_BY_GROUP_CHOICE,
    ROLE_OF,                      # indikator -> role: filter/trigger/sizer/confirm
    output_cols_of,
    infer_required_cols_from_params,  # helper utk kebutuhan kolom dari params (mis. atr jika tp_mode='atr')
    build_roles,
    infer_required_cols,
)

_ENGINE_DEBUG = str(os.getenv("ENGINE_DEBUG", "0")).strip().lower() in ("1", "true", "yes", "on")
_ENGINE_SCAN_DAY = str(os.getenv("ENGINE_SCAN_DAY", "0")).strip().lower() in ("1", "true", "yes", "on")
_ENGINE_SCAN_MAX = int(os.getenv("ENGINE_SCAN_MAX", "50") or "50")


def _dbg(msg: str) -> None:
    if _ENGINE_DEBUG:
        print(msg, flush=True)


# ======================================================================================
# WIB canonical datetime helpers
# ======================================================================================

def _as_wib_aware(dt: Any) -> Optional[datetime]:
    """
    Return tz-aware datetime in WIB.
    Accepts: datetime (naive/aware), pd.Timestamp.
    """
    if dt is None:
        return None
    if isinstance(dt, pd.Timestamp):
        dt = dt.to_pydatetime()

    if not isinstance(dt, datetime):
        return None

    if dt.tzinfo is None:
        # treat as WIB-naive
        return dt.replace(tzinfo=TZ_WIB)

    # convert to WIB
    try:
        return dt.astimezone(TZ_WIB)
    except Exception:
        # fallback: force tz
        return dt.replace(tzinfo=TZ_WIB)


def _as_wib_naive(dt: Any) -> Optional[datetime]:
    """
    IMPORTANT for DB columns that are `timestamp` (without timezone).
    We store as *naive* datetime, but representing WIB clock time.

    Example:
      aware 2025-12-16 10:00:00+07:00 -> naive 2025-12-16 10:00:00 (WIB)
      aware 2025-12-16 03:00:00+00:00 -> converted to WIB then stripped tz -> 10:00:00 naive
    """
    aw = _as_wib_aware(dt)
    if aw is None:
        return None
    return aw.replace(tzinfo=None)


# ======================================================================================
# MODE PROFILES — mempengaruhi screening/backtest WFO (default sizing + min_rr + lookback)
# ======================================================================================

MODE_DEFAULT = "intraday"
MODE_PROFILES: Dict[str, Dict[str, Any]] = {
    "swing": {
        "min_rr": 1.5,
        "tp_mode": "atr",
        "tp_atr": 1.8,
        "sl_atr": 1.0,
        "max_hold": 72,
        "lookback_bars": 1000,
        "adx_min": 20.0,
        "vol_z_min": 0.0,
    },
    "intraday": {
        "min_rr": 1.0,
        "tp_mode": "atr",
        "tp_atr": 1.4,
        "sl_atr": 0.8,
        "max_hold": 24,
        "lookback_bars": 700,
        "adx_min": 18.0,
        "vol_z_min": -0.2,
    },
    "scalping": {
        "min_rr": 0.7,
        "tp_mode": "atr",
        "tp_atr": 1.0,
        "sl_atr": 0.6,
        "max_hold": 8,
        "lookback_bars": 400,
        "adx_min": 14.0,
        "vol_z_min": -0.5,
    },
}


def _mode_profile(mode: Optional[str]) -> Dict[str, Any]:
    m = (mode or "").strip().lower()
    if m not in MODE_PROFILES:
        m = MODE_DEFAULT
    return MODE_PROFILES[m]


# --------------------------------------------------------------------------------------
# Feature cache (NPZ) — per subset kolom
# --------------------------------------------------------------------------------------
_FEATURE_CACHE_DIR = os.getenv("FEATURE_CACHE_DIR", os.path.join(os.getcwd(), "feature_cache"))
os.makedirs(_FEATURE_CACHE_DIR, exist_ok=True)


def _npz_safe_path(name: str) -> str:
    base = os.path.basename(name)
    return os.path.join(_FEATURE_CACHE_DIR, base)


def _hash_required_cols(required: Set[str]) -> str:
    if not required:
        return "none"
    h = hashlib.sha1()
    for k in sorted(required):
        h.update(k.encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()[:16]


def _features_cache_key(
        symbol: str,
        interval: str,
        start: Optional[pd.Timestamp],
        end: Optional[pd.Timestamp],
        required: Set[str],
        run_id: Optional[str] = None,
) -> str:
    s = str(start.to_pydatetime().isoformat()) if isinstance(start, pd.Timestamp) else "none"
    e = str(end.to_pydatetime().isoformat()) if isinstance(end, pd.Timestamp) else "none"
    rc = _hash_required_cols(required)
    rid = (run_id or "global")
    raw = f"{symbol}__{interval}__{s}__{e}__{rc}__{rid}".encode("utf-8")
    return f"feat_{hashlib.sha1(raw).hexdigest()[:24]}.npz"


def _save_cached_features(df_feat: pd.DataFrame, fname: str) -> None:
    if df_feat is None or df_feat.empty:
        return
    path = _npz_safe_path(fname)
    try:
        idx_iso = np.array([ts.isoformat() for ts in df_feat.index], dtype=object)
        cols = list(df_feat.columns)
        npz_dict = {"__index__": idx_iso, "__columns__": np.array(cols, dtype=object)}
        for c in cols:
            npz_dict[c] = df_feat[c].to_numpy()
        np.savez_compressed(path, **npz_dict)
    except Exception:
        # cache is best-effort
        return


def _load_cached_features(fname: str) -> Optional[pd.DataFrame]:
    path = _npz_safe_path(fname)
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=True) as npz:
            idx_iso = npz["__index__"].tolist()
            cols = [str(x) for x in npz["__columns__"].tolist()]
            data: Dict[str, Any] = {}
            for c in cols:
                data[c] = npz[c]

            idx = pd.to_datetime(idx_iso, errors="coerce")
            idx = idx[~pd.isna(idx)]
            if getattr(idx, "tz", None) is None:
                idx = idx.tz_localize(TZ_WIB)
            else:
                idx = idx.tz_convert(TZ_WIB)

            df = pd.DataFrame(data, index=idx)
            df = df[cols]
            return df
    except Exception:
        return None


# ========= Utilities kecil =========

def _safe_get(d: Dict[str, Any], *path, default=None):
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _safe_str(dt: datetime | date | pd.Timestamp | None) -> Optional[str]:
    if dt is None:
        return None
    if isinstance(dt, pd.Timestamp):
        dt = dt.to_pydatetime()
    if isinstance(dt, datetime):
        dt = dt.date()
    if isinstance(dt, date):
        return dt.isoformat()
    return None


# === WIB helpers ===
def _today_wib_date() -> date:
    return datetime.now(TZ_WIB).date()


def _to_wib_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(str(s)[:10])
    except Exception:
        return None


def _end_of_day_wib(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=TZ_WIB)


def _normalize_index_wib(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make DataFrame index tz-aware WIB for all downstream computations & UI.
    If DB stores naive timestamp (WIB clock), we localize to WIB.
    If DB stores tz-aware (timestamptz), we convert to WIB.
    """
    if df is None or df.empty:
        return df
    x = df.copy()
    if not isinstance(x.index, pd.DatetimeIndex):
        x.index = pd.to_datetime(x.index, errors="coerce")
    x = x[~x.index.isna()].sort_index()
    if getattr(x.index, "tz", None) is None:
        x.index = x.index.tz_localize(TZ_WIB)
    else:
        x.index = x.index.tz_convert(TZ_WIB)
    return x


_INTERVAL_DELTA = {
    "1d": timedelta(days=1),
    "4h": timedelta(hours=4),
    "1h": timedelta(hours=1),
    "15m": timedelta(minutes=15),
    "10m": timedelta(minutes=10),
    "5m": timedelta(minutes=5),
}

# === Bars per trading day (IDX ~6 jam/hari; estimasi praktis) ===
_BARS_PER_DAY = {
    "1d": 1,
    "4h": 2,
    "1h": 6,
    "15m": 24,
    "10m": 36,
    "5m": 72,
}


def _trading_days_to_calendar_days(days: int) -> int:
    """Konversi hari trading → hari kalender kira-kira (7/5) + buffer libur."""
    return int(math.ceil(days * 7.0 / 5.0) + 2)


def _bars_to_start_date(end_date: Optional[str], interval: str, lookback_bars: int) -> date:
    """
    Trading-aware:
    - hari trading diperlukan = ceil(lookback / bars_per_day)
    - tambah buffer ~20%
    - konversi ke hari kalender (7/5) + buffer libur kecil
    """
    ed = _to_wib_date(end_date) or _today_wib_date()
    bpd = int(_BARS_PER_DAY.get(interval, 1))
    need_days_trading = int(math.ceil(max(1, lookback_bars) / max(1, bpd)))
    need_days_trading = int(math.ceil(need_days_trading * 1.2))
    need_days_calendar = _trading_days_to_calendar_days(need_days_trading)
    span = timedelta(days=need_days_calendar)
    return (datetime.combine(ed, datetime.min.time()) - span).date()


def _round_to_tick(x: float, tick: float = 0.01) -> float:
    try:
        return float(round(float(x) / tick) * tick)
    except Exception:
        return float(x or 0.0)


# ========= Read/ensure price cache =========

def _read_prices_df(
        db: Session,
        symbol: str,
        interval: str,
        start_dt: Optional[datetime],
        end_dt: Optional[datetime],
) -> pd.DataFrame:
    # NOTE:
    # - If DB stores naive timestamp, we assume it's WIB clock.
    # - If DB stores timestamptz, it will come back tz-aware.
    conds = [m.StockPrice.symbol == symbol, m.StockPrice.interval == interval]
    if start_dt is not None:
        conds.append(m.StockPrice.ts >= start_dt)
    if end_dt is not None:
        conds.append(m.StockPrice.ts <= end_dt)

    q = (
        select(
            m.StockPrice.ts,
            m.StockPrice.open,
            m.StockPrice.high,
            m.StockPrice.low,
            m.StockPrice.close,
            m.StockPrice.volume,
        )
        .where(and_(*conds))
        .order_by(m.StockPrice.ts.asc())
    )
    rows = db.execute(q).all()
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    ts = [r[0] for r in rows]
    df = pd.DataFrame(
        {
            "open": [r[1] for r in rows],
            "high": [r[2] for r in rows],
            "low": [r[3] for r in rows],
            "close": [r[4] for r in rows],
            "volume": [r[5] for r in rows],
        },
        index=pd.to_datetime(ts),
    )
    return _normalize_index_wib(df)


def _ensure_prices_cache(
        db: Session,
        symbol: str,
        interval: str,
        end_date: Optional[str],
        lookback_bars: int,
) -> tuple[pd.DataFrame, Optional[str]]:
    """
    Pastikan data harga tersedia untuk interval yang diminta.
    - DB → direct fetch → widen retry → resample fallback.
    """
    ed = _to_wib_date(end_date) or _today_wib_date()
    end_dt = _end_of_day_wib(ed)
    start_d = _bars_to_start_date(end_date, interval, lookback_bars)
    start_dt = datetime.combine(start_d, datetime.min.time(), tzinfo=TZ_WIB)

    # 1) DB
    df_db = _normalize_index_wib(_read_prices_df(db, symbol, interval, start_dt, end_dt))
    need_bars = max(80, int(0.5 * max(1, lookback_bars)))
    have_bars = int(len(df_db))

    if have_bars >= need_bars:
        print(
            f"[OK] {symbol} {interval} have={have_bars} need>={need_bars} "
            f"window=[{start_dt.isoformat()} → {end_dt.isoformat()}] src=DB"
        )
        return df_db, None

    # 2) direct fetch
    try:
        _ = fetch_prices_if_needed(
            db=db,
            symbol=symbol,
            interval=interval,
            start=_safe_str(start_dt),
            end=_safe_str(end_dt),
        )
        df_after = _normalize_index_wib(_read_prices_df(db, symbol, interval, start_dt, end_dt))
        have_bars2 = int(len(df_after))
        if have_bars2 >= need_bars:
            print(
                f"[OK] {symbol} {interval} have={have_bars2} need>={need_bars} "
                f"window=[{start_dt.isoformat()} → {end_dt.isoformat()}] src=direct_fetch"
            )
            return df_after, "direct_fetch"
    except Exception as e:
        print(f"[WARN] fetch_prices_if_needed gagal untuk {symbol} {interval}: {e}")

    # 3) widen retry
    try:
        start_d2 = _bars_to_start_date(end_date, interval, lookback_bars * 2)
        start_dt2 = datetime.combine(start_d2, datetime.min.time(), tzinfo=TZ_WIB)

        _ = fetch_prices_if_needed(
            db=db,
            symbol=symbol,
            interval=interval,
            start=_safe_str(start_dt2),
            end=_safe_str(end_dt),
        )
        df_after2 = _normalize_index_wib(_read_prices_df(db, symbol, interval, start_dt2, end_dt))
        have_bars3 = int(len(df_after2))
        if have_bars3 >= need_bars:
            print(
                f"[OK] {symbol} {interval} have={have_bars3} need>={need_bars} "
                f"window=[{start_dt2.isoformat()} → {end_dt.isoformat()}] src=direct_fetch_widen"
            )
            return df_after2, "direct_fetch_widen"
        else:
            print(
                f"[INFO] {symbol} {interval} widen-retry still short "
                f"(have={have_bars3} need>={need_bars}) window=[{start_dt2.isoformat()} → {end_dt.isoformat()}]"
            )
    except Exception as e:
        print(f"[WARN] widen-retry gagal untuk {symbol} {interval}: {e}")

    # 4) resample fallback
    if is_derived_interval(interval):
        src = derive_source_interval(interval)
    else:
        src = "5m" if interval == "10m" else "1h" if interval == "4h" else None

    if src:
        try:
            _ = fetch_prices_if_needed(
                db=db,
                symbol=symbol,
                interval=src,
                start=_safe_str(start_dt),
                end=_safe_str(end_dt),
            )
            df_src = _normalize_index_wib(_read_prices_df(db, symbol, src, start_dt, end_dt))
            if not df_src.empty:
                df_res = _normalize_index_wib(resample_ohlcv_to(df_src, interval))
                if not df_res.empty:
                    # IMPORTANT: if StockPrice.ts is `timestamp` (no tz), store WIB-naive.
                    rows = [
                        {
                            "symbol": symbol,
                            "ts": _as_wib_naive(ts),  # WIB-naive for DB consistency
                            "interval": interval,
                            "open": float(r["open"]) if pd.notna(r["open"]) else None,
                            "high": float(r["high"]) if pd.notna(r["high"]) else None,
                            "low": float(r["low"]) if pd.notna(r["low"]) else None,
                            "close": float(r["close"]) if pd.notna(r["close"]) else None,
                            "volume": float(r["volume"]) if pd.notna(r["volume"]) else None,
                        }
                        for ts, r in df_res.iterrows()
                    ]
                    if rows:
                        ins = pg_insert(m.StockPrice.__table__).values(rows)
                        db.execute(ins.on_conflict_do_nothing(index_elements=["symbol", "ts", "interval"]))
                        db.commit()
                    print(f"[INFO] {symbol} {interval} → resample sukses dari {src} ({len(df_res)} bars)")
                    return df_res, f"resampled_from_{src}"
        except Exception as e:
            print(f"[WARN] resample fallback gagal untuk {symbol} {interval}: {e}")

    print(
        f"[WARN] Tidak ada data cukup untuk {symbol} {interval}. "
        f"have={have_bars} need>={need_bars} window=[{start_dt.isoformat()} → {end_dt.isoformat()}]"
    )
    return df_db, None


def load_prices_df(
        db: Session,
        symbol: str,
        interval: str,
        end_date: Optional[str],
        lookback_bars: int = 300,
) -> pd.DataFrame:
    """Wrapper aman untuk mengambil harga (DB → fetch → resample fallback)."""
    df, src = _ensure_prices_cache(db, symbol, interval, end_date, lookback_bars)
    if df is None or df.empty:
        print(f"[WARN] load_prices_df: {symbol} {interval} tetap kosong (src={src})")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    eod = _end_of_day_wib(_to_wib_date(end_date) or _today_wib_date())
    df = df[df.index <= eod]
    df = _normalize_index_wib(df)
    if len(df) < 10:
        print(f"[WARN] {symbol} {interval} data terlalu sedikit ({len(df)} bars) src={src}")
    return df


# --------------------------------------------------------------------------------------
# Role-based: make_signals
# --------------------------------------------------------------------------------------

@dataclass
class Signal:
    symbol: str
    mode: str
    interval: str
    signal_date: str
    entry: float
    tp1: float
    tp2: float
    cl: float
    rr_ratio: float
    reason: str
    score: float
    trend: str
    volume_valid: bool
    using_preset: str = "(default)"
    ts_signal_dt: Optional[datetime] = None  # penting untuk scan-day / backtest yang akurat


def _get_last(df: pd.DataFrame, col: str, i: Optional[int] = None, default=np.nan):
    if col not in df.columns or df.empty:
        return default
    if i is None:
        return df[col].iloc[-1]
    pos = min(max(0, int(i)), len(df) - 1)
    return df[col].iloc[pos]


def _filter_eval(df: pd.DataFrame, ind: str, *, mode: str, i: Optional[int] = None) -> Tuple[bool, str]:
    profile = _mode_profile(mode)
    adx_min = float(profile.get("adx_min", 18.0))
    ind = str(ind)
    close = _get_last(df, "close", i=i, default=np.nan)

    if ind == "ADX":
        v = _get_last(df, "adx", i=i, default=np.nan)
        if pd.notna(v) and v >= adx_min:
            return True, f"ADX≥{adx_min:.0f}({v:.1f})"
        return False, f"ADX<{adx_min:.0f}"

    if ind == "EMA":
        ef = _get_last(df, "ema_fast", i=i, default=np.nan)
        es = _get_last(df, "ema_slow", i=i, default=np.nan)
        if pd.notna(ef) and pd.notna(es) and ef > es:
            return True, "EMA_fast>EMA_slow"
        return False, "EMA_fast≤EMA_slow"

    if ind == "HMA":
        h = _get_last(df, "hma", i=i, default=np.nan)
        if pd.notna(h) and pd.notna(close) and close >= h:
            return True, "Close≥HMA"
        return False, "Close<HMA"

    if ind == "Supertrend":
        tr = _get_last(df, "supertrend_trend", i=i, default=np.nan)
        if pd.notna(tr) and tr > 0:
            return True, "Supertrend UP"
        return False, "Supertrend DOWN"

    if ind == "BB":
        mid = _get_last(df, "bb_mid", i=i, default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close >= mid:
            return True, "Close≥BB_mid"
        return False, "Close<BB_mid"

    if ind == "KC":
        mid = _get_last(df, "kc_mid", i=i, default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close >= mid:
            return True, "Close≥KC_mid"
        return False, "Close<KC_mid"

    if ind == "Donchian":
        mid = _get_last(df, "donch_mid", i=i, default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close >= mid:
            return True, "Close≥Donch_mid"
        return False, "Close<Donch_mid"

    if ind == "VWAP_Bands":
        vwap = _get_last(df, "vwap", i=i, default=np.nan)
        if pd.notna(vwap) and pd.notna(close) and close >= vwap:
            return True, "Close≥VWAP"
        return False, "Close<VWAP"

    return True, f"{ind}:pass"


def _confirm_eval(df: pd.DataFrame, ind: str, i: Optional[int] = None) -> Tuple[bool, str]:
    if ind == "OBV_Slope":
        v = _get_last(df, "obv_slope", i=i, default=np.nan)
        if pd.notna(v) and v > 0:
            return True, "OBV_slope>0"
        return False, "OBV_slope≤0"
    return True, f"{ind}:ok"


def _volume_valid(df: pd.DataFrame, *, mode: str, i: Optional[int] = None) -> bool:
    try:
        profile = _mode_profile(mode)
        vz_min = float(profile.get("vol_z_min", 0.0))
        vz = _get_last(df, "vol_z", i=i, default=0.0)
        return bool(pd.notna(vz) and float(vz) >= vz_min)
    except Exception:
        return True


def _cfg_int(cfg_map: Optional[Dict[str, Any]], paths: List[Tuple[str, Optional[str]]], default: int) -> int:
    if not isinstance(cfg_map, dict):
        return int(default)
    for a, b in paths:
        if b is None:
            v = cfg_map.get(a)
        else:
            v = _safe_get(cfg_map, a, b, default=None)
        if v is None:
            continue
        try:
            return int(v)
        except Exception:
            continue
    return int(default)


def _cfg_float(cfg_map: Optional[Dict[str, Any]], paths: List[Tuple[str, Optional[str]]], default: float) -> float:
    if not isinstance(cfg_map, dict):
        return float(default)
    for a, b in paths:
        if b is None:
            v = cfg_map.get(a)
        else:
            v = _safe_get(cfg_map, a, b, default=None)
        if v is None:
            continue
        try:
            return float(v)
        except Exception:
            continue
    return float(default)


def _trigger_eval(
        df: pd.DataFrame,
        ind: str,
        *,
        i: Optional[int] = None,
        cfg_map: Optional[Dict[str, Any]] = None,
        mode: str = MODE_DEFAULT,
) -> Tuple[bool, str]:
    ind = str(ind).strip()
    if df is None or df.empty:
        return False, "no-data"

    if i is None:
        i = len(df) - 1
    i = min(max(0, int(i)), len(df) - 1)

    close = _get_last(df, "close", i=i, default=np.nan)

    # ===== Trigger umum (preset sering pakai ini) =====
    if ind.lower() in ("breakout", "breakout_up", "donch_breakout"):
        n = _cfg_int(cfg_map, [
            ("Breakout", "length"),
            ("Donchian", "length"),
            ("breakout_len", None),
            ("donch_len", None),
        ], default=20)

        if "high" not in df.columns:
            return False, "Breakout:no-high"

        hh = df["high"].rolling(n, min_periods=max(5, n // 2)).max().shift(1)
        lvl = hh.iloc[i]
        if pd.notna(lvl) and pd.notna(close) and float(close) > float(lvl):
            return True, f"Breakout>{n}({float(close):.2f}>{float(lvl):.2f})"
        return False, f"Breakout≤{n}"

    if ind.lower() in ("rebound", "support_rebound", "pullback_rebound"):
        ema = _get_last(df, "ema_fast", i=i, default=np.nan)
        vwap = _get_last(df, "vwap", i=i, default=np.nan)

        prev_close = _get_last(df, "close", i=i - 1, default=np.nan) if i >= 1 else np.nan

        if pd.notna(ema) and pd.notna(close) and pd.notna(prev_close):
            if float(prev_close) <= float(ema) and float(close) > float(ema):
                return True, "Rebound>EMA_fast"

        if pd.notna(vwap) and pd.notna(close) and pd.notna(prev_close):
            if float(prev_close) <= float(vwap) and float(close) > float(vwap):
                return True, "Rebound>VWAP"

        return False, "Rebound:no"

    if ind.lower() in ("volumespike", "volume_spike", "vol_spike"):
        if "vol_z" in df.columns:
            vz = _get_last(df, "vol_z", i=i, default=np.nan)
        else:
            if "volume" not in df.columns:
                return False, "VolSpike:no-volume"
            tmp = _volume_zscore(df["volume"])
            vz = tmp.iloc[i] if len(tmp) else np.nan

        th = _cfg_float(cfg_map, [
            ("VolumeSpike", "z_min"),
            ("vol_z_min", None),
        ], default=float(_mode_profile(mode).get("vol_z_min", -0.2)))

        if pd.notna(vz) and float(vz) >= float(th):
            return True, f"VolZ≥{th:.2f}({float(vz):.2f})"
        return False, f"VolZ<{th:.2f}"

    if ind.lower() in ("vwap_reclaim", "vwap_rebound", "vwap_cross"):
        vwap = _get_last(df, "vwap", i=i, default=np.nan)
        if pd.isna(vwap) or pd.isna(close):
            return False, "VWAP:no"
        if i >= 1:
            prev_close = _get_last(df, "close", i=i - 1, default=np.nan)
            prev_vwap = _get_last(df, "vwap", i=i - 1, default=np.nan)
            if pd.notna(prev_close) and pd.notna(prev_vwap):
                if float(prev_close) <= float(prev_vwap) and float(close) > float(vwap):
                    return True, "VWAP reclaim"
        return (float(close) > float(vwap)), "Close>VWAP" if float(close) > float(vwap) else "Close≤VWAP"

    # ===== Trigger existing (tetap) =====
    if ind == "RSI":
        v = _get_last(df, "rsi", i=i, default=np.nan)
        if pd.notna(v) and v >= 50.0:
            return True, f"RSI≥50({v:.1f})"
        return False, "RSI<50"

    if ind == "StochRSI":
        k = _get_last(df, "stochrsi_k", i=i, default=np.nan)
        d = _get_last(df, "stochrsi_d", i=i, default=np.nan)
        if pd.notna(k) and pd.notna(d) and k > d and k >= 50.0:
            return True, f"StochRSI K>D ({k:.1f}>{d:.1f})"
        return False, "StochRSI K≤D/low"

    if ind == "MACD":
        h = _get_last(df, "macd_hist", i=i, default=np.nan)
        if pd.notna(h) and h > 0:
            return True, f"MACD_hist>0({h:.3f})"
        return False, "MACD_hist≤0"

    if ind == "CMO":
        v = _get_last(df, "cmo", i=i, default=np.nan)
        if pd.notna(v) and v > 0:
            return True, f"CMO>0({v:.1f})"
        return False, "CMO≤0"

    if ind == "TSI":
        v = _get_last(df, "tsi", i=i, default=np.nan)
        if pd.notna(v) and v > 0:
            return True, f"TSI>0({v:.1f})"
        return False, "TSI≤0"

    if ind == "BB":
        mid = _get_last(df, "bb_mid", i=i, default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close > mid:
            return True, "Close>BB_mid"
        return False, "Close≤BB_mid"

    if ind == "KC":
        mid = _get_last(df, "kc_mid", i=i, default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close > mid:
            return True, "Close>Keltner_mid"
        return False, "Close≤Keltner_mid"

    if ind == "Donchian":
        mid = _get_last(df, "donch_mid", i=i, default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close > mid:
            return True, "Close>Donch_mid"
        return False, "Close≤Donch_mid"

    if ind == "VWAP_Bands":
        vwap = _get_last(df, "vwap", i=i, default=np.nan)
        if pd.notna(vwap) and pd.notna(close) and close > vwap:
            return True, "Close>VWAP"
        return False, "Close≤VWAP"

    if ind == "EMA":
        ef = _get_last(df, "ema_fast", i=i, default=np.nan)
        es = _get_last(df, "ema_slow", i=i, default=np.nan)
        if pd.notna(ef) and pd.notna(es) and ef > es and pd.notna(close) and close > ef:
            return True, "EMA_fast>EMA_slow & Close>EMA_fast"
        return False, "EMA trend/price not aligned"

    if ind == "HMA":
        h = _get_last(df, "hma", i=i, default=np.nan)
        if pd.notna(h) and pd.notna(close) and close > h:
            return True, "Close>HMA"
        return False, "Close≤HMA"

    if ind == "Supertrend":
        tr = _get_last(df, "supertrend_trend", i=i, default=np.nan)
        st = _get_last(df, "supertrend", i=i, default=np.nan)
        if pd.notna(tr) and pd.notna(st) and tr > 0 and pd.notna(close) and close > st:
            return True, "Supertrend UP & Close>ST"
        return False, "Supertrend DOWN/Close≤ST"

    return False, f"{ind}:no-trigger"


def make_signals(
        df: pd.DataFrame,
        roles: Dict[str, Any],
        *,
        mode: str,
        interval: str,
        signal_date: Optional[str],
        preset_name: Optional[str],
        cfg_map: Optional[Dict[str, Any]] = None,
) -> List[Signal]:
    """
    Default: bangun 0/1 sinyal long di bar terakhir berdasar roles.

    Jika ENV ENGINE_SCAN_DAY=1 dan signal_date diberikan:
      - scan semua bar pada tanggal tersebut (WIB),
      - return hingga ENGINE_SCAN_MAX sinyal.
    """
    if df is None or df.empty:
        return []

    # cut sesuai date (WIB)
    if signal_date:
        ts_cut = _end_of_day_wib(_to_wib_date(signal_date) or _today_wib_date())
        df_cut = df[df.index <= ts_cut]
    else:
        df_cut = df

    if df_cut.empty:
        return []

    # list trigger
    trig_list = [t.get("name") for t in (roles.get("trigger") or []) if t.get("name")]

    # fallback trigger kalau kosong
    if not trig_list:
        if "macd_hist" in df_cut.columns:
            trig_list = ["MACD"]
        elif "rsi" in df_cut.columns:
            trig_list = ["RSI"]
        elif "stochrsi_k" in df_cut.columns and "stochrsi_d" in df_cut.columns:
            trig_list = ["StochRSI"]
        elif "ema_fast" in df_cut.columns and "ema_slow" in df_cut.columns:
            trig_list = ["EMA"]

    tc = int(_safe_get(roles, "logic", "trigger_count", default=1) or 1)
    tl = str(_safe_get(roles, "logic", "trigger_logic", default="AND") or "AND").upper()
    trig_list = trig_list[: max(1, min(3, tc))]

    def _build_signal_at(i: int) -> Optional[Signal]:
        reasons: List[str] = []

        # triggers
        trig_votes: List[bool] = []
        for ind in trig_list:
            ok, rs = _trigger_eval(df_cut, ind, i=i, cfg_map=cfg_map, mode=mode)
            trig_votes.append(bool(ok))
            reasons.append(rs)

        if not trig_votes:
            return None

        trig_ok = all(trig_votes) if tl == "AND" else any(trig_votes)
        if not trig_ok:
            if _ENGINE_DEBUG:
                _dbg(f"[DBG] trigger fail @i={i} ts={df_cut.index[i]} votes={trig_votes} reasons={reasons}")
            return None

        # filters
        for it in (roles.get("filter") or []):
            ok, rs = _filter_eval(df_cut, str(it.get("name")), mode=mode, i=i)
            reasons.append(rs)
            if not ok:
                if _ENGINE_DEBUG:
                    _dbg(f"[DBG] filter fail @i={i} ts={df_cut.index[i]} -> {rs}")
                return None

        # confirms
        for it in (roles.get("confirm") or []):
            ok, rs = _confirm_eval(df_cut, str(it.get("name")), i=i)
            reasons.append(rs)
            if not ok:
                if _ENGINE_DEBUG:
                    _dbg(f"[DBG] confirm fail @i={i} ts={df_cut.index[i]} -> {rs}")
                return None

        close = float(_get_last(df_cut, "close", i=i, default=np.nan))
        if not np.isfinite(close):
            return None

        # trend label
        trend = "Unknown"
        ef = _get_last(df_cut, "ema_fast", i=i, default=np.nan)
        es = _get_last(df_cut, "ema_slow", i=i, default=np.nan)
        if pd.notna(ef) and pd.notna(es):
            trend = "UP" if ef > es else "DOWN"

        # sizing
        sizer = roles.get("sizer") or {}
        tp_mode = str(sizer.get("tp_mode", "atr")).lower()
        atr_val = _get_last(df_cut, "atr", i=i, default=np.nan)
        if tp_mode == "atr" and (not pd.notna(atr_val)):
            tp_mode = "percent"

        entry = _round_to_tick(close)
        if tp_mode == "atr" and pd.notna(atr_val):
            tp_atr = float(sizer.get("tp_atr", 1.5))
            sl_atr = float(sizer.get("sl_atr", 1.0))
            risk = float(atr_val) * max(0.1, sl_atr)
            reward = float(atr_val) * max(0.1, tp_atr)
            cl = _round_to_tick(entry - risk)
            tp1 = _round_to_tick(entry + risk)
            tp2 = _round_to_tick(entry + reward)
        else:
            sl_pct = float(sizer.get("sl_pct", 0.02))
            tp_pct = float(sizer.get("tp_pct", 0.03))
            cl = _round_to_tick(entry * (1.0 - sl_pct))
            tp1 = _round_to_tick(entry * (1.0 + sl_pct))
            tp2 = _round_to_tick(entry * (1.0 + tp_pct))

        rr = (tp2 - entry) / max(1e-6, (entry - cl))

        vz = df_cut.get("vol_z", pd.Series([0.0] * len(df_cut), index=df_cut.index)).iloc[i]
        try:
            vz_c = max(-3.0, min(3.0, float(vz)))
        except Exception:
            vz_c = 0.0
        score = float((0.5 * rr) + (0.2 * vz_c))

        ts_i = df_cut.index[i]  # tz-aware WIB
        ts_dt = _as_wib_aware(ts_i.to_pydatetime())
        return Signal(
            symbol="",
            mode=(mode or MODE_DEFAULT),
            interval=interval,
            signal_date=str(ts_i.date()),
            entry=float(entry),
            tp1=float(tp1),
            tp2=float(tp2),
            cl=float(cl),
            rr_ratio=float(rr),
            reason=", ".join([r for r in reasons if r]) or "rules-modular",
            score=score,
            trend=trend,
            volume_valid=_volume_valid(df_cut, mode=mode, i=i),
            using_preset=preset_name or "(default)",
            ts_signal_dt=ts_dt,  # tz-aware WIB
        )

    # ===== SCAN MODE: scan semua bar pada tanggal tersebut =====
    if _ENGINE_SCAN_DAY and signal_date:
        d = _to_wib_date(signal_date)
        if d is None:
            return []
        idxs = [k for k, ts in enumerate(df_cut.index) if ts.date() == d]
        if not idxs:
            return []

        out_sigs: List[Signal] = []
        for k in idxs:
            s = _build_signal_at(k)
            if s is not None:
                out_sigs.append(s)
                if len(out_sigs) >= max(1, int(_ENGINE_SCAN_MAX)):
                    break
        return out_sigs

    # ===== DEFAULT: bar terakhir saja =====
    i_last = len(df_cut) - 1
    s = _build_signal_at(i_last)
    return [s] if s is not None else []


# --------------------------------------------------------------------------------------
# Subset Compute & Feature Builder (role-aware)
# --------------------------------------------------------------------------------------

def _volume_zscore(volume: pd.Series, n: int = 50) -> pd.Series:
    n = int(max(5, n))
    ma = volume.rolling(n, min_periods=max(10, n // 2)).mean()
    sd = volume.rolling(n, min_periods=max(10, n // 2)).std()
    return ((volume - ma) / sd.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def default_indicator_config() -> Dict[str, Dict[str, Any]]:
    """Kembalikan deep copy DEFAULT_CFG sebagai basis konfigurasi indikator."""
    return copy.deepcopy(DEFAULT_CFG)


# --- Canonicalization preset/config ----------------------------------------------------

_GROUPS = ("trend", "momentum", "channel", "volatility", "strength", "volume")

_DEFAULT_GROUP_CHOICES_BY_MODE: Dict[str, Dict[str, str]] = {
    "swing": {
        "trend": "EMA",
        "momentum": "MACD",
        "strength": "ADX",
        "channel": "Donchian",
        "volatility": "ATR",
        "volume": "None",
    },
    "intraday": {
        "trend": "EMA",
        "momentum": "MACD",
        "strength": "ADX",
        "channel": "VWAP_Bands",
        "volatility": "ATR",
        "volume": "None",
    },
    "scalping": {
        "trend": "EMA",
        "momentum": "StochRSI",
        "strength": "ADX",
        "channel": "VWAP_Bands",
        "volatility": "ATR",
        "volume": "None",
    },
}


def _extract_group_choices(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ambil group choices dari berbagai format:
      - {'trend.choice': 'EMA'}
      - {'__choices__': {'trend': 'EMA'}}
      - {'group_choices': {'trend': 'EMA'}}
      - {'trend': {'choice': 'EMA'}}  (nested)
      - case-insensitive keys *.choice
    """
    out: Dict[str, Any] = {}

    if not isinstance(raw, dict):
        return out

    # 1) dotted keys (case-insensitive)
    for k, v in raw.items():
        if not isinstance(k, str):
            continue
        ks = k.strip()
        if ks.lower().endswith(".choice"):
            grp = ks.split(".", 1)[0].strip().lower()
            if grp in _GROUPS and v is not None:
                out[grp] = v

    # 2) __choices__
    ch = raw.get("__choices__")
    if isinstance(ch, dict):
        for k, v in ch.items():
            g = str(k).strip().lower()
            if g in _GROUPS and v is not None:
                out[g] = v

    # 3) group_choices
    gc = raw.get("group_choices")
    if isinstance(gc, dict):
        for k, v in gc.items():
            g = str(k).strip().lower()
            if g in _GROUPS and v is not None:
                out[g] = v

    # 4) nested group dict with 'choice'
    for g in _GROUPS:
        gv = raw.get(g)
        if isinstance(gv, dict) and gv.get("choice") is not None:
            out[g] = gv.get("choice")

    return out


def _cast_to_spec(ind_name: str, pkey: str, val: Any) -> Any:
    spec = (CATALOG.get(ind_name, {}).get("params", {}) or {}).get(pkey, {})
    t = str(spec.get("type", "float")).lower()
    try:
        if t == "int":
            return int(val)
        if t == "float":
            return float(val)
    except Exception:
        pass
    return val


def _apply_param_overrides(base_cfg: Dict[str, Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Terapkan override 'dotted' ke peta indikator:
      - "EMA.fast"=12 → base_cfg["EMA"]["fast"]=12
      - "trend.choice"="EMA" → dicatat ke base_cfg["trend.choice"]="EMA" & __choices__
    """
    cfg = default_indicator_config()
    for k, v in (base_cfg or {}).items():
        cfg[k] = copy.deepcopy(v)

    if not isinstance(params, dict):
        return cfg

    for k, v in params.items():
        if not isinstance(k, str):
            continue
        if k.endswith(".choice") or k.lower().endswith(".choice"):
            cfg[k] = v
            ch = cfg.get("__choices__", {})
            if not isinstance(ch, dict):
                ch = {}
            grp = k.split(".")[0].strip().lower()
            ch[grp] = v
            cfg["__choices__"] = ch
            continue

        if "." in k:
            ind, pkey = k.split(".", 1)
            if ind in cfg and isinstance(cfg[ind], dict):
                cfg[ind][pkey] = _cast_to_spec(ind, pkey, v)
            else:
                cfg[ind] = {pkey: v}
        else:
            cfg[k] = v

    return cfg


def canonicalize_cfg_map(raw_cfg: Optional[Dict[str, Any]], *, mode: Optional[str] = None) -> Dict[str, Any]:
    """
    Buat config menjadi konsisten untuk build_roles/build_features:
      - pastikan group choices tersedia sebagai '<group>.choice'
      - dukung nested/legacy format via _extract_group_choices
      - expand dotted param keys → nested indikator dict
      - jika choice kosong semua, inject default minimal per mode (agar tidak signal=0 karena roles kosong)
    """
    m_ = (mode or MODE_DEFAULT).strip().lower()
    if m_ not in MODE_PROFILES:
        m_ = MODE_DEFAULT

    base = raw_cfg if isinstance(raw_cfg, dict) else {}
    extra_choices = _extract_group_choices(base)

    # inject defaults bila sama sekali tidak ada pilihan group
    if not extra_choices:
        extra_choices = dict(_DEFAULT_GROUP_CHOICES_BY_MODE.get(m_, _DEFAULT_GROUP_CHOICES_BY_MODE[MODE_DEFAULT]))

    # buat overlay param untuk memastikan dotted keys hadir
    overlay: Dict[str, Any] = dict(base)
    for g, v in extra_choices.items():
        overlay[f"{g}.choice"] = v

    # expand dotted indicator params and unify
    cfg = _apply_param_overrides(base, overlay)

    # normalize __choices__
    ch = cfg.get("__choices__", {})
    if not isinstance(ch, dict):
        ch = {}
    for g, v in extra_choices.items():
        ch[str(g).lower()] = v
    cfg["__choices__"] = ch
    cfg["__canonical__"] = True
    return cfg


def _indicator_cfg_from_roles(full_cfg: Dict[str, Any], roles: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Dari full_cfg dan roles → ambil subset indikator yang diperlukan.
    Tambahan: jika tp_mode='atr' → pastikan ATR ikut dihitung.
    """
    needed: Set[str] = set()
    for key in ("trigger", "filter", "confirm"):
        for it in (roles.get(key) or []):
            nm = str(it.get("name"))
            if nm and nm != "None":
                needed.add(nm)

    tp_mode = str(full_cfg.get("tp_mode", "") or "").lower()
    if tp_mode == "atr":
        needed.add("ATR")

    sub: Dict[str, Dict[str, Any]] = {}
    for nm in needed:
        if nm in full_cfg and isinstance(full_cfg[nm], dict):
            sub[nm] = copy.deepcopy(full_cfg[nm])
        elif nm in DEFAULT_CFG:
            sub[nm] = copy.deepcopy(DEFAULT_CFG[nm])
    return sub


def compute_indicators(
        df: pd.DataFrame,
        indicators_cfg: Optional[Dict[str, Any]],
        *,
        compute_subset: bool = False,
        cache_ctx: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Dinamis & efisien (role-aware via *.choice dalam cfg):
      - hitung hanya indikator yang diperlukan.
      - jika compute_subset=True → cache per subset kolom.
      - FIX penting: bila required_cols kosong, panggil build_features(required=None),
        bukan required=set() (yang sering berarti “compute nothing”).
    """
    if df is None or df.empty:
        return df

    mode = str((cache_ctx or {}).get("mode") or MODE_DEFAULT)
    cfg_map = indicators_cfg if (indicators_cfg and isinstance(indicators_cfg, dict)) else default_indicator_config()

    # canonicalize (agar build_roles tidak gagal karena format preset)
    if not bool(cfg_map.get("__canonical__", False)):
        cfg_map = canonicalize_cfg_map(cfg_map, mode=mode)

    roles = build_roles(cfg_map)
    chosen_cfg = _indicator_cfg_from_roles(cfg_map, roles)

    required_cols: Set[str] = set()
    if compute_subset:
        required_cols = infer_required_cols(roles) | infer_required_cols_from_params(cfg_map)

    symbol = (cache_ctx or {}).get("symbol")
    interval = (cache_ctx or {}).get("interval")
    run_id = (cache_ctx or {}).get("run_id")
    start_ts = df.index[0] if len(df) else None
    end_ts = df.index[-1] if len(df) else None

    # cache load hanya jika required_cols ada
    if compute_subset and symbol and interval and required_cols:
        keyname = _features_cache_key(symbol, interval, start_ts, end_ts, required_cols, run_id)
        cached = _load_cached_features(keyname)
        if cached is not None:
            out = df.join(cached, how="left")
            if "volume" in df.columns and "vol_z" not in out.columns:
                out["vol_z"] = _volume_zscore(df["volume"])
            return out

    # FIX: required=set() => sering “compute nothing”
    required_arg = required_cols if (compute_subset and required_cols) else None
    feat = build_features(df, chosen_cfg, required=required_arg)

    if "volume" in df.columns and "vol_z" not in feat.columns:
        feat["vol_z"] = _volume_zscore(df["volume"])

    # cache save (subset)
    if compute_subset and required_cols:
        cols_exist = [c for c in required_cols if c in feat.columns]
        sub = feat[cols_exist].copy() if cols_exist else pd.DataFrame(index=feat.index)
        if symbol and interval:
            keyname = _features_cache_key(symbol, interval, start_ts, end_ts, required_cols, run_id)
            _save_cached_features(sub, keyname)
        return df.join(sub, how="left")

    return df.join(feat, how="left")


# --------------------------------------------------------------------------------------
# Progress Granularity Helper (opsional)
# --------------------------------------------------------------------------------------

def _should_emit_progress(last_pct: int, new_pct: float, step_pct: int) -> Tuple[bool, int]:
    try:
        step = max(1, int(step_pct))
        bucket_now = int(new_pct // step) * step
        if bucket_now > last_pct:
            return True, bucket_now
        return False, last_pct
    except Exception:
        return False, last_pct


# ========= Screening (role-based) =========

def _to_float(x, default: float = float("-inf")) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if math.isnan(v):
            return default
        return v
    except Exception:
        return default


def _bool_first_true(x) -> int:
    return -1 if bool(x) else 0


def _trend_long_first(trend_val: Optional[str]) -> int:
    s = (trend_val or "").strip().upper()
    return -1 if s in ("UP", "BULL", "LONG") else 0


def _finalize_sort_and_rank(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not rows:
        return rows

    def _key(s: Dict[str, Any]):
        score = _to_float(s.get("score"), float("-inf"))
        rr = _to_float(s.get("rr_ratio"), float("-inf"))
        vol_k = _bool_first_true(s.get("volume_valid"))
        tr_k = _trend_long_first(s.get("trend"))
        sym = str(s.get("symbol", ""))
        return (-score, -rr, vol_k, tr_k, sym)

    rows.sort(key=_key)
    for i, s in enumerate(rows, start=1):
        s["rank"] = i
    return rows


def _cap_top_picks(rows: List[Dict[str, Any]], k: int = 3) -> None:
    if not rows:
        return
    for r in rows:
        r["top_pick"] = False
    for i, r in enumerate(rows):
        if i < max(0, int(k)):
            r["top_pick"] = True
        else:
            break


_FEATURE_EXCLUDE = {"open", "high", "low", "close", "volume"}


def _params_json_from_cfg(cfg_map: Dict[str, Any]) -> Dict[str, Any]:
    try:
        out: Dict[str, Any] = {}
        for k, v in (cfg_map or {}).items():
            if isinstance(v, dict):
                out[k] = {kk: vv for kk, vv in v.items() if vv is not None}
            else:
                out[k] = v
        return out
    except Exception:
        return dict(cfg_map or {})


def _row_features_json(df_feat: pd.DataFrame, ts: pd.Timestamp) -> Dict[str, Any]:
    if df_feat is None or df_feat.empty or ts not in df_feat.index:
        return {}
    idx = df_feat.index.get_loc(ts)
    features: Dict[str, Any] = {}
    for col in df_feat.columns:
        if col in _FEATURE_EXCLUDE:
            continue
        val = df_feat.iloc[idx][col]
        if pd.notna(val):
            try:
                features[col] = float(val)
            except Exception:
                features[col] = val if val is not None else None
    return features


# ========= Helpers DB (UPSERT) =========

def _signal_key(symbol: str, ts_signal, mode: str | None, interval: str) -> tuple[str, Any, str, str]:
    return (symbol, ts_signal, (mode or MODE_DEFAULT), interval)


def save_signals(db: Session, rows: List[Dict[str, Any]]) -> Dict[tuple, int]:
    """
    IMPORTANT:
    - signals.ts_signal in your DDL is `timestamp` (no timezone).
      Therefore we store WIB-naive to avoid ambiguity.
    """
    mapping: Dict[tuple, int] = {}
    if not rows:
        return mapping

    for r in rows:
        symbol = r["symbol"]

        # Force ts_signal to WIB-naive for DB consistency
        ts_signal_naive = _as_wib_naive(r["ts_signal"])
        if ts_signal_naive is None:
            # if invalid ts, skip
            continue

        mode = (r.get("mode") or MODE_DEFAULT)
        interval = r["interval"]
        key = _signal_key(symbol, ts_signal_naive, mode, interval)

        values = {
            "symbol": symbol,
            "ts_signal": ts_signal_naive,  # WIB-naive
            "interval": interval,
            "mode": mode,
            "reason": (r.get("reason") or ""),
            "entry": r.get("entry"),
            "tp1": r.get("tp1"),
            "tp2": r.get("tp2"),
            "cl": r.get("cl"),
            "rr_ratio": float(r.get("rr_ratio") or 0.0),
            "trend": (r.get("trend") or "Unknown"),
            "volume_valid": bool(r.get("volume_valid")) if r.get("volume_valid") is not None else None,
            "created_at": datetime.now(TZ_WIB),
        }

        ins = (
            pg_insert(m.Signal.__table__)
            .values(**values)
            .on_conflict_do_nothing(index_elements=["symbol", "ts_signal", "mode", "interval"])
            .returning(m.Signal.id)
        )
        new_id = db.execute(ins).scalar_one_or_none()

        if new_id is None:
            sel = (
                select(m.Signal.id)
                .where(
                    m.Signal.symbol == symbol,
                    m.Signal.ts_signal == ts_signal_naive,
                    m.Signal.mode == mode,
                    m.Signal.interval == interval,
                    )
                .limit(1)
            )
            new_id = db.execute(sel).scalar_one()

        mapping[key] = int(new_id)

    db.commit()
    return mapping


def save_features_at_signal_kv(db: Session, signal_id: int, features: Dict[str, Any]) -> None:
    if not features or signal_id is None:
        return

    table = m.FeatureAtSignal.__table__
    colnames = {c.name for c in table.columns}

    if "features_json" in colnames:
        def _canonize(d: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for k, v in (d or {}).items():
                if v is None:
                    continue
                try:
                    if isinstance(v, (np.floating, np.integer)):
                        v = float(v)
                    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                        continue
                except Exception:
                    pass
                try:
                    if isinstance(v, pd.Timestamp):
                        v = v.to_pydatetime().isoformat()
                except Exception:
                    pass
                out[str(k)] = v
            return out

        payload = _canonize(features)
        if not payload:
            return

        ins = pg_insert(table).values({"signal_id": signal_id, "features_json": payload})
        try:
            db.execute(
                ins.on_conflict_do_update(
                    index_elements=["signal_id"],
                    set_={"features_json": ins.excluded.features_json},
                )
            )
            db.commit()
            return
        except (ProgrammingError, IntegrityError):
            db.rollback()
            db.execute(delete(table).where(table.c.signal_id == signal_id))
            db.execute(pg_insert(table).values({"signal_id": signal_id, "features_json": payload}))
            db.commit()
            return

    rows = []
    for k, v in (features or {}).items():
        if v is None:
            continue
        try:
            if isinstance(v, (np.floating, np.integer)):
                v = float(v)
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                continue
        except Exception:
            pass
        rows.append({"signal_id": int(signal_id), "feature_name": str(k), "feature_value": v})
    if not rows:
        return

    ins = pg_insert(table).values(rows)
    try:
        db.execute(ins.on_conflict_do_nothing(index_elements=["signal_id", "feature_name"]))
    except ProgrammingError:
        db.execute(ins)
    db.commit()


def upsert_indicator_stats(db: Session, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    table = m.IndicatorStat.__table__
    cols = {c.name for c in table.columns}
    for r in rows:
        ins = pg_insert(table).values(r)
        set_dict: Dict[str, Any] = {}
        if "params_json" in cols:
            set_dict["params_json"] = ins.excluded.params_json
        if "metrics_json" in cols:
            set_dict["metrics_json"] = ins.excluded.metrics_json
        if "updated_at" in cols:
            set_dict["updated_at"] = ins.excluded.updated_at
        try:
            db.execute(
                ins.on_conflict_do_update(
                    index_elements=["symbol", "interval", "indicator"],
                    set_=set_dict or {},
                )
            )
        except ProgrammingError:
            db.execute(ins)
    db.commit()


# ========= Screening per interval =========

def _choose_indicators_cfg(
        db: Session,
        symbol: str,
        interval: str,
        *,
        preset_name: Optional[str],
        use_preset: bool,
        override_params: Optional[Dict[str, Any]],
        mode: str,
) -> Tuple[Dict[str, Any], str]:
    """
    Pilih peta indikator/preset/override untuk run ini.
    Selalu canonicalize agar *.choice terbaca dan dotted params ter-expand.
    """
    if use_preset and preset_name:
        prof = load_effective_preset(db, preset_name, symbol, interval) or {}
        if prof:
            return canonicalize_cfg_map(dict(prof), mode=mode), f"{preset_name}"

    if (not use_preset) and override_params:
        return canonicalize_cfg_map(dict(override_params), mode=mode), "__override__"

    return canonicalize_cfg_map(default_indicator_config(), mode=mode), "__default__"


def _inject_mode_defaults_into_cfg(cfg_map: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Isi default sizing dari profil mode (jika belum ada)."""
    prof = _mode_profile(mode)
    out = dict(cfg_map or {})
    out.setdefault("tp_mode", prof["tp_mode"])
    out.setdefault("tp_atr", prof["tp_atr"])
    out.setdefault("sl_atr", prof["sl_atr"])
    out.setdefault("max_hold", prof["max_hold"])
    out.setdefault("tp_pct", 0.03)
    out.setdefault("sl_pct", 0.02)
    return out


def run_screening_real(
        db: Session,
        mode: str,
        interval: str,
        date: Optional[str],
        symbols: List[str],
        min_rr: float = 1.0,
        lookback_bars: Optional[int] = None,
        *,
        preset_name: Optional[str] = None,
        override_params: Optional[Dict[str, Any]] = None,
        use_preset: Optional[bool] = None,
        runtime: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Hasil: list dict sinyal siap render & backtest (tanpa insert DB).
    Semua timestamp output disajikan sebagai WIB tz-aware (untuk UI/API).
    """
    out: List[Dict[str, Any]] = []
    profile = _mode_profile(mode)
    eff_lookback = int(lookback_bars or profile["lookback_bars"])

    if use_preset is None:
        use_preset = bool(preset_name)

    compute_subset = bool(_safe_get(runtime or {}, "compute_subset", True))
    run_id = _safe_get(runtime or {}, "run_id")
    eff_min_rr = float(min_rr) if (min_rr is not None) else float(profile["min_rr"])

    for sym in symbols:
        df = load_prices_df(db, sym, interval, end_date=date, lookback_bars=eff_lookback)
        if df.empty or len(df) < 60:
            continue

        cfg_map, cfg_src = _choose_indicators_cfg(
            db, sym, interval,
            preset_name=preset_name or "",
            use_preset=bool(use_preset),
            override_params=override_params,
            mode=mode,
        )
        cfg_map = _inject_mode_defaults_into_cfg(cfg_map, mode)

        cache_ctx = {
            "symbol": sym,
            "interval": interval,
            "run_id": run_id,
            "mode": mode,
        }

        df_feat = compute_indicators(df, cfg_map, compute_subset=compute_subset, cache_ctx=cache_ctx)

        roles = build_roles(cfg_map)
        sigs = make_signals(
            df_feat,
            roles,
            mode=mode,
            interval=interval,
            signal_date=date,
            preset_name=preset_name,
            cfg_map=cfg_map,
        )

        for s in sigs:
            s.symbol = sym
            if s.rr_ratio < (eff_min_rr or 0.0):
                continue

            # ts sinyal per-bar (penting jika scan-day)
            ts_sig_dt = _as_wib_aware(s.ts_signal_dt)
            if ts_sig_dt is None:
                # fallback aman: bar terakhir sesuai cut
                if date:
                    ts_cut = _end_of_day_wib(_to_wib_date(date) or _today_wib_date())
                    df_cut = df_feat[df_feat.index <= ts_cut]
                    eff_ts = df_cut.index[-1] if not df_cut.empty else None
                else:
                    eff_ts = df_feat.index[-1] if not df_feat.empty else None
                if eff_ts is None:
                    continue
                ts_sig_dt = _as_wib_aware(eff_ts)

            if ts_sig_dt is None:
                continue

            ts_sig = pd.Timestamp(ts_sig_dt)
            if ts_sig.tzinfo is None:
                ts_sig = ts_sig.tz_localize(TZ_WIB)
            else:
                ts_sig = ts_sig.tz_convert(TZ_WIB)

            features_json = _row_features_json(df_feat, ts_sig)
            params_json = _params_json_from_cfg(cfg_map)
            if cfg_src == "__override__":
                params_json["__override__"] = True
            elif cfg_src == "__default__":
                params_json["__default__"] = True

            payload = {
                **s.__dict__,
                "ts_signal_dt": ts_sig_dt,  # WIB aware
                "features_json": features_json,
                "params_json": params_json,
            }
            out.append(payload)

    _finalize_sort_and_rank(out)
    for r in out:
        r["top_pick"] = False
    return out


# ========= API: multi-interval + persist =========

def api_screen_run(
        db: Session,
        *,
        mode: str,
        intervals: List[str],
        date: Optional[str],
        symbols: List[str],
        min_rr: Optional[float] = None,
        top_k: int = 3,
        **kwargs: Any,
) -> Dict[str, Any]:
    """Screening lintas interval + persist ke DB (role-based, MODE-aware)."""
    if not symbols:
        return {"ok": False, "error": "symbols kosong"}
    ivs = [iv for iv in (intervals or []) if iv in {"1d", "4h", "1h", "15m", "10m", "5m"}]
    if not ivs:
        return {"ok": False, "error": "intervals kosong/tidak valid"}

    preset_name: Optional[str] = kwargs.get("preset_name")
    override_params: Optional[Dict[str, Any]] = kwargs.get("override_params")
    use_preset: Optional[bool] = kwargs.get("use_preset", None)
    runtime: Optional[Dict[str, Any]] = kwargs.get("runtime")
    lookback_bars: Optional[int] = kwargs.get("lookback_bars")
    if use_preset is None:
        use_preset = bool(preset_name)

    profile = _mode_profile(mode)
    eff_min_rr = float(min_rr) if (min_rr is not None) else float(profile["min_rr"])

    all_rows: List[Dict[str, Any]] = []
    per_interval: Dict[str, List[Dict[str, Any]]] = {}

    for iv in ivs:
        rows = run_screening_real(
            db=db,
            mode=mode,
            interval=iv,
            date=date,
            symbols=symbols,
            min_rr=eff_min_rr,
            lookback_bars=lookback_bars,
            preset_name=preset_name,
            override_params=override_params,
            use_preset=use_preset,
            runtime=runtime,
        )
        per_interval[iv] = rows
        all_rows.extend(rows)

    _finalize_sort_and_rank(all_rows)
    _cap_top_picks(all_rows, k=int(top_k or 3))

    # persist
    sig_rows: List[Dict[str, Any]] = []
    ist_rows: List[Dict[str, Any]] = []

    for r in all_rows:
        sym = r["symbol"]
        iv = r["interval"]

        # gunakan timestamp bar yang sebenarnya jika tersedia
        ts_sig_aw = _as_wib_aware(r.get("ts_signal_dt"))
        if ts_sig_aw is None:
            ts_sig_aw = _end_of_day_wib((_to_wib_date(r.get("signal_date")) or _today_wib_date()))

        # IMPORTANT for DB `timestamp` (no tz): store WIB-naive
        ts_sig_db = _as_wib_naive(ts_sig_aw)

        sig_rows.append(
            {
                "symbol": sym,
                "ts_signal": ts_sig_db,  # WIB-naive for DB
                "interval": iv,
                "mode": r.get("mode", MODE_DEFAULT),
                "reason": r.get("reason") or "",
                "entry": r.get("entry"),
                "tp1": r.get("tp1"),
                "tp2": r.get("tp2"),
                "cl": r.get("cl"),
                "rr_ratio": float(r.get("rr_ratio") or 0.0),
                "trend": r.get("trend") or "Unknown",
                "volume_valid": bool(r.get("volume_valid", False)),
            }
        )

    key_to_id = save_signals(db, sig_rows)

    for r, sig in zip(all_rows, sig_rows):
        key = (sig["symbol"], sig["ts_signal"], sig["mode"], sig["interval"])
        sig_id = key_to_id.get(key)
        if not sig_id:
            continue

        feats = r.get("features_json") or {}
        save_features_at_signal_kv(db, sig_id, feats)

        params_val = r.get("params_json") or {}
        metrics_json = {
            "score": r.get("score"),
            "rr_ratio": r.get("rr_ratio"),
            "trend": r.get("trend"),
            "top_pick": r.get("top_pick", False),
            "runtime_compute_subset": bool(_safe_get(runtime or {}, "compute_subset", True)),
            "mode": mode,
            "ts_signal_wib": (_as_wib_aware(sig.get("ts_signal")) or None).isoformat() if sig.get("ts_signal") else None,
        }
        ist_rows.append(
            {
                "symbol": sig["symbol"],
                "interval": sig["interval"],
                "indicator": "DYNAMIC_ROLES",
                "params_json": params_val,
                "metrics_json": metrics_json,
                "updated_at": datetime.now(TZ_WIB),
            }
        )

    if ist_rows:
        upsert_indicator_stats(db, ist_rows)

    return {
        "symbols": len(symbols),
        "intervals": ivs,
        "rows": all_rows,
        "per_interval": per_interval,
        "ok": True,
        "persisted": {"signals": len(sig_rows), "indicator_stats": len(ist_rows)},
    }


# ======================================================================================
# Optional preset applier (kompat adapter backtest.py)
# ======================================================================================

def apply_indicator_preset(
        symbol: str,
        interval: str,
        preset_name: Optional[str] = None,
        *,
        db: Session | None = None,
) -> Dict[str, Any]:
    """
    Kembalikan peta konfigurasi indikator hasil preset efektif bila tersedia.
    Selalu canonicalize supaya format preset apapun tetap kompatibel.
    """
    try:
        prof = load_effective_preset(db, (preset_name or ""), symbol, interval) if db is not None else None
        if prof:
            return canonicalize_cfg_map(dict(prof), mode=MODE_DEFAULT)
    except Exception:
        pass
    return canonicalize_cfg_map(default_indicator_config(), mode=MODE_DEFAULT)
