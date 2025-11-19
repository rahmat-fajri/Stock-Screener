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
    # NEW: gunakan helper untuk menambah 'atr' saat tp_mode='atr'
    infer_required_cols_from_params,
    # FIX: import yang hilang agar tidak NameError saat WFO/worker
    build_roles,
    infer_required_cols,
)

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
        # filter sensitivitas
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

def _features_cache_key(symbol: str, interval: str, start: Optional[pd.Timestamp],
                        end: Optional[pd.Timestamp], required: Set[str], run_id: Optional[str] = None) -> str:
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
            v = df_feat[c].to_numpy()
            npz_dict[c] = v
        np.savez_compressed(path, **npz_dict)
    except Exception:
        pass

def _load_cached_features(fname: str) -> Optional[pd.DataFrame]:
    path = _npz_safe_path(fname)
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=True) as npz:
            idx_iso = npz["__index__"].tolist()
            cols = [str(x) for x in npz["__columns__"].tolist()]
            data = {}
            for c in cols:
                data[c] = npz[c]
            idx = pd.to_datetime(idx_iso).tz_localize(TZ_WIB, nonexistent="shift_forward", ambiguous="NaT")
            df = pd.DataFrame(data, index=idx)
            df = df[cols]
            return df
    except Exception:
        return None

# ========= Utilities kecil =========

def _safe_get(d: Dict[str, Any], *path, default=None):
    cur = d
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
    if df is None or df.empty:
        return df
    x = df.copy()
    if not isinstance(x.index, pd.DatetimeIndex):
        x.index = pd.to_datetime(x.index, errors="coerce")
    x = x[~x.index.isna()].sort_index()
    if x.index.tz is None:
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
    "4h": 2,    # biasanya 2 bar/hari (pagi & siang)
    "1h": 6,    # ~6 jam/hari
    "15m": 24,  # 6*60/15
    "10m": 36,  # 6*60/10
    "5m": 72,   # 6*60/5
}

def _trading_days_to_calendar_days(days: int) -> int:
    """Konversi hari trading → hari kalender kira-kira (7/5) + sedikit buffer libur."""
    return int(math.ceil(days * 7.0 / 5.0) + 2)  # +2 hari untuk antisipasi libur

def _bars_to_start_date(end_date: Optional[str], interval: str, lookback_bars: int) -> date:
    """
    Versi trading-aware:
    - Hitung jumlah hari trading yang diperlukan = ceil(lookback / bars_per_day).
    - Tambah buffer ~20%.
    - Konversi ke hari kalender (7/5) + libur kecil.
    """
    ed = _to_wib_date(end_date) or _today_wib_date()
    bpd = int(_BARS_PER_DAY.get(interval, 1))
    need_days_trading = int(math.ceil(max(1, lookback_bars) / max(1, bpd)))
    need_days_trading = int(math.ceil(need_days_trading * 1.2))  # +20% buffer
    need_days_calendar = _trading_days_to_calendar_days(need_days_trading)
    span = timedelta(days=need_days_calendar)
    return (datetime.combine(ed, datetime.min.time()) - span).date()

def _round_to_tick(x: float, tick: float = 0.01) -> float:
    try:
        return float(round(float(x) / tick) * tick)
    except Exception:
        return float(x or 0.0)

# ========= Read/ensure price cache =========

def _read_prices_df(db: Session, symbol: str, interval: str,
                    start_dt: Optional[datetime], end_dt: Optional[datetime]) -> pd.DataFrame:
    conds = [m.StockPrice.symbol == symbol, m.StockPrice.interval == interval]
    if start_dt is not None:
        conds.append(m.StockPrice.ts >= start_dt)  # ts di DB bertipe timestamptz (WIB-aware)
    if end_dt is not None:
        conds.append(m.StockPrice.ts <= end_dt)
    q = select(
        m.StockPrice.ts, m.StockPrice.open, m.StockPrice.high,
        m.StockPrice.low, m.StockPrice.close, m.StockPrice.volume
    ).where(and_(*conds)).order_by(m.StockPrice.ts.asc())
    rows = db.execute(q).all()
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    ts = [r[0] for r in rows]
    df = pd.DataFrame({
        "open": [r[1] for r in rows],
        "high": [r[2] for r in rows],
        "low":  [r[3] for r in rows],
        "close":[r[4] for r in rows],
        "volume":[r[5] for r in rows],
    }, index=pd.to_datetime(ts))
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
    Jika intraday (1h, 4h, dll) gagal ambil langsung dari Yahoo/DB,
    otomatis fallback resample dari interval lebih kecil (mis. 5m/15m)
    agar WFO dan screening tetap bisa berjalan.
    """
    ed = _to_wib_date(end_date) or _today_wib_date()
    end_dt = _end_of_day_wib(ed)
    start_d = _bars_to_start_date(end_date, interval, lookback_bars)
    start_dt = datetime.combine(start_d, datetime.min.time(), tzinfo=TZ_WIB)

    # --- 1️⃣ Coba baca dari DB langsung
    df_db = _read_prices_df(db, symbol, interval, start_dt, end_dt)
    df_db = _normalize_index_wib(df_db)

    need_bars = max(80, int(0.5 * max(1, lookback_bars)))  # ambang rasio (selaras & lebih longgar)
    have_bars = int(len(df_db))
    have_ok = have_bars >= need_bars

    if have_ok:
        print(f"[OK] {symbol} {interval} have={have_bars} need>={need_bars} "
              f"window=[{start_dt.isoformat()} → {end_dt.isoformat()}] src=DB")
        return df_db, None

    # --- 2️⃣ Jika belum cukup, coba fetch langsung (primary)
    try:
        _ = fetch_prices_if_needed(
            db=db, symbol=symbol, interval=interval,
            start=_safe_str(start_dt), end=_safe_str(end_dt)
        )
        df_after = _read_prices_df(db, symbol, interval, start_dt, end_dt)
        df_after = _normalize_index_wib(df_after)
        have_bars2 = int(len(df_after))
        if have_bars2 >= need_bars:
            print(f"[OK] {symbol} {interval} have={have_bars2} need>={need_bars} "
                  f"window=[{start_dt.isoformat()} → {end_dt.isoformat()}] src=direct_fetch")
            return df_after, "direct_fetch"
    except Exception as e:
        print(f"[WARN] fetch_prices_if_needed gagal untuk {symbol} {interval}: {e}")

    # --- 3️⃣ Widen-retry: perluas jendela (×2) sekali lagi sebelum resample
    try:
        start_d2 = start_d - timedelta(days=max(5, (datetime.now(TZ_WIB).date() - start_d).days))  # fallback aman
        # versi deterministik: perbanyak hari kalender (×2 kebutuhan awal)
        start_d2 = _bars_to_start_date(end_date, interval, lookback_bars * 2)
        start_dt2 = datetime.combine(start_d2, datetime.min.time(), tzinfo=TZ_WIB)
        _ = fetch_prices_if_needed(
            db=db, symbol=symbol, interval=interval,
            start=_safe_str(start_dt2), end=_safe_str(end_dt)
        )
        df_after2 = _read_prices_df(db, symbol, interval, start_dt2, end_dt)
        df_after2 = _normalize_index_wib(df_after2)
        have_bars3 = int(len(df_after2))
        if have_bars3 >= need_bars:
            print(f"[OK] {symbol} {interval} have={have_bars3} need>={need_bars} "
                  f"window=[{start_dt2.isoformat()} → {end_dt.isoformat()}] src=direct_fetch_widen")
            return df_after2, "direct_fetch_widen"
        else:
            print(f"[INFO] {symbol} {interval} widen-retry still short "
                  f"(have={have_bars3} need>={need_bars}) window=[{start_dt2.isoformat()} → {end_dt.isoformat()}]")
    except Exception as e:
        print(f"[WARN] widen-retry gagal untuk {symbol} {interval}: {e}")

    # --- 4️⃣ Jika interval punya sumber turunan (derived) → resample otomatis
    if is_derived_interval(interval):
        src = derive_source_interval(interval)
    else:
        # fallback manual HANYA untuk interval derived yang belum termapping eksplisit
        src = "5m" if interval == "10m" else "1h" if interval == "4h" else None

    if src:
        try:
            _ = fetch_prices_if_needed(
                db=db, symbol=symbol, interval=src,
                start=_safe_str(start_dt), end=_safe_str(end_dt)
            )
            df_src = _read_prices_df(db, symbol, src, start_dt, end_dt)
            df_src = _normalize_index_wib(df_src)
            if not df_src.empty:
                df_res = resample_ohlcv_to(df_src, interval)
                df_res = _normalize_index_wib(df_res)

                if not df_res.empty:
                    # Simpan hasil resample ke DB agar bisa dipakai WFO
                    rows = [{
                        "symbol": symbol,
                        "ts": ts.to_pydatetime(),
                        "interval": interval,
                        "open": float(r["open"]) if pd.notna(r["open"]) else None,
                        "high": float(r["high"]) if pd.notna(r["high"]) else None,
                        "low": float(r["low"]) if pd.notna(r["low"]) else None,
                        "close": float(r["close"]) if pd.notna(r["close"]) else None,
                        "volume": float(r["volume"]) if pd.notna(r["volume"]) else None,
                    } for ts, r in df_res.iterrows()]

                    if rows:
                        ins = pg_insert(m.StockPrice.__table__).values(rows)
                        db.execute(ins.on_conflict_do_nothing(
                            index_elements=["symbol", "ts", "interval"]
                        ))
                        db.commit()
                    print(f"[INFO] {symbol} {interval} → resample sukses dari {src} ({len(df_res)} bars)")
                    return df_res, f"resampled_from_{src}"
        except Exception as e:
            print(f"[WARN] resample fallback gagal untuk {symbol} {interval}: {e}")

    # --- 5️⃣ Jika semua gagal, kembalikan DataFrame kosong agar guard bisa skip
    print(f"[WARN] Tidak ada data cukup untuk {symbol} {interval}. "
          f"have={have_bars} need>={need_bars} window=[{start_dt.isoformat()} → {end_dt.isoformat()}]")
    return df_db, None

def load_prices_df(
        db: Session,
        symbol: str,
        interval: str,
        end_date: Optional[str],
        lookback_bars: int = 300,
) -> pd.DataFrame:
    """
    Wrapper aman untuk mengambil harga (DB → fetch → resample fallback).
    Pastikan data intraday tetap tersedia minimal dari hasil resample.
    """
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
# Role-based: build_roles / infer_required_cols / make_signals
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

def _get_last(df: pd.DataFrame, col: str, i: Optional[int] = None, default=np.nan):
    if col not in df.columns or df.empty:
        return default
    if i is None:
        return df[col].iloc[-1]
    pos = min(max(0, int(i)), len(df) - 1)
    return df[col].iloc[pos]

def _last_cross_up(a: pd.Series, b: pd.Series, lookback: int = 3) -> bool:
    if a is None or b is None or len(a) < 2 or len(b) < 2:
        return False
    L = min(lookback + 1, len(a))
    aa = a.tail(L).to_numpy()
    bb = b.tail(L).to_numpy()
    if len(aa) < 2 or len(bb) < 2:
        return False
    return (aa[-2] <= bb[-2]) and (aa[-1] > bb[-1])

def _filter_eval(df: pd.DataFrame, ind: str, *, mode: str) -> Tuple[bool, str]:
    """
    Evaluasi filter (harus true) — sensitif mode (ADX & volume/VWAP guard).
    """
    profile = _mode_profile(mode)
    adx_min = float(profile.get("adx_min", 18.0))
    ind = str(ind)
    close = _get_last(df, "close", default=np.nan)

    if ind == "ADX":
        v = _get_last(df, "adx", default=np.nan)
        if pd.notna(v) and v >= adx_min:
            return True, f"ADX≥{adx_min:.0f}({v:.1f})"
        return False, f"ADX<{adx_min:.0f}"

    if ind == "EMA":
        ef = _get_last(df, "ema_fast", default=np.nan)
        es = _get_last(df, "ema_slow", default=np.nan)
        if pd.notna(ef) and pd.notna(es) and ef > es:
            return True, "EMA_fast>EMA_slow"
        return False, "EMA_fast≤EMA_slow"

    if ind == "HMA":
        h = _get_last(df, "hma", default=np.nan)
        if pd.notna(h) and pd.notna(close) and close >= h:
            return True, "Close≥HMA"
        return False, "Close<HMA"

    if ind == "Supertrend":
        tr = _get_last(df, "supertrend_trend", default=np.nan)
        if pd.notna(tr) and tr > 0:
            return True, "Supertrend UP"
        return False, "Supertrend DOWN"

    if ind == "BB":
        mid = _get_last(df, "bb_mid", default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close >= mid:
            return True, "Close≥BB_mid"
        return False, "Close<BB_mid"

    if ind == "KC":
        mid = _get_last(df, "kc_mid", default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close >= mid:
            return True, "Close≥KC_mid"
        return False, "Close<KC_mid"

    if ind == "Donchian":
        mid = _get_last(df, "donch_mid", default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close >= mid:
            return True, "Close≥Donch_mid"
        return False, "Close<Donch_mid"

    if ind == "VWAP_Bands":
        vwap = _get_last(df, "vwap", default=np.nan)
        if pd.notna(vwap) and pd.notna(close) and close >= vwap:
            return True, "Close≥VWAP"
        return False, "Close<VWAP"

    # lain-lain: pass
    return True, f"{ind}:pass"

def _confirm_eval(df: pd.DataFrame, ind: str) -> Tuple[bool, str]:
    if ind == "OBV_Slope":
        v = _get_last(df, "obv_slope", default=np.nan)
        if pd.notna(v) and v > 0:
            return True, "OBV_slope>0"
        return False, "OBV_slope≤0"
    # default: treated as pass
    return True, f"{ind}:ok"

def _volume_valid(df: pd.DataFrame, *, mode: str) -> bool:
    try:
        profile = _mode_profile(mode)
        vz_min = float(profile.get("vol_z_min", 0.0))
        vz = _get_last(df, "vol_z", default=0.0)
        return bool(pd.notna(vz) and float(vz) >= vz_min)
    except Exception:
        return True

def _trigger_eval(df: pd.DataFrame, ind: str) -> Tuple[bool, str]:
    """
    Evaluasi pemicu long sederhana per indikator pada bar terakhir.
    Return (bool, reason_piece).
    """
    ind = str(ind)
    close = _get_last(df, "close", default=np.nan)

    if ind == "RSI":
        v = _get_last(df, "rsi", default=np.nan)
        if pd.notna(v) and v >= 50.0:
            return True, f"RSI≥50({v:.1f})"
        return False, "RSI<50"

    if ind == "StochRSI":
        k = _get_last(df, "stochrsi_k", default=np.nan)
        d = _get_last(df, "stochrsi_d", default=np.nan)
        if pd.notna(k) and pd.notna(d) and k > d and k >= 50.0:
            return True, f"StochRSI K>D ({k:.1f}>{d:.1f})"
        return False, "StochRSI K≤D/low"

    if ind == "MACD":
        h = _get_last(df, "macd_hist", default=np.nan)
        if pd.notna(h) and h > 0:
            return True, f"MACD_hist>0({h:.3f})"
        return False, "MACD_hist≤0"

    if ind == "CMO":
        v = _get_last(df, "cmo", default=np.nan)
        if pd.notna(v) and v > 0:
            return True, f"CMO>0({v:.1f})"
        return False, "CMO≤0"

    if ind == "TSI":
        v = _get_last(df, "tsi", default=np.nan)
        if pd.notna(v) and v > 0:
            return True, f"TSI>0({v:.1f})"
        return False, "TSI≤0"

    if ind == "BB":
        mid = _get_last(df, "bb_mid", default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close > mid:
            return True, "Close>BB_mid"
        return False, "Close≤BB_mid"

    if ind == "KC":
        mid = _get_last(df, "kc_mid", default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close > mid:
            return True, "Close>Keltner_mid"
        return False, "Close≤Keltner_mid"

    if ind == "Donchian":
        mid = _get_last(df, "donch_mid", default=np.nan)
        if pd.notna(mid) and pd.notna(close) and close > mid:
            return True, "Close>Donch_mid"
        return False, "Close≤Donch_mid"

    if ind == "VWAP_Bands":
        vwap = _get_last(df, "vwap", default=np.nan)
        if pd.notna(vwap) and pd.notna(close) and close > vwap:
            return True, "Close>VWAP"
        return False, "Close≤VWAP"

    if ind == "EMA":
        ef = _get_last(df, "ema_fast", default=np.nan)
        es = _get_last(df, "ema_slow", default=np.nan)
        if pd.notna(ef) and pd.notna(es) and ef > es and close > ef:
            return True, "EMA_fast>EMA_slow & Close>EMA_fast"
        return False, "EMA trend/price not aligned"

    if ind == "HMA":
        h = _get_last(df, "hma", default=np.nan)
        if pd.notna(h) and pd.notna(close) and close > h:
            return True, "Close>HMA"
        return False, "Close≤HMA"

    if ind == "Supertrend":
        tr = _get_last(df, "supertrend_trend", default=np.nan)
        st = _get_last(df, "supertrend", default=np.nan)
        if pd.notna(tr) and pd.notna(st) and tr > 0 and close > st:
            return True, "Supertrend UP & Close>ST"
        return False, "Supertrend DOWN/Close≤ST"

    # default: tidak mengenal → no trigger
    return False, f"{ind}:no-trigger"

def make_signals(
        df: pd.DataFrame,
        roles: Dict[str, Any],
        *,
        mode: str,
        interval: str,
        signal_date: Optional[str],
        preset_name: Optional[str],
) -> List[Signal]:
    """
    Bangun 0/1 sinyal long di bar terakhir berdasar roles.
    """
    if df.empty:
        return []

    # pilih bar sinyal sesuai backdate (WIB)
    if signal_date:
        ts_cut = _end_of_day_wib(_to_wib_date(signal_date) or _today_wib_date())
        df_sig = df[df.index <= ts_cut].tail(1)
    else:
        df_sig = df.tail(1)
    if df_sig.empty:
        return []

    idx = df.index.get_loc(df_sig.index[-1])
    close = float(df["close"].iloc[idx])

    reasons: List[str] = []
    # ===== TRIGGERS =====
    trig_list = [t.get("name") for t in (roles.get("trigger") or []) if t.get("name")]
    # ambil hanya 1-2 sesuai trigger_count
    tc = int(_safe_get(roles, "logic", "trigger_count", default=1) or 1)
    tl = str(_safe_get(roles, "logic", "trigger_logic", default="AND") or "AND").upper()
    trig_list = trig_list[: max(1, min(2, tc))]

    trig_votes: List[bool] = []
    for ind in trig_list:
        ok, rs = _trigger_eval(df, ind)
        trig_votes.append(bool(ok))
        reasons.append(rs)

    if not trig_votes:
        return []  # tidak ada trigger

    trig_ok = all(trig_votes) if tl == "AND" else any(trig_votes)
    if not trig_ok:
        return []

    # ===== FILTERS =====
    for it in (roles.get("filter") or []):
        ok, rs = _filter_eval(df, str(it.get("name")), mode=mode)
        reasons.append(rs)
        if not ok:
            return []

    # ===== CONFIRMS =====
    for it in (roles.get("confirm") or []):
        ok, rs = _confirm_eval(df, str(it.get("name")))
        reasons.append(rs)
        if not ok:
            return []

    # ===== TREND label ringan =====
    trend = "Unknown"
    ef = _get_last(df, "ema_fast", default=np.nan)
    es = _get_last(df, "ema_slow", default=np.nan)
    if pd.notna(ef) and pd.notna(es):
        trend = "UP" if ef > es else "DOWN"

    # ===== SIZING / EXIT =====
    sizer = roles.get("sizer") or {}
    tp_mode = str(sizer.get("tp_mode", "atr")).lower()
    atr_val = _get_last(df, "atr", default=np.nan)

    # fallback jika tp_mode='atr' tapi atr tidak tersedia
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
    elif tp_mode == "bars":
        # simple: stop % kecil + hold-based exit (tp2 ~ 2x)
        sl_pct = float(sizer.get("sl_pct", 0.02))
        tp_pct = float(sizer.get("tp_pct", 0.03))
        cl = _round_to_tick(entry * (1.0 - sl_pct))
        tp1 = _round_to_tick(entry * (1.0 + sl_pct))
        tp2 = _round_to_tick(entry * (1.0 + tp_pct))
    else:  # percent
        sl_pct = float(sizer.get("sl_pct", 0.02))
        tp_pct = float(sizer.get("tp_pct", 0.03))
        cl = _round_to_tick(entry * (1.0 - sl_pct))
        tp1 = _round_to_tick(entry * (1.0 + sl_pct))
        tp2 = _round_to_tick(entry * (1.0 + tp_pct))

    rr = (tp2 - entry) / max(1e-6, (entry - cl))

    # skor sederhana
    vz = df.get("vol_z", pd.Series([0.0] * len(df), index=df.index)).iloc[idx]
    try:
        vz_c = max(-3.0, min(3.0, float(vz)))
    except Exception:
        vz_c = 0.0
    score = float((0.5 * rr) + (0.2 * vz_c))

    sig = Signal(
        symbol="",
        mode=(mode or MODE_DEFAULT),
        interval=interval,
        signal_date=str(df_sig.index[-1].date()),
        entry=float(entry),
        tp1=float(tp1),
        tp2=float(tp2),
        cl=float(cl),
        rr_ratio=float(rr),
        reason=", ".join([r for r in reasons if r]) or "rules-modular",
        score=score,
        trend=trend,
        volume_valid=_volume_valid(df, mode=mode),
        using_preset=preset_name or "(default)",
    )
    return [sig]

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
      - "trend.choice"="EMA" → dicatat ke base_cfg["trend.choice"]="EMA"
    """
    cfg = default_indicator_config()
    # mulai dari base_cfg jika disediakan
    for k, v in (base_cfg or {}).items():
        cfg[k] = copy.deepcopy(v)

    if not isinstance(params, dict):
        return cfg

    for k, v in params.items():
        if not isinstance(k, str):
            continue
        if k.endswith(".choice"):
            cfg[k] = v
            # juga catat ke __choices__ (opsional)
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
            # simpan apa adanya (mis. tp_mode, tp_atr...) — bukan bagian indikator tetapi berguna di make_signals
            cfg[k] = v
    return cfg

def _indicator_cfg_from_roles(full_cfg: Dict[str, Any], roles: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Dari full_cfg (DEFAULT_CFG + overrides) dan roles → ambil subset indikator yang diperlukan.
    Tambahan penting: jika tp_mode='atr' → pastikan ATR ikut dihitung meski tidak dipilih di *.choice.
    """
    needed: Set[str] = set()
    for key in ("trigger", "filter", "confirm"):
        for it in (roles.get(key) or []):
            nm = str(it.get("name"))
            if nm and nm != "None":
                needed.add(nm)

    # === NEW: auto-include ATR kalau tp_mode='atr' ===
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
        indicators_cfg: Optional[Dict[str, Dict[str, Any]]],
        *,
        compute_subset: bool = False,
        cache_ctx: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Dinamis & efisien (role-aware via *.choice dalam cfg):
      - Ekstrak roles dari cfg, hitung hanya indikator yang diperlukan.
      - Jika compute_subset=True → cache per subset kolom.
      - ATR akan tetap dihitung ketika tp_mode='atr' meskipun 'volatility.choice' bukan 'ATR'.
    """
    if df is None or df.empty:
        return df

    cfg_map = indicators_cfg if (indicators_cfg and isinstance(indicators_cfg, dict)) else default_indicator_config()

    # bangun roles dari cfg (memanfaatkan *.choice)
    roles = build_roles(cfg_map)

    # subset indikator yang benar-benar dipakai (+ ATR jika tp_mode='atr')
    chosen_cfg = _indicator_cfg_from_roles(cfg_map, roles)

    # kolom required (subset)
    required_cols: Set[str] = set()
    if compute_subset:
        # union dua sumber: roles (aktif) + helper dari params (agar 'atr' terikut saat tp_mode='atr')
        required_cols = infer_required_cols(roles) | infer_required_cols_from_params(cfg_map)

    symbol = (cache_ctx or {}).get("symbol")
    interval = (cache_ctx or {}).get("interval")
    run_id = (cache_ctx or {}).get("run_id")
    start_ts = df.index[0] if len(df) else None
    end_ts = df.index[-1] if len(df) else None

    # coba cache jika subset
    if compute_subset and symbol and interval and required_cols:
        keyname = _features_cache_key(symbol, interval, start_ts, end_ts, required_cols, run_id)
        cached = _load_cached_features(keyname)
        if cached is not None:
            out = df.join(cached, how="left")
            if "volume" in df.columns and "vol_z" not in out.columns:
                out["vol_z"] = _volume_zscore(df["volume"])
            return out

    # hitung fitur
    feat = build_features(df, chosen_cfg, required=required_cols if compute_subset else None)

    # volume zscore
    if "volume" in df.columns and "vol_z" not in feat.columns:
        feat["vol_z"] = _volume_zscore(df["volume"])

    # cache bila subset
    if compute_subset and required_cols:
        cols_exist = [c for c in required_cols if c in feat.columns]
        sub = feat[cols_exist].copy() if cols_exist else pd.DataFrame(index=feat.index)
        if symbol and interval:
            keyname = _features_cache_key(symbol, interval, start_ts, end_ts, required_cols, run_id)
            _save_cached_features(sub, keyname)
        out = df.join(sub, how="left")
        return out

    return df.join(feat, how="left")

# --------------------------------------------------------------------------------------
# Progress Granularity Helper (opsional, untuk loop trial/fold)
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
    mapping: Dict[tuple, int] = {}
    if not rows:
        return mapping

    for r in rows:
        symbol = r["symbol"]
        ts_signal = r["ts_signal"]  # tz-aware WIB
        mode = (r.get("mode") or MODE_DEFAULT)
        interval = r["interval"]
        key = _signal_key(symbol, ts_signal, mode, interval)

        values = {
            "symbol": symbol,
            "ts_signal": ts_signal,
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

        ins = pg_insert(m.Signal.__table__).values(**values) \
            .on_conflict_do_nothing(index_elements=["symbol", "ts_signal", "mode", "interval"]) \
            .returning(m.Signal.id)
        new_id = db.execute(ins).scalar_one_or_none()

        if new_id is None:
            sel = select(m.Signal.id).where(
                m.Signal.symbol == symbol,
                m.Signal.ts_signal == ts_signal,
                m.Signal.mode == mode,
                m.Signal.interval == interval,
                ).limit(1)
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
            db.execute(ins.on_conflict_do_update(
                index_elements=["signal_id"],
                set_={"features_json": ins.excluded.features_json}
            ))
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
        if "metric_json" in cols:
            set_dict["metric_json"] = ins.excluded.metric_json
        elif "metrics_json" in cols:
            set_dict["metrics_json"] = ins.excluded.metrics_json
        if "updated_at" in cols:
            set_dict["updated_at"] = ins.excluded.updated_at
        try:
            db.execute(ins.on_conflict_do_update(
                index_elements=["symbol", "interval", "indicator"],
                set_=set_dict or {}
            ))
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
) -> Tuple[Dict[str, Any], str]:
    """
    Pilih peta indikator/preset/override untuk run ini.
    """
    if use_preset and preset_name:
        prof = load_effective_preset(db, preset_name, symbol, interval) or {}
        if prof:
            return dict(prof), f"{preset_name}"
    if (not use_preset) and override_params:
        return dict(override_params), "__override__"
    return default_indicator_config(), "__default__"

def _inject_mode_defaults_into_cfg(cfg_map: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """
    Jika parameter sizing tidak di-override atau tidak ada di preset,
    isi dengan default dari profil mode agar make_signals() konsisten.
    """
    prof = _mode_profile(mode)
    out = dict(cfg_map or {})
    out.setdefault("tp_mode", prof["tp_mode"])
    out.setdefault("tp_atr", prof["tp_atr"])
    out.setdefault("sl_atr", prof["sl_atr"])
    out.setdefault("max_hold", prof["max_hold"])
    # percent fallback defaults (jaga-jaga)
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
    Role-based; tidak ada indikator wajib. Minimal wajib ada trigger (di-enforce di core, guarded di sini).
    Sekarang: sensitif MODE (swing/intraday/scalping) → sizing defaults, filter, min_rr, lookback.
    """
    out: List[Dict[str, Any]] = []
    profile = _mode_profile(mode)
    eff_lookback = int(lookback_bars or profile["lookback_bars"])

    if use_preset is None:
        use_preset = bool(preset_name)

    compute_subset = bool(_safe_get(runtime or {}, "compute_subset", True))
    run_id = _safe_get(runtime or {}, "run_id")
    # min_rr arg >0 akan dipakai; jika tidak, gunakan dari profil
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
        )
        # inject default sizing dari profil mode (jika belum ada)
        cfg_map = _inject_mode_defaults_into_cfg(cfg_map, mode)

        cache_ctx = {
            "symbol": sym,
            "interval": interval,
            "start": df.index[0] if len(df) else None,
            "end": df.index[-1] if len(df) else None,
            "run_id": run_id,
        }

        df_feat = compute_indicators(
            df, cfg_map,
            compute_subset=compute_subset,
            cache_ctx=cache_ctx,
        )

        # tentukan ts sinyal efektif (respect backdate)
        if date:
            ts_cut = _end_of_day_wib(_to_wib_date(date) or _today_wib_date())
            eff_ts = df_feat[df_feat.index <= ts_cut].index[-1] if not df_feat.empty else None
        else:
            eff_ts = df_feat.index[-1] if not df_feat.empty else None
        if eff_ts is None:
            continue

        roles = build_roles(cfg_map)
        sigs = make_signals(df_feat, roles, mode=mode, interval=interval, signal_date=date, preset_name=preset_name)

        for s in sigs:
            s.symbol = sym
            if s.rr_ratio < (eff_min_rr or 0.0):
                continue

            features_json = _row_features_json(df_feat, eff_ts)
            params_json = _params_json_from_cfg(cfg_map)
            if cfg_src == "__override__": params_json["__override__"] = True
            elif cfg_src == "__default__": params_json["__default__"] = True

            payload = {
                **s.__dict__,
                "ts_signal_dt": eff_ts.to_pydatetime(),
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
    """
    Screening lintas interval + persist ke DB (role-based, MODE-aware).
    """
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
            db=db, mode=mode, interval=iv, date=date, symbols=symbols,
            min_rr=eff_min_rr, lookback_bars=lookback_bars,
            preset_name=preset_name, override_params=override_params, use_preset=use_preset,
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
        ts_sig = _end_of_day_wib((_to_wib_date(r.get("signal_date")) or _today_wib_date()))
        sig_rows.append({
            "symbol": sym,
            "ts_signal": ts_sig,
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
        })

    key_to_id = save_signals(db, sig_rows)

    for r, sig in zip(all_rows, sig_rows):
        key = (sig["symbol"], sig["ts_signal"], sig["mode"], sig["interval"])
        sig_id = key_to_id.get(key)
        if not sig_id:
            continue

        feats = r.get("features_json") or {}
        save_features_at_signal_kv(db, sig_id, feats)

        params_val = r.get("params_json") or {}
        metric_json = {
            "score": r.get("score"),
            "rr_ratio": r.get("rr_ratio"),
            "trend": r.get("trend"),
            "top_pick": r.get("top_pick", False),
            "runtime_compute_subset": bool(_safe_get(runtime or {}, "compute_subset", True)),
            "mode": mode,
        }
        ist_rows.append({
            "symbol": sig["symbol"],
            "interval": sig["interval"],
            "indicator": "DYNAMIC_ROLES",
            "params_json": params_val,
            "metric_json": metric_json,
            "updated_at": datetime.now(TZ_WIB),
        })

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
# NEW: Optional preset applier (untuk kompat adapter backtest.py)
# ======================================================================================

def apply_indicator_preset(symbol: str, interval: str, preset_name: Optional[str] = None, *, db: Session | None = None) -> Dict[str, Any]:
    """
    Kembalikan peta konfigurasi indikator hasil preset efektif bila tersedia.
    - Bila preset_name None/"" → gunakan preset efektif default pair (jika ada); jika tidak ada, fallback DEFAULT_CFG.
    - Signature disesuaikan agar bisa dipanggil langsung dari adapter (backtest.py).
    """
    try:
        prof = load_effective_preset(db, (preset_name or ""), symbol, interval) if db is not None else None
        if prof:
            return dict(prof)
    except Exception:
        pass
    return default_indicator_config()
