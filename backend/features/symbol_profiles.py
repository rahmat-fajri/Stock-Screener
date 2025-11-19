# backend/features/symbol_profiles.py
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db import models as m
from backend.db.session import SessionLocal

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    from backports.zoneinfo import ZoneInfo  # type: ignore

log = logging.getLogger("features.symbol_profiles")

TZ_NAME = "Asia/Jakarta"
WIB = ZoneInfo(TZ_NAME)

# ------------------------------------------------------------
# (Optional) reuse helper dari indicator_stats bila tersedia
# ------------------------------------------------------------
try:
    from backend.features.indicator_stats import (  # type: ignore
        _load_ohlcv_window as _load_ohlcv_window_stats,
        _build_metrics as _build_metrics_stats,
    )

    _HAS_INDICATOR_HELPERS = True
except Exception:  # pragma: no cover
    _HAS_INDICATOR_HELPERS = False


# ------------------------------------------------------------
# Fallback helpers (kalau indicator_stats belum tersedia)
# ------------------------------------------------------------
def _ensure_aware_wib(dt: Optional[datetime]) -> datetime:
    """
    Pastikan datetime aware & di WIB. Jika None → now WIB.
    """
    if dt is None:
        return datetime.now(WIB)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=WIB)
    return dt.astimezone(WIB)


def _load_ohlcv_window_fallback(
        db: Session,
        symbol: str,
        interval: str,
        end_ts_wib: datetime,
        lookback_bars: int,
) -> pd.DataFrame:
    """
    Fallback sederhana: ambil window ~ N hari ke belakang dari end_ts_wib
    hanya berdasarkan data StockPrice tanpa logika bars_per_day canggih.
    Dipakai jika helper dari indicator_stats tidak tersedia.
    """
    # kira-kira 6 bar/hari untuk intraday, 1 bar/hari untuk 1d
    iv = (interval or "").lower()
    if iv == "1d":
        bars_per_day = 1
    elif iv.endswith("h") or iv.endswith("m"):
        bars_per_day = 6
    else:
        bars_per_day = 1

    days_needed = max(2, int(lookback_bars / max(1, bars_per_day)) + 2)
    end_date = end_ts_wib.date()
    start_date = end_date - timedelta(days=days_needed)

    start_ts_wib = datetime(start_date.year, start_date.month, start_date.day, 0, 0, 0, 0, tzinfo=WIB)

    if start_ts_wib >= end_ts_wib:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    q = (
        select(m.StockPrice)
        .where(m.StockPrice.symbol == symbol)
        .where(m.StockPrice.interval == interval)
        .where(m.StockPrice.ts >= start_ts_wib)
        .where(m.StockPrice.ts <= end_ts_wib)
        .order_by(m.StockPrice.ts.asc())
    )

    rows = db.execute(q).scalars().all()
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame(
        {
            "ts": [r.ts for r in rows],
            "open": [r.open for r in rows],
            "high": [r.high for r in rows],
            "low": [r.low for r in rows],
            "close": [r.close for r in rows],
            "volume": [r.volume for r in rows],
        }
    ).set_index("ts")

    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize(WIB)
    else:
        idx = idx.tz_convert(WIB)
    df.index = idx

    return df[["open", "high", "low", "close", "volume"]].dropna(how="any")


def _safe_stats(series: pd.Series) -> Dict[str, Any]:
    if series is None or series.empty:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
        }
    s = series.astype(float)
    return {
        "count": int(s.shape[0]),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=0)) if s.shape[0] > 1 else 0.0,
        "min": float(s.min()),
        "max": float(s.max()),
    }


def _build_metrics_fallback(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Fallback sederhana: statistik ringkas kalau helper dari indicator_stats tidak tersedia.
    """
    if df.empty:
        return {
            "window": {"bars": 0, "start_ts": None, "end_ts": None},
            "price": _safe_stats(pd.Series(dtype=float)),
            "volume": _safe_stats(pd.Series(dtype=float)),
            "extra": {},
        }

    df = df.sort_index()
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    start_ts = df.index[0]
    end_ts = df.index[-1]

    # range harga
    try:
        price_min = close.min()
        price_max = close.max()
        price_range_pct = float((price_max - price_min) / price_min) if price_min > 0 else None
    except Exception:
        price_range_pct = None

    try:
        vol_mean = float(volume.mean())
        vol_p95 = float(volume.quantile(0.95))
        volume_spike_ratio = float(vol_p95 / vol_mean) if vol_mean > 0 else None
    except Exception:
        volume_spike_ratio = None

    return {
        "window": {
            "bars": int(df.shape[0]),
            "start_ts": start_ts.isoformat(),
            "end_ts": end_ts.isoformat(),
        },
        "price": _safe_stats(close),
        "volume": _safe_stats(volume),
        "extra": {
            "price_range_pct": price_range_pct,
            "volume_spike_ratio": volume_spike_ratio,
        },
    }


# ------------------------------------------------------------
# Klasifikasi profile → suggested_json
# ------------------------------------------------------------
def _classify_symbol_profile(
        symbol: str,
        interval: str,
        metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Terjemahkan metrics_json menjadi label yang gampang dipakai screener/WFO.
    Contoh output:
      - liquidity_level: low/medium/high
      - volatility_level: low/medium/high
      - range_style: sideways/trending
      - suitable_for: ["swing", "intraday"]
    """
    window = metrics.get("window") or {}
    bars = int(window.get("bars") or 0)

    price_stats = metrics.get("price") or {}
    volume_stats = metrics.get("volume") or {}
    atr_stats = (metrics.get("atr14") or {}) if isinstance(metrics.get("atr14"), dict) else {}
    extra = metrics.get("extra") or {}

    avg_price = price_stats.get("mean") or 0.0
    avg_volume = volume_stats.get("mean") or 0.0
    price_range_pct = extra.get("price_range_pct")
    volume_spike_ratio = extra.get("volume_spike_ratio")

    atr_mean = atr_stats.get("mean")
    atr_pct = None
    if atr_mean is not None and avg_price:
        try:
            atr_pct = float(atr_mean) / float(avg_price)
        except Exception:
            atr_pct = None

    # --- Likuiditas ---
    if avg_volume <= 0:
        liquidity = "unknown"
    elif avg_volume < 10_000:
        liquidity = "very_low"
    elif avg_volume < 100_000:
        liquidity = "low"
    elif avg_volume < 500_000:
        liquidity = "medium"
    else:
        liquidity = "high"

    # --- Volatilitas (pakai ATR% kalau ada) ---
    if atr_pct is None:
        volatility = "unknown"
    elif atr_pct < 0.01:
        volatility = "low"
    elif atr_pct < 0.03:
        volatility = "medium"
    else:
        volatility = "high"

    # --- Gaya pergerakan harga ---
    if price_range_pct is None:
        range_style = "unknown"
    elif price_range_pct < 0.15:
        range_style = "sideways_or_tight"
    elif price_range_pct < 0.40:
        range_style = "normal_trending"
    else:
        range_style = "high_trending"

    # --- Kelayakan mode trading ---
    suitable_for = []
    caution = False

    # Flag hati-hati
    if bars < 100 or liquidity in ("very_low", "low"):
        caution = True

    if liquidity in ("medium", "high") and bars >= 150:
        if volatility in ("low", "medium"):
            suitable_for.append("swing")
        if volatility in ("medium", "high"):
            suitable_for.append("intraday")

    if not suitable_for and not caution:
        suitable_for.append("swing")

    comment_parts = []
    comment_parts.append(f"bars={bars}")
    comment_parts.append(f"liquidity={liquidity}")
    comment_parts.append(f"volatility={volatility}")
    if price_range_pct is not None:
        comment_parts.append(f"price_range_pct≈{round(price_range_pct * 100, 1)}%")
    if volume_spike_ratio is not None:
        comment_parts.append(f"volume_spike_ratio≈{round(volume_spike_ratio, 2)}")
    if caution:
        comment_parts.append("perhatikan likuiditas / jumlah bar sebelum ambil posisi besar")

    comment = " | ".join(comment_parts)

    return {
        "symbol": symbol,
        "interval": interval,
        "liquidity_level": liquidity,
        "volatility_level": volatility,
        "range_style": range_style,
        "suitable_for": suitable_for,
        "caution": caution,
        "comment": comment,
    }


# ------------------------------------------------------------
# UPSERT ke tabel symbol_profiles
# ------------------------------------------------------------
def _upsert_symbol_profile_row(
        db: Session,
        *,
        symbol: str,
        interval: str,
        metrics_json: Dict[str, Any],
        suggested_json: Dict[str, Any],
) -> None:
    row = (
        db.execute(
            select(m.SymbolProfile).where(
                m.SymbolProfile.symbol == symbol,
                m.SymbolProfile.interval == interval,
                )
        )
        .scalars()
        .one_or_none()
    )

    if row is None:
        row = m.SymbolProfile(
            symbol=symbol,
            interval=interval,
            metrics_json=metrics_json,
            suggested_json=suggested_json,
        )
        db.add(row)
    else:
        row.metrics_json = metrics_json
        row.suggested_json = suggested_json

    db.commit()


# ------------------------------------------------------------
# ENTRY POINT: dipanggil dari /learn/bulk
# ------------------------------------------------------------
def ensure_symbol_profile(
        *,
        db: Optional[Session],
        symbol: str,
        interval: str,
        lookback_bars: int = 200,
        end_ts: Optional[datetime] = None,
        runtime: Optional[Dict[str, Any]] = None,
        incremental: Optional[Dict[str, Any]] = None,
        delta_bars_est: Optional[int] = None,
        **_ignored: Any,
) -> None:
    """
    Bangun & simpan profile simbol per (symbol, interval) ke tabel symbol_profiles.

    - Menggunakan OHLCV dari stock_prices.
    - Kalau helper dari indicator_stats tersedia → struktur metrics_json diselaraskan
      dengan indicator_stats (window, price, returns, volume, atr14, extra).
    - suggested_json berisi interpretasi: liquidity_level, volatility_level, dsb.
    - Incremental (delta-only) dikendalikan dari caller (/learn/bulk):
      biasanya hanya dipanggil jika ada delta_bars_est > 0 atau belum ada record.
    """
    owns_session = False
    if db is None:
        db = SessionLocal()
        owns_session = True

    try:
        sym = str(symbol).upper()
        iv = str(interval)

        end_ts_wib = _ensure_aware_wib(end_ts)

        # --- Load OHLCV & hitung metrics ---
        if _HAS_INDICATOR_HELPERS:
            df = _load_ohlcv_window_stats(db, sym, iv, end_ts_wib, int(lookback_bars))
            metrics = _build_metrics_stats(df)
        else:
            df = _load_ohlcv_window_fallback(db, sym, iv, end_ts_wib, int(lookback_bars))
            metrics = _build_metrics_fallback(df)

        if df.empty or metrics.get("window", {}).get("bars", 0) == 0:
            log.info("[symbol_profiles] No OHLCV data for %s %s, skip", sym, iv)
            return

        # Tambahkan meta konfigurasi ke metrics_json (untuk audit)
        meta = {
            "lookback_bars": int(lookback_bars),
            "end_ts": end_ts_wib.isoformat(),
            "interval": iv,
            "runtime": dict(runtime or {}),
            "incremental": dict(incremental or {}),
            "delta_bars_est": int(delta_bars_est) if delta_bars_est is not None else None,
        }
        metrics_json: Dict[str, Any] = dict(metrics)
        metrics_json["meta"] = meta

        # Bangun suggested_json dari metrics
        suggested_json = _classify_symbol_profile(sym, iv, metrics)

        _upsert_symbol_profile_row(
            db=db,
            symbol=sym,
            interval=iv,
            metrics_json=metrics_json,
            suggested_json=suggested_json,
        )

        log.debug(
            "[symbol_profiles] Updated profile for %s %s (bars=%s, liquidity=%s, vol=%s)",
            sym,
            iv,
            metrics_json.get("window", {}).get("bars"),
            suggested_json.get("liquidity_level"),
            suggested_json.get("volatility_level"),
        )

    finally:
        if owns_session:
            try:
                db.close()
            except Exception:
                pass
