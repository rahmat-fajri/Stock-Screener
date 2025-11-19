# backend/features/indicator_stats.py
from __future__ import annotations

import logging
from datetime import datetime, date, timedelta, timezone
from math import ceil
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

log = logging.getLogger("indicator_stats")

TZ_NAME = "Asia/Jakarta"
WIB = ZoneInfo(TZ_NAME)

# Disamakan dengan _BPD_MAP di bulk.py
_BPD_MAP = {
    "1d": 1,
    "4h": 2,
    "1h": 6,
    "60m": 6,
    "30m": 12,
    "15m": 24,
    "10m": 36,
    "5m": 72,
}


def _bars_per_day(interval: str) -> int:
    iv = (interval or "").lower()
    return _BPD_MAP.get(iv, 6 if iv in ("2h",) else (24 if iv.endswith(("m", "h")) else 1))


def _ensure_aware_wib(dt: Optional[datetime]) -> datetime:
    """
    Pastikan datetime aware & di WIB. Jika None → now WIB.
    """
    if dt is None:
        return datetime.now(WIB)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=WIB)
    return dt.astimezone(WIB)


def _load_ohlcv_window(
        db: Session,
        symbol: str,
        interval: str,
        end_ts_wib: datetime,
        lookback_bars: int,
) -> pd.DataFrame:
    """
    Load OHLCV dari stock_prices untuk suatu window berdasarkan lookback_bars.
    Window dihitung kira-kira (bars_per_day + margin) hari ke belakang dari end_ts_wib.
    """
    bpd = _bars_per_day(interval)
    # margin 25% + 2 hari buffer (selaras dengan bulk)
    days_needed = int(ceil(lookback_bars / max(1, bpd) * 1.25)) + 2

    end_date: date = end_ts_wib.date()
    start_date: date = end_date - timedelta(days=days_needed)

    start_ts_wib = datetime(start_date.year, start_date.month, start_date.day, 0, 0, 0, 0, tzinfo=WIB)
    # end_ts_wib sudah di-WIB dan biasanya akhir hari dari bulk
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
    df = df[["open", "high", "low", "close", "volume"]].dropna(how="any")
    return df


def _safe_stats(series: pd.Series) -> Dict[str, Any]:
    """
    Statistik ringkas untuk 1D series (bisa kosong).
    """
    if series is None or series.empty:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "p25": None,
            "p50": None,
            "p75": None,
        }

    s = series.astype(float)
    return {
        "count": int(s.shape[0]),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=0)) if s.shape[0] > 1 else 0.0,
        "min": float(s.min()),
        "max": float(s.max()),
        "p25": float(s.quantile(0.25)),
        "p50": float(s.quantile(0.50)),
        "p75": float(s.quantile(0.75)),
    }


def _compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """
    ATR sederhana (RMA approx) dari high/low/close.
    """
    if df.empty or len(df) < 2:
        return pd.Series([], dtype=float)

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    prev_close = close.shift(1)
    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # EMA sebagai pendekatan ATR
    atr = tr.ewm(alpha=1.0 / float(length), adjust=False).mean()
    return atr


def _build_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Menghitung metrics_json untuk 1 pair (symbol, interval) dari df OHLCV.
    """
    if df.empty:
        return {
            "window": {
                "bars": 0,
                "start_ts": None,
                "end_ts": None,
                "span_days": 0,
            },
            "price": _safe_stats(pd.Series(dtype=float)),
            "returns": _safe_stats(pd.Series(dtype=float)),
            "volume": _safe_stats(pd.Series(dtype=float)),
            "atr14": _safe_stats(pd.Series(dtype=float)),
        }

    df = df.sort_index()
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    # window info
    start_ts = df.index[0]
    end_ts = df.index[-1]
    span_days = max(1, (end_ts.date() - start_ts.date()).days or 1)

    # log-returns atau pct-change sederhana
    returns = close.pct_change().dropna()

    # ATR-14
    atr14 = _compute_atr(df, length=14)

    metrics = {
        "window": {
            "bars": int(df.shape[0]),
            "start_ts": start_ts.isoformat(),
            "end_ts": end_ts.isoformat(),
            "span_days": int(span_days),
        },
        "price": _safe_stats(close),
        "returns": _safe_stats(returns),
        "volume": _safe_stats(volume),
        "atr14": _safe_stats(atr14),
    }

    # tambahan rasio yang sering kepakai untuk profiling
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

    metrics["extra"] = {
        "price_range_pct": price_range_pct,
        "volume_spike_ratio": volume_spike_ratio,
    }

    return metrics


def _upsert_indicator_stats_row(
        db: Session,
        *,
        symbol: str,
        interval: str,
        indicator: str,
        params_json: Dict[str, Any],
        metrics_json: Dict[str, Any],
) -> None:
    """
    UPSERT sederhana ke tabel indicator_stats untuk 1 baris (symbol, interval, indicator).
    """
    row = (
        db.execute(
            select(m.IndicatorStat).where(
                m.IndicatorStat.symbol == symbol,
                m.IndicatorStat.interval == interval,
                m.IndicatorStat.indicator == indicator,
                )
        )
        .scalars()
        .one_or_none()
    )

    if row is None:
        row = m.IndicatorStat(
            symbol=symbol,
            interval=interval,
            indicator=indicator,
            params_json=params_json,
            metrics_json=metrics_json,
        )
        db.add(row)
    else:
        row.params_json = params_json
        row.metrics_json = metrics_json

    db.commit()


def ensure_indicator_stats(
        *,
        db: Optional[Session],
        symbol: str,
        interval: str,
        lookback_bars: int = 200,
        end_ts: Optional[datetime] = None,
        runtime: Optional[Dict[str, Any]] = None,
        incremental: Optional[Dict[str, Any]] = None,
        feature_last_before: Optional[datetime] = None,
        feature_last_after: Optional[datetime] = None,
        delta_bars_est: Optional[int] = None,
) -> None:
    """
    Hitung & simpan statistik indikator ringkas ke tabel indicator_stats.

    Catatan desain:
    - Dijalankan per (symbol, interval) dari /learn/bulk (Stage B).
    - Menggunakan data OHLCV dari stock_prices (bukan langsung dari feature_cache),
      jadi aman jika struktur feature_cache berubah.
    - Incremental di sini bersifat "pair-level": setiap dipanggil, satu row 'SUMMARY'
      untuk pair tsb di-refresh. Ini murah dibanding build feature_cache.

    Parameter:
    - db: Session yang sudah ada (dari bulk) → kalau None, akan buka SessionLocal baru.
    - symbol, interval: pair target.
    - lookback_bars: kira-kira berapa bar ke belakang yang dipakai untuk profiling.
    - end_ts: batas akhir window (WIB-aware). Jika None → now WIB.
    - runtime, incremental, feature_last_* , delta_bars_est:
        disediakan untuk fleksibilitas / masa depan, sebagian dipakai ke params_json untuk audit.
    """
    owns_session = False
    if db is None:
        db = SessionLocal()
        owns_session = True

    try:
        sym = str(symbol).upper()
        iv = str(interval)

        end_ts_wib = _ensure_aware_wib(end_ts)

        # Load OHLCV window
        df = _load_ohlcv_window(
            db=db,
            symbol=sym,
            interval=iv,
            end_ts_wib=end_ts_wib,
            lookback_bars=int(lookback_bars),
        )

        if df.empty:
            log.info("[indicator_stats] No OHLCV data for %s %s, skip", sym, iv)
            return

        metrics_json = _build_metrics(df)

        # Simpan beberapa info konfigurasi ke params_json (untuk audit)
        params_json: Dict[str, Any] = {
            "lookback_bars": int(lookback_bars),
            "end_ts": end_ts_wib.isoformat(),
            "interval": iv,
            "runtime": dict(runtime or {}),
            "incremental": dict(incremental or {}),
            "feature_last_before": feature_last_before.isoformat() if feature_last_before else None,
            "feature_last_after": feature_last_after.isoformat() if feature_last_after else None,
            "delta_bars_est": int(delta_bars_est) if delta_bars_est is not None else None,
        }

        # Simpan dalam satu row SUMMARY per pair
        indicator_name = "SUMMARY"

        _upsert_indicator_stats_row(
            db=db,
            symbol=sym,
            interval=iv,
            indicator=indicator_name,
            params_json=params_json,
            metrics_json=metrics_json,
        )

        log.debug(
            "[indicator_stats] Updated SUMMARY for %s %s (bars=%s)",
            sym,
            iv,
            metrics_json.get("window", {}).get("bars"),
        )

    finally:
        if owns_session:
            try:
                db.close()
            except Exception:
                pass
