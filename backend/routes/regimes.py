# backend/routes/regimes.py
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select, desc
from sqlalchemy.orm import Session
from zoneinfo import ZoneInfo

# --------------------------------------------------------------------------------------
# DB session & models
# --------------------------------------------------------------------------------------
try:
    from backend.db.session import get_db
    from backend.db import models as m
except Exception as e:  # pragma: no cover
    raise RuntimeError("backend.db.session/models is required by /regimes routes") from e

# Engine (optional; dipakai saat allow_fetch=True untuk ensure cache)
try:
    from backend.screener.engine import load_prices_df as _engine_load_prices_df  # type: ignore
    _HAS_ENGINE = True
except Exception:
    _engine_load_prices_df = None  # type: ignore
    _HAS_ENGINE = False

router = APIRouter(prefix="/api/v1", tags=["regimes"])

# ======================================================================================
#                              Timezone & time helpers
# ======================================================================================

EX_TZ_NAME = os.getenv("EXCHANGE_TZ", "Asia/Jakarta")
EX_TZ = ZoneInfo(EX_TZ_NAME)  # WIB default

def _now_wib_aware() -> datetime:
    return datetime.now(EX_TZ)

def _wib_day_bounds(d: date) -> Tuple[datetime, datetime]:
    """Awal-akhir hari 'd' dalam WIB (aware Asia/Jakarta)."""
    start_wib = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=EX_TZ)
    end_wib = datetime(d.year, d.month, d.day, 23, 59, 59, 999000, tzinfo=EX_TZ)
    return start_wib, end_wib

def _wib_bounds_to_utc_naive(start_wib: datetime, end_wib: datetime) -> Tuple[datetime, datetime]:
    """Konversi batas WIB → UTC (naive) khusus untuk query DB."""
    s_utc_naive = start_wib.astimezone(timezone.utc).replace(tzinfo=None)
    e_utc_naive = end_wib.astimezone(timezone.utc).replace(tzinfo=None)
    return s_utc_naive, e_utc_naive

def _date_range_to_bounds_for_db(start: date, end: date) -> Tuple[datetime, datetime]:
    """Ambil batas WIB untuk [start..end], kembalikan dalam UTC-naive untuk query DB."""
    s_wib, _ = _wib_day_bounds(start)
    _, e_wib = _wib_day_bounds(end)
    return _wib_bounds_to_utc_naive(s_wib, e_wib)

def _aware_to_wib(dt_any: datetime) -> datetime:
    """Pastikan datetime aware Asia/Jakarta."""
    if dt_any.tzinfo is None:
        # asumsikan naive merepresentasikan WIB (fallback ketat)
        return dt_any.replace(tzinfo=EX_TZ)
    return dt_any.astimezone(EX_TZ)

# ======================================================================================
#                                Indicators (vectorized)
# ======================================================================================

def _ema(x: np.ndarray, length: int) -> np.ndarray:
    length = max(1, int(length))
    alpha = 2.0 / (length + 1.0)
    out = np.empty_like(x, dtype=np.float64)
    if x.size == 0:
        return np.array([], dtype=np.float64)
    out[0] = x[0]
    for i in range(1, x.size):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out

def _true_range(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    a = h - l
    b = np.abs(h - prev_c)
    c2 = np.abs(l - prev_c)
    return np.maximum(np.maximum(a, b), c2)

def _atr_wilder(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int = 14) -> np.ndarray:
    tr = _true_range(h, l, c)
    out = np.empty_like(tr, dtype=np.float64)
    out[0] = tr[0]
    length = max(1, int(length))
    for i in range(1, tr.size):
        out[i] = (out[i - 1] * (length - 1) + tr[i]) / length
    return out

def _adx(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int = 14) -> np.ndarray:
    length = max(1, int(length))
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = _true_range(h, l, c)
    atr = _atr_wilder(h, l, c, length)
    plus_di = 100.0 * _ema(plus_dm, length) / np.where(atr == 0, np.nan, atr)
    minus_di = 100.0 * _ema(minus_dm, length) / np.where(atr == 0, np.nan, atr)
    dx = 100.0 * np.abs(plus_di - minus_di) / np.where((plus_di + minus_di) == 0, np.nan, plus_di + minus_di)
    out = _ema(np.nan_to_num(dx, nan=0.0), length)
    return np.nan_to_num(out, nan=0.0)

def _atr_pct(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int = 14) -> np.ndarray:
    atr = _atr_wilder(h, l, c, length)
    atrp = np.where(c == 0, 0.0, (atr / np.abs(c)) * 100.0)
    return np.nan_to_num(atrp, nan=0.0, posinf=0.0, neginf=0.0)

# ======================================================================================
#                                   Body models
# ======================================================================================

class Thresholds(BaseModel):
    atr_q_hi: float = Field(default=0.80, ge=0.5, le=0.99)
    atr_q_lo: float = Field(default=0.20, ge=0.1, le=0.98)
    atr_quantile_window_bars: Optional[int] = Field(default=None, ge=20)
    adx_hi: float = Field(default=25.0, ge=5.0, le=80.0)
    adx_lo: float = Field(default=15.0, ge=5.0, le=80.0)

class DetectBody(BaseModel):
    symbols: List[str]
    intervals: List[str] = Field(default_factory=lambda: ["1d"])
    start: Optional[date] = None
    end: Optional[date] = None

    # indikator
    atr_len: int = Field(default=14, ge=3, le=200)
    adx_len: int = Field(default=14, ge=3, le=200)

    # label thresholds
    thresholds: Thresholds = Field(default_factory=Thresholds)

    # minimum panjang segmen agar tidak “noise”
    min_segment_bars: int = Field(default=3, ge=1, le=200)

    # hysteresis eksplisit (konfirmasi bar sebelum pindah rezim)
    confirm_bars: int = Field(default=2, ge=1, le=10)

    # preset untuk penyetelan cepat
    preset: Optional[Literal["strict", "relaxed"]] = None

    # parameter tambahan sesuai SoT
    window: Optional[int] = Field(default=None, ge=20, description="Rolling bars untuk kuantil ATR% (opsional).")
    return_segments_limit: int = Field(default=50, ge=1, le=500)

    # UX fetch opsional (DB-first tetap default)
    allow_fetch: bool = Field(default=False)

    # simpan current regime ke tabel current (default True untuk kompatibel)
    save_current: bool = Field(default=True)

    # jika True, saat tidak ada bar baru relatif ke segmen DB terakhir → skip cepat
    skip_if_no_new_bars: bool = Field(default=True)

    @model_validator(mode="after")
    def _normalize_dates(self) -> "DetectBody":
        if self.end is None:
            self.end = datetime.now(EX_TZ).date()
        if self.start is None:
            # fallback default window by interval
            if any(iv.endswith("d") for iv in self.intervals):
                self.start = self.end - timedelta(days=400)
            else:
                self.start = self.end - timedelta(days=120)
        # map window -> thresholds.atr_quantile_window_bars
        if self.window and (self.window >= 20):
            self.thresholds.atr_quantile_window_bars = self.window

        # preset strict/relaxed
        if self.preset == "strict":
            self.min_segment_bars = max(self.min_segment_bars, 20)
            self.confirm_bars = max(self.confirm_bars, 3)
        elif self.preset == "relaxed":
            self.min_segment_bars = min(self.min_segment_bars, 8)
            self.confirm_bars = 1

        return self

# ======================================================================================
#                               Load prices (DB-first)
# ======================================================================================

def _load_prices_df_dbfirst(db: Session, symbol: str, interval: str, start: date, end: date) -> pd.DataFrame:
    lo_utc_naive, hi_utc_naive = _date_range_to_bounds_for_db(start, end)
    q = (
        select(m.StockPrice)
        .where(m.StockPrice.symbol == symbol)
        .where(m.StockPrice.interval == interval)
        .where(m.StockPrice.ts >= lo_utc_naive)
        .where(m.StockPrice.ts <= hi_utc_naive)
        .order_by(m.StockPrice.ts.asc())
    )
    rows = db.execute(q).scalars().all()
    if not rows:
        raise HTTPException(
            status_code=400,
            detail=f"No DB prices for {symbol} {interval} {start}→{end} (tz={EX_TZ_NAME}). Prefetch with /prices/bulk_fetch or set allow_fetch=true."
        )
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

    # Jadikan index AWARE Asia/Jakarta untuk seluruh operasi & output
    # (asumsi kolom ts di DB bertipe timestamptz/aware)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(EX_TZ)
    df = df.dropna(how="any")
    return df

def _estimate_needed_bars(atr_len: int, adx_len: int, min_seg: int, confirm: int) -> int:
    base_need = max(50, min_seg * 2 + confirm * 2 + 30)
    return max(base_need, atr_len * 3, adx_len * 3)

def _clamp_df_wib(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    s_wib, e_wib = _wib_day_bounds(start)[0], _wib_day_bounds(end)[1]
    return df[(df.index >= s_wib) & (df.index <= e_wib)]

def _load_prices_maybe_fetch(
        db: Session,
        symbol: str,
        interval: str,
        start: date,
        end: date,
        needed_bars: int,
        allow_fetch: bool,
) -> pd.DataFrame:
    """
    DB-first strict; jika allow_fetch=True & data kurang, gunakan engine.load_prices_df
    untuk ensure cache lalu coba lagi (atau langsung pakai hasil engine).
    """
    # 1) DB-first
    try:
        df = _load_prices_df_dbfirst(db, symbol, interval, start, end)
    except HTTPException:
        if not allow_fetch:
            raise
        df = pd.DataFrame()  # fallthrough untuk fetch

    # 2) Jika allow_fetch dan data kurang → panggil engine
    if allow_fetch and (df is None or df.empty or len(df) < needed_bars):
        if not _HAS_ENGINE or _engine_load_prices_df is None:
            return df if df is not None else pd.DataFrame()
        lookback_bars = int(needed_bars + int(0.2 * needed_bars))
        try:
            _engine_load_prices_df(db, symbol, interval, end_date=end.isoformat(), lookback_bars=lookback_bars)  # type: ignore
        except Exception:
            pass
        # Coba ulang DB-read agar konsisten
        try:
            df2 = _load_prices_df_dbfirst(db, symbol, interval, start, end)
            df = df2
        except Exception:
            pass

    # Clamp ulang menggunakan WIB bounds (untuk kasus engine mengembalikan rentang lebih panjang)
    if df is not None and not df.empty:
        df = _clamp_df_wib(df, start, end)
    return df if df is not None else pd.DataFrame()

# ======================================================================================
#                             Labeling with Hysteresis
# ======================================================================================

Label = Literal["RANGE", "VOLATILE", "TREND"]

@dataclass
class Segment:
    label: Label
    start_idx: int
    end_idx: int
    bars: int
    atr_avg: float
    adx_avg: float

def _compute_thresholds(atr_pct: np.ndarray, thr: Thresholds) -> Tuple[float, float, float, float]:
    if thr.atr_quantile_window_bars and thr.atr_quantile_window_bars >= 20 and atr_pct.size >= thr.atr_quantile_window_bars:
        w = thr.atr_quantile_window_bars
        q_hi_series = pd.Series(atr_pct).rolling(w, min_periods=max(20, w//2)).quantile(thr.atr_q_hi).to_numpy()
        q_lo_series = pd.Series(atr_pct).rolling(w, min_periods=max(20, w//2)).quantile(thr.atr_q_lo).to_numpy()  # noqa
        atr_hi = float(np.nanmedian(q_hi_series[-w:]))
        atr_lo = float(np.nanmedian(q_lo_series[-w:]))
    else:
        mask = ~np.isnan(atr_pct)
        if not np.any(mask):
            atr_hi = atr_lo = 0.0
        else:
            atr_hi = float(np.quantile(atr_pct[mask], thr.atr_q_hi))
            atr_lo = float(np.quantile(atr_pct[mask], thr.atr_q_lo))
    adx_hi = float(thr.adx_hi)
    adx_lo = float(thr.adx_lo)
    return atr_hi, atr_lo, adx_hi, adx_lo

def _label_series_hysteresis(atr_pct: np.ndarray, adx: np.ndarray, thr: Thresholds, confirm_bars: int) -> np.ndarray:
    """
    Hysteresis eksplisit: gunakan ambang hi/lo + butuh 'confirm_bars' bar berturut-turut
    sebelum pindah rezim. Prioritas TREND bila ADX kuat.
    """
    atr_hi, atr_lo, adx_hi, adx_lo = _compute_thresholds(atr_pct, thr)
    n = atr_pct.size
    out = np.zeros(n, dtype=np.int8)  # 0 RANGE, 1 VOLATILE, 2 TREND
    prev = 0
    streak = 0

    def _want_label(i: int, cur: int) -> int:
        # Kandidat label untuk bar ke-i tanpa konfirmasi
        if cur != 2 and adx[i] >= adx_hi:
            return 2
        if cur == 2 and adx[i] >= adx_lo:
            return 2
        # volatile
        if cur != 1 and atr_pct[i] >= atr_hi:
            return 1
        if cur == 1 and atr_pct[i] >= atr_lo:
            return 1
        return 0

    for i in range(n):
        want = _want_label(i, prev)
        if want != prev:
            streak += 1
            if streak >= max(1, int(confirm_bars)):
                prev = want
                streak = 0
        else:
            streak = 0
        out[i] = prev

    return out  # int8 labels

def _rle_segments(labels: np.ndarray, atr_pct: np.ndarray, adx: np.ndarray) -> List[Segment]:
    segs: List[Segment] = []
    if labels.size == 0:
        return segs
    cur = int(labels[0]); start = 0
    for i in range(1, labels.size):
        if int(labels[i]) != cur:
            end = i - 1
            bars = end - start + 1
            atr_avg = float(np.nanmean(atr_pct[start:end+1])) if bars > 0 else 0.0
            adx_avg = float(np.nanmean(adx[start:end+1])) if bars > 0 else 0.0
            segs.append(Segment(label={0:"RANGE",1:"VOLATILE",2:"TREND"}[cur],
                                start_idx=start, end_idx=end, bars=bars,
                                atr_avg=atr_avg, adx_avg=adx_avg))
            cur = int(labels[i]); start = i
    # tail
    end = labels.size - 1
    bars = end - start + 1
    atr_avg = float(np.nanmean(atr_pct[start:end+1])) if bars > 0 else 0.0
    adx_avg = float(np.nanmean(adx[start:end+1])) if bars > 0 else 0.0
    segs.append(Segment(label={0:"RANGE",1:"VOLATILE",2:"TREND"}[cur],
                        start_idx=start, end_idx=end, bars=bars,
                        atr_avg=atr_avg, adx_avg=adx_avg))
    return segs

def _merge_short_segments(segs: List[Segment], min_bars: int, atrp: np.ndarray, adx: np.ndarray) -> List[Segment]:
    """
    Merge heuristik:
      - Segmen dengan bars < min_bars → gabung ke tetangga dengan ADX rata-rata lebih tinggi.
      - Jika ADX setara, pilih tetangga dengan ATR% rata-rata lebih rendah.
    Ulangi sampai tidak ada segmen pendek tersisa atau tinggal 1 segmen.
    """
    if not segs:
        return []
    segs = segs[:]
    changed = True
    while changed:
        changed = False
        if len(segs) <= 1:
            break
        for i, s in enumerate(list(segs)):
            if s.bars >= min_bars:
                continue
            left = segs[i-1] if i-1 >= 0 else None
            right = segs[i+1] if i+1 < len(segs) else None
            if left is None and right is None:
                continue

            def _score(seg: Optional[Segment]) -> Tuple[float, float]:
                if seg is None:
                    return (-1.0, 999.0)
                sl = slice(seg.start_idx, seg.end_idx + 1)
                return (float(np.nanmean(adx[sl])), -float(np.nanmean(atrp[sl])))

            # pilih sisi merger
            if _score(left) >= _score(right):
                # gabung ke kiri
                L = left
                new = Segment(
                    label=L.label,
                    start_idx=L.start_idx,
                    end_idx=s.end_idx,
                    bars=(s.end_idx - L.start_idx + 1),
                    atr_avg=float(np.nanmean(atrp[L.start_idx:s.end_idx+1])),
                    adx_avg=float(np.nanmean(adx[L.start_idx:s.end_idx+1])),
                )
                segs[i-1:i+1] = [new]
            else:
                R = right
                new = Segment(
                    label=R.label,
                    start_idx=s.start_idx,
                    end_idx=R.end_idx,
                    bars=(R.end_idx - s.start_idx + 1),
                    atr_avg=float(np.nanmean(atrp[s.start_idx:R.end_idx+1])),
                    adx_avg=float(np.nanmean(adx[s.start_idx:R.end_idx+1])),
                )
                segs[i:i+2] = [new]
            changed = True
            break
    return segs

# ======================================================================================
#                               DB persistence helpers
# ======================================================================================

def _upsert_current_label(db: Session, symbol: str, interval: str, label: str, atr_last: float, adx_last: float) -> None:
    """Snapshot terkini ke symbol_regimes_current (metrics_json)."""
    try:
        row = db.execute(
            select(m.SymbolRegimeCurrent)
            .where(m.SymbolRegimeCurrent.symbol == symbol)
            .where(m.SymbolRegimeCurrent.interval == interval)
        ).scalar_one_or_none()
        metrics_json = {"atr_pct": float(atr_last), "adx": float(adx_last)}
        if row is None:
            row = m.SymbolRegimeCurrent(symbol=symbol, interval=interval, label=label, metrics_json=metrics_json)
            db.add(row)
        else:
            row.label = label
            row.metrics_json = metrics_json
        db.commit()
    except Exception:
        db.rollback()

def _last_db_segment(db: Session, symbol: str, interval: str):
    return db.execute(
        select(m.SymbolRegime)
        .where(m.SymbolRegime.symbol == symbol)
        .where(m.SymbolRegime.interval == interval)
        .order_by(desc(m.SymbolRegime.ts_end))
        .limit(1)
    ).scalar_one_or_none()

def _find_bounds_idx(idx: pd.DatetimeIndex, start_ts: datetime, end_ts: datetime) -> Tuple[int, int]:
    """
    Map dua timestamp aware (WIB) ke indeks [a0..a1] pada idx (DatetimeIndex aware WIB).
    Toleran bila timestamp tepat tidak ada (gunakan backfill/pad).
    """
    start_ts = _aware_to_wib(start_ts)
    end_ts = _aware_to_wib(end_ts)
    try:
        a0 = int(idx.get_loc(start_ts))
    except KeyError:
        a0 = int(idx.get_indexer([start_ts], method="backfill")[0])
        if a0 == -1:
            a0 = 0
    try:
        a1 = int(idx.get_loc(end_ts))
    except KeyError:
        a1 = int(idx.get_indexer([end_ts], method="pad")[0])
        if a1 == -1:
            a1 = len(idx) - 1
    a0 = max(0, min(a0, len(idx) - 1))
    a1 = max(0, min(a1, len(idx) - 1))
    if a1 < a0:
        a0, a1 = a1, a0
    return a0, a1

def _persist_segments(
        db: Session,
        symbol: str,
        interval: str,
        idx: pd.DatetimeIndex,  # AWARE WIB
        atrp: np.ndarray,
        adx: np.ndarray,
        segs: List[Segment],
) -> Tuple[int, int]:
    """Insert/extend ke symbol_regimes. Return (inserts, extends)."""
    inserts = 0
    extends = 0
    if not segs:
        return inserts, extends

    last_row = _last_db_segment(db, symbol, interval)

    def _metrics_for(a0: int, a1: int) -> Dict[str, float]:
        sl = slice(a0, a1 + 1)
        return {
            "atr_avg": float(np.nanmean(atrp[sl])) if a1 >= a0 else 0.0,
            "adx_avg": float(np.nanmean(adx[sl])) if a1 >= a0 else 0.0,
            "bars": int((a1 - a0 + 1) if a1 >= a0 else 0),
        }

    try:
        seg_iter = iter(segs)
        first = next(seg_iter)

        # Try extend last row if label matches and overlaps/contiguous
        did_first = False
        if last_row is not None and (last_row.label == first.label):
            last_end_wib = _aware_to_wib(last_row.ts_end)
            first_start_wib = idx[first.start_idx]
            if first_start_wib <= last_end_wib:
                new_end_wib = max(last_end_wib, idx[first.end_idx])
                last_start_wib = _aware_to_wib(last_row.ts_start)
                a0, a1 = _find_bounds_idx(idx, last_start_wib, new_end_wib)
                mets = _metrics_for(a0, a1)
                # Simpan sebagai WIB AWARE
                last_row.ts_end = new_end_wib
                last_row.metrics_json = mets
                db.add(last_row)
                db.commit()
                extends += 1
                did_first = True

        if not did_first:
            # insert first segment
            s0 = first.start_idx; s1 = first.end_idx
            row = m.SymbolRegime(
                symbol=symbol,
                interval=interval,
                ts_start=idx[s0],  # AWARE WIB
                ts_end=idx[s1],    # AWARE WIB
                label=first.label,
                metrics_json=_metrics_for(s0, s1),
            )
            db.add(row)
            db.commit()
            inserts += 1

        # insert remaining segments
        for s in seg_iter:
            s0 = s.start_idx; s1 = s.end_idx
            row = m.SymbolRegime(
                symbol=symbol,
                interval=interval,
                ts_start=idx[s0],  # AWARE WIB
                ts_end=idx[s1],    # AWARE WIB
                label=s.label,
                metrics_json=_metrics_for(s0, s1),
            )
            db.add(row)
            inserts += 1
        db.commit()
    except Exception:
        db.rollback()
    return inserts, extends

# ======================================================================================
#                                        API
# ======================================================================================

@router.post("/regimes/detect")
def post_regimes_detect(body: DetectBody, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Labeling regime (WIB-first):
    - Query DB memakai batas hari WIB (dikoversi ke UTC untuk filter), namun index & output disajikan dalam WIB (aware).
    - Jika allow_fetch=true → boleh memanggil engine.ensure_cache untuk mengisi data minimal.
    - Incremental skip (opsional): bila tidak ada bar baru vs segmen DB terakhir → skip cepat.
    - Hysteresis eksplisit via confirm_bars + ambang hi/lo,
    - RLE segments + merge heuristik untuk smoothing,
    - Persist segments & current snapshot, DISIMPAN dalam WIB (aware Asia/Jakarta).
    - Graceful skip simbol/interval dengan data tidak cukup (tidak gagal total).
    """
    t0 = time.perf_counter()
    total_inserts = 0
    total_extends = 0
    items: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    global_by_label_count: Dict[str, int] = {"RANGE": 0, "VOLATILE": 0, "TREND": 0}

    # cache ringan per-request untuk ATR%/ADX
    feat_cache: Dict[Tuple[str, str, Optional[date], int, int], Dict[str, np.ndarray]] = {}

    # kebutuhan minimal bars untuk diagnostik & prefetch
    min_needed_bars = _estimate_needed_bars(
        body.atr_len, body.adx_len, int(body.min_segment_bars), int(body.confirm_bars)
    )

    for sym in body.symbols:
        for iv in body.intervals:
            # === Load harga (DB-first; izinkan fetch bila diminta)
            try:
                df = _load_prices_maybe_fetch(
                    db=db,
                    symbol=sym,
                    interval=iv,
                    start=body.start,
                    end=body.end,
                    needed_bars=min_needed_bars,
                    allow_fetch=bool(body.allow_fetch),
                )
            except HTTPException:
                skipped.append({
                    "symbol": sym,
                    "interval": iv,
                    "available_bars": 0,
                    "needed_bars": int(min_needed_bars),
                    "reason": "no_prices",
                    "hint": "Prefetch with /prices/bulk_fetch or set allow_fetch=true",
                })
                continue
            except Exception as e:
                skipped.append({
                    "symbol": sym,
                    "interval": iv,
                    "available_bars": 0,
                    "needed_bars": int(min_needed_bars),
                    "reason": f"load_error: {type(e).__name__}",
                })
                continue

            if df is None or df.empty:
                skipped.append({
                    "symbol": sym,
                    "interval": iv,
                    "available_bars": 0,
                    "needed_bars": int(min_needed_bars),
                    "reason": "no_prices",
                    "hint": "Prefetch with /prices/bulk_fetch or set allow_fetch=true",
                })
                continue

            M = len(df)

            # === Incremental guard: tidak ada bar baru vs segmen DB terakhir → skip cepat (WIB-aware)
            if body.skip_if_no_new_bars:
                last_row = _last_db_segment(db, sym, iv)
                if last_row is not None:
                    last_end_wib = _aware_to_wib(last_row.ts_end)
                    if M > 0 and df.index[-1] <= last_end_wib:
                        skipped.append({
                            "symbol": sym,
                            "interval": iv,
                            "available_bars": int(M),
                            "needed_bars": int(min_needed_bars),
                            "reason": "no_new_bars",
                            "last_db_ts_end_wib": last_end_wib.isoformat(),
                            "df_last_ts_wib": df.index[-1].isoformat(),
                        })
                        continue

            if M < min_needed_bars:
                skipped.append({
                    "symbol": sym,
                    "interval": iv,
                    "start_used_wib": df.index[0].date().isoformat() if M else str(body.start),
                    "end_used_wib": df.index[-1].date().isoformat() if M else str(body.end),
                    "needed_bars": int(min_needed_bars),
                    "available_bars": int(M),
                    "reason": "insufficient_bars",
                    "hint": "Use /prices/bulk_fetch for more history or lower min_segment_bars",
                })
                continue

            h = df["high"].to_numpy(np.float64, copy=False)
            l = df["low"].to_numpy(np.float64, copy=False)
            c = df["close"].to_numpy(np.float64, copy=False)

            key = (sym, iv, body.end, int(body.atr_len), int(body.adx_len))
            if key in feat_cache:
                feats = feat_cache[key]
                atrp = feats["atrp"]
                adx = feats["adx"]
            else:
                atrp = _atr_pct(h, l, c, body.atr_len)
                adx = _adx(h, l, c, body.adx_len)
                feat_cache[key] = {"atrp": atrp, "adx": adx}

            labels_i8 = _label_series_hysteresis(atrp, adx, body.thresholds, confirm_bars=int(body.confirm_bars))
            segs_raw = _rle_segments(labels_i8, atrp, adx)
            segs = _merge_short_segments(segs_raw, min_bars=int(body.min_segment_bars), atrp=atrp, adx=adx)

            # persist current snapshot (default True)
            last_label = {0:"RANGE",1:"VOLATILE",2:"TREND"}[int(labels_i8[-1])]
            if body.save_current:
                _upsert_current_label(db, sym, iv, last_label, float(atrp[-1]), float(adx[-1]))

            # persist segments (append/extend) — simpan sebagai WIB aware
            ins, ext = _persist_segments(db, sym, iv, df.index, atrp, adx, segs)
            total_inserts += ins
            total_extends += ext

            # thresholds efektif (untuk UI)
            atr_hi, atr_lo, adx_hi, adx_lo = _compute_thresholds(atrp, body.thresholds)

            # limit segments for response (newest first) - gunakan hasil merge
            seg_dicts: List[Dict[str, Any]] = []
            for s in segs[::-1][: int(body.return_segments_limit)]:
                seg_dicts.append({
                    "label": s.label,
                    "ts_start": df.index[s.start_idx].isoformat(),  # WIB aware
                    "ts_end": df.index[s.end_idx].isoformat(),      # WIB aware
                    "metrics": {"atr_avg": s.atr_avg, "adx_avg": s.adx_avg, "bars": s.bars},
                })
                global_by_label_count[s.label] = global_by_label_count.get(s.label, 0) + 1

            items.append({
                "symbol": sym,
                "interval": iv,
                "effective_start": df.index[0].isoformat(),  # WIB aware
                "effective_end": df.index[-1].isoformat(),   # WIB aware
                "current": {"label": last_label, "metrics": {"atr_pct": float(atrp[-1]), "adx": float(adx[-1])}},
                "thresholds": {"atr_hi": atr_hi, "atr_lo": atr_lo, "adx_hi": adx_hi, "adx_lo": adx_lo},
                "preset": body.preset,
                "min_segment_bars": int(body.min_segment_bars),
                "confirm_bars": int(body.confirm_bars),
                "diagnostics": {
                    "available_bars": int(M),
                    "needed_bars": int(min_needed_bars),
                    "start_used_wib": df.index[0].date().isoformat(),
                    "end_used_wib": df.index[-1].date().isoformat(),
                    "tz": EX_TZ_NAME,
                },
                "segments": seg_dicts,
            })

    elapsed = time.perf_counter() - t0
    return {
        "ok": True,
        "partial_ok": bool(skipped),
        "updated": {"inserts": total_inserts, "extends": total_extends},
        "items": items,
        "skipped": skipped,
        # untuk kompatibilitas UI lama:
        "global_by_label_count": global_by_label_count,
        "by_label": global_by_label_count,
        "elapsed_s": elapsed,
        "tz": EX_TZ_NAME,
    }

@router.get("/regimes/health")
def get_regimes_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "module": "regimes",
        "time_wib": _now_wib_aware().isoformat(timespec="seconds"),
        "tz": EX_TZ_NAME,
        "notes": "WIB-first ADX/ATR% hysteresis with RLE+merge. DB filter by UTC-converted WIB bounds; timestamps stored & returned as WIB-aware.",
    }
