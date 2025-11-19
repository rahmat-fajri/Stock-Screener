# backend/routes/bulk.py
from __future__ import annotations

import logging
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from math import ceil
from typing import Any, Dict, List, Optional, Tuple, Iterable

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

# ==== DB ====
from backend.db.session import get_db
from backend.db.session import SessionLocal  # ← untuk session per-thread
from backend.db import models as m

# ==== Fetcher (PRESISI) ====
# Mengembalikan DataFrame OHLCV (index Datetime; bisa naive-UTC atau tz-aware) TANPA menulis DB
from backend.fetcher.yf_client import fetch_prices_df, log_price_gap  # <-- helper log
from backend.fetcher.resample import (
    is_derived_interval,
    derive_source_interval,
    resample_ohlcv_to,
)

# ==== Feature Cache (optional import; graceful fallback) ====
try:
    # Sesuaikan path ini dengan modulmu jika berbeda
    from backend.features.ensure_cache import ensure_feature_cache  # type: ignore
except Exception:  # pragma: no cover
    ensure_feature_cache = None  # type: ignore

# ==== Indicator stats & symbol profiles (optional; modularised) ====
try:
    from backend.features.indicator_stats import ensure_indicator_stats  # type: ignore
except Exception:  # pragma: no cover
    ensure_indicator_stats = None  # type: ignore

try:
    from backend.features.symbol_profiles import ensure_symbol_profile  # type: ignore
except Exception:  # pragma: no cover
    ensure_symbol_profile = None  # type: ignore

router = APIRouter(prefix="/api/v1", tags=["bulk"])
log = logging.getLogger("bulk")

# ==== TZ (WIB) ====
from zoneinfo import ZoneInfo

TZ_NAME = os.getenv("EXCHANGE_TZ", "Asia/Jakarta")
WIB = ZoneInfo(TZ_NAME)

# ==== Parallel controls (server-side only) ====
_CPU = max(1, os.cpu_count() or 1)
_DEFAULT_WORKERS = int(os.getenv("BULK_MAX_WORKERS", str(min(8, 2 * _CPU))))
_YF_CONC = int(os.getenv("BULK_YF_CONCURRENCY", str(_DEFAULT_WORKERS)))
_YF_SEM = threading.BoundedSemaphore(_YF_CONC)

# Lock map per (symbol, interval) untuk hindari overlap insert / ensure
_LOCKS: Dict[Tuple[str, str], threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()

# Cache ringan simbol dari Excel agar perubahan file otomatis terdeteksi (pakai mtime+size)
_SYMBOLS_CACHE: Dict[str, Tuple[float, List[str]]] = {}


# =====================================================================
# Utilities
# =====================================================================
def _lock_for(symbol: str, interval: str) -> threading.Lock:
    key = (str(symbol).upper(), str(interval))
    with _LOCKS_GUARD:
        lk = _LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _LOCKS[key] = lk
    return lk


def _now_naive_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _to_wib_aware(d: date, end_of_day: bool = False) -> datetime:
    hhmmss = (23, 59, 59, 999000) if end_of_day else (0, 0, 0, 0)
    return datetime(d.year, d.month, d.day, *hhmmss, tzinfo=WIB)


def _is_intraday(interval: str) -> bool:
    iv = (interval or "").lower()
    return iv.endswith("m") or iv.endswith("h")


# clamp maksimum hari untuk intraday (defensif untuk YF)
_INTRADAY_CLAMPS = {
    "1m": 7,
    "2m": 30,
    "5m": 58,
    "10m": 58,
    "15m": 58,
    "30m": 178,
    "60m": 728,
    "90m": 728,
    "1h": 728,
    "2h": 728,
    "4h": 728,
}


def _clamp_range(interval: str, start: date, end: date) -> Tuple[date, date]:
    if not _is_intraday(interval):
        return start, end
    max_days = _INTRADAY_CLAMPS.get(interval, 120)
    s = max(start, end - timedelta(days=max_days))
    return s, end


def _default_chunk_days(interval: str) -> int:
    if not _is_intraday(interval):
        return 365
    if (interval or "").endswith("m"):
        return 30
    return 60


# ===== Bars-per-day helper (untuk konversi lookback_bars → days) =====
# Diselaraskan dengan jam dagang IDX (konservatif), selaras estimasi di tasks.py:
# 4h≈2 bar/hari, 1h≈6, 30m≈12, 15m≈24, 10m≈36, 5m≈72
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
    return _BPD_MAP.get(iv, 6 if iv in ("2h",) else (24 if _is_intraday(iv) else 1))


# === Rentang detik per bar (untuk estimasi delta bars dari last feature ts)
def _bar_span_seconds(interval: str) -> int:
    iv = (interval or "").lower()
    if iv == "1d":
        return 24 * 3600
    if iv.endswith("h"):
        try:
            return int(iv[:-1]) * 3600
        except Exception:
            return 3600
    if iv.endswith("m"):
        try:
            return int(iv[:-1]) * 60
        except Exception:
            return 60
    # default defensif
    return 3600


def _dedup_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        xx = str(x).strip().upper()
        if not xx or xx in seen:
            continue
        seen.add(xx)
        out.append(xx)
    return out


def _load_symbols_from_excel(
        path: str,
        sheet: Optional[str] = None,
        col: Optional[str] = None,
        candidates: Tuple[str, ...] = ("symbol", "ticker", "Symbol", "Ticker", "SYMBOL", "TICKER"),
) -> List[str]:
    """
    Membaca simbol dari file Excel. Otomatis mendeteksi kolom 'symbol'/'ticker' bila 'col' tidak diberikan.
    Menggunakan cache berbasis (mtime,size) agar update Excel langsung terbaca ketika file berubah.
    """
    try:
        st = os.stat(path)
    except Exception as e:
        log.warning("symbols_excel_path not found: %s (%s)", path, e)
        return []

    cache_key = f"{path}:{sheet}:{col}:{st.st_mtime}:{st.st_size}"
    cached = _SYMBOLS_CACHE.get(cache_key)
    if cached:
        return list(cached[1])

    try:
        df = pd.read_excel(path, sheet_name=sheet)  # engine otomatis
    except Exception as e:
        log.warning("read_excel failed: %s (%s)", path, e)
        return []

    if isinstance(df, dict):
        # Jika sheet_name tidak diberikan, ambil sheet pertama
        if sheet and sheet in df:
            df = df[sheet]
        else:
            first_key = next(iter(df.keys()))
            df = df[first_key]

    if not isinstance(df, pd.DataFrame) or df.empty:
        return []

    use_col = None
    if col and col in df.columns:
        use_col = col
    else:
        for c in candidates:
            if c in df.columns:
                use_col = c
                break
        if not use_col:
            # fallback: kolom pertama
            use_col = df.columns[0]

    series = df[use_col].dropna()
    syms = _dedup_keep_order(series.astype(str).tolist())

    _SYMBOLS_CACHE[cache_key] = (time.time(), syms)
    return syms


# =====================================================================
# Schemas
# =====================================================================
ALLOWED_INTERVALS = {"1d", "4h", "1h", "15m", "10m", "5m"}


class FetchBody(BaseModel):
    # Sumber simbol bisa langsung list, atau ambil dari Excel jika list kosong
    symbols: List[str] = Field(default_factory=list)
    symbols_excel_path: Optional[str] = None
    symbols_excel_sheet: Optional[str] = None
    symbols_excel_col: Optional[str] = None

    interval: str = Field(pattern="^(1d|4h|1h|15m|10m|5m)$")
    start: Optional[date] = None
    end: Optional[date] = None
    chunk_days: Optional[int] = None
    max_empty_chunks: int = Field(default=2, ge=1, le=10)
    verbose: bool = False

    @model_validator(mode="after")
    def _normalize(self) -> "FetchBody":
        if self.end is None:
            self.end = _now_naive_utc().date()
        if self.start is None:
            self.start = self.end - timedelta(
                days=730 if not _is_intraday(self.interval) else 120
            )
        self.start, self.end = _clamp_range(self.interval, self.start, self.end)
        return self


class ResampleBody(BaseModel):
    symbols: List[str]
    src_interval: str = Field(pattern="^(1d|4h|1h|15m|10m|5m)$")
    dst_intervals: List[str] = Field(min_items=1)
    start: Optional[date] = None
    end: Optional[date] = None
    verbose: bool = False

    @model_validator(mode="after")
    def _normalize(self) -> "ResampleBody":
        if self.end is None:
            self.end = _now_naive_utc().date()
        if self.start is None:
            self.start = self.end - timedelta(days=730)
        return self


# === Learn (ensure-cache + light profiling; delta-aware) ===
class LearnBody(BaseModel):
    # Sumber simbol bisa langsung list, atau dari Excel jika list kosong
    symbols: List[str] = Field(default_factory=list)
    symbols_excel_path: Optional[str] = None
    symbols_excel_sheet: Optional[str] = None
    symbols_excel_col: Optional[str] = None

    intervals: List[str] = Field(default_factory=lambda: ["1d"])
    lookback_bars: int = Field(default=200, ge=20, le=20000)
    indicators: Optional[List[str]] = None  # diterima untuk kompatibilitas UI; tidak dipakai di route ini
    store: bool = True  # kompatibilitas UI
    end: Optional[date] = None
    verbose: bool = False

    # opsional: runtime + incremental (kompatibel dengan One-Click)
    runtime: Optional[Dict[str, Any]] = None
    incremental: Optional[Dict[str, Any]] = None

    @model_validator(mode="after")
    def _normalize(self) -> "LearnBody":
        if self.end is None:
            self.end = _now_naive_utc().date()

        # normalisasi isi intervals agar hanya yang dikenal di fetcher
        allowed = ALLOWED_INTERVALS
        self.intervals = [iv for iv in (self.intervals or []) if iv in allowed]
        if not self.intervals:
            self.intervals = ["1d"]

        # default runtime/incremental
        self.runtime = dict(self.runtime or {})
        self.runtime.setdefault("feature_cache_dir", ".cache/feature_cache")
        self.runtime.setdefault("compute_subset", True)

        self.incremental = dict(self.incremental or {})
        self.incremental.setdefault("enabled", True)
        # Default delta-only diaktifkan agar benar2 incremental
        self.incremental.setdefault("only_delta", True)

        return self


# =====================================================================
# DB helpers
# =====================================================================
def _last_ts(db: Session, symbol: str, interval: str) -> Optional[datetime]:
    q = select(func.max(m.StockPrice.ts)).where(
        m.StockPrice.symbol == symbol,
        m.StockPrice.interval == interval,
        )
    return db.execute(q).scalar()


def _last_feature_ts(db: Session, symbol: str, interval: str) -> Optional[datetime]:
    try:
        q = select(func.max(m.FeatureCache.end_ts)).where(
            m.FeatureCache.symbol == symbol,
            m.FeatureCache.interval == interval,
            )
        return db.execute(q).scalar()
    except Exception:
        return None


def _insert_prices_df(
        db: Session,
        symbol: str,
        interval: str,
        df: pd.DataFrame,
) -> int:
    """
    Append-only insert; df.index harus tz-aware (WIB).
    Simpan ke timestamptz (PG simpan UTC).
    """
    if df.empty:
        return 0

    if df.index.tz is None:
        df = df.tz_localize(WIB)
    else:
        df = df.tz_convert(WIB)

    last = _last_ts(db, symbol, interval)
    if last is not None:
        df = df[df.index > pd.Timestamp(last)]
    if df.empty:
        return 0

    payload = []
    for ts, row in df.iterrows():
        payload.append(
            {
                "symbol": symbol,
                "interval": interval,
                "ts": ts.to_pydatetime(),  # tz-aware WIB → PG store UTC
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volume", 0.0)),
            }
        )

    db.bulk_insert_mappings(m.StockPrice, payload)
    try:
        db.commit()
        return len(payload)
    except Exception:
        # fallback upsert satuan (misal karena unique constraint)
        db.rollback()
        inserted = 0
        for p in payload:
            try:
                db.add(m.StockPrice(**p))
                db.commit()
                inserted += 1
            except Exception:
                db.rollback()
        return inserted


# =====================================================================
# Fetch wrapper (per-chunk)
# =====================================================================
def _fetch_chunk(
        symbol: str,
        interval: str,
        start_wib: datetime,
        end_wib: datetime,
) -> pd.DataFrame:
    """
    Minta ke fetcher dengan window (WIB), kembalikan DF index WIB.
    fetch_prices_df boleh mengembalikan index naive / tz-aware → kita normalkan ke WIB.
    """
    # Convert ke UTC utk request
    start_utc = start_wib.astimezone(timezone.utc)
    end_utc = end_wib.astimezone(timezone.utc)

    # Rate limit global ke Yahoo
    with _YF_SEM:
        df = fetch_prices_df(
            symbol=symbol,
            interval=interval,
            start=start_utc,
            end=end_utc,
        )

    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize(timezone.utc)

    df = df.copy()
    df.index = idx.tz_convert(WIB)

    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            raise HTTPException(500, f"fetcher missing column: {col}")

    return df[["open", "high", "low", "close", "volume"]].dropna(how="any")


# =====================================================================
# Worker untuk 1 symbol (paralel)
# =====================================================================
def _process_symbol(
        symbol: str,
        interval: str,
        start: date,
        end: date,
        chunk_days: int,
        max_empty_chunks: int,
        verbose: bool,
) -> Dict[str, Any]:
    started_at = datetime.now(WIB).isoformat(timespec="seconds")
    inserted_src = 0
    inserted_dst = 0  # untuk interval turunan
    chunks = 0
    note: Optional[str] = None
    error: Optional[str] = None

    # session khusus thread
    db = SessionLocal()
    try:
        # skip cepat bila DB target sudah >= end
        last_target = _last_ts(db, symbol, interval)
        if last_target is not None and last_target >= _to_wib_aware(end, end_of_day=True):
            note = "up-to-date"
            return {
                "symbol": symbol,
                "interval": interval,
                "inserted": 0,
                "skipped": 0,
                "fetched_rows": 0,
                "note": note,
                "yf_window": f"{_to_wib_aware(start).isoformat()} → {_to_wib_aware(end, True).isoformat()}",
                "started_at": started_at,
                "ended_at": datetime.now(WIB).isoformat(timespec="seconds"),
                "chunks": 0,
            }

        # Transparansi interval turunan (4h ← 1h, 10m ← 5m)
        derived = is_derived_interval(interval)
        fetch_interval = derive_source_interval(interval) if derived else interval

        empty_streak, s = 0, start
        lock_src = _lock_for(symbol, fetch_interval)
        lock_dst = _lock_for(symbol, interval)
        last_df_src_nonempty: Optional[pd.DataFrame] = None

        while s <= end:
            e = min(end, s + timedelta(days=chunk_days))
            chunks += 1

            # fetch + retry ringan 1x
            try:
                df_src = _fetch_chunk(
                    symbol,
                    fetch_interval,
                    _to_wib_aware(s),
                    _to_wib_aware(e, end_of_day=True),
                )
                if df_src.empty:
                    # retry sekali
                    df_src = _fetch_chunk(
                        symbol,
                        fetch_interval,
                        _to_wib_aware(s),
                        _to_wib_aware(e, end_of_day=True),
                    )
            except Exception as fe:
                error = f"fetch_error: {fe}"
                break

            if df_src.empty:
                empty_streak += 1

                # Logging price_gaps untuk sumber (dan target jika turunan)
                try:
                    log_price_gap(db, symbol, fetch_interval, s, e)
                    if derived:
                        log_price_gap(db, symbol, interval, s, e)
                except Exception:
                    db.rollback()

                if empty_streak >= max_empty_chunks:
                    note = f"empty_streak>{max_empty_chunks}"
                    break
            else:
                empty_streak = 0
                last_df_src_nonempty = df_src

                # 1) INSERT ke interval sumber (jika turunan) ATAU langsung ke interval diminta (native)
                with lock_src:
                    try:
                        n_src = _insert_prices_df(db, symbol, fetch_interval, df_src)
                        inserted_src += n_src
                    except Exception as ie:
                        error = f"insert_error: {ie}"
                        break

                # 2) Jika turunan → RESAMPLE ke interval target lalu INSERT
                if derived:
                    try:
                        df_dst = resample_ohlcv_to(df_src, interval)
                    except Exception as re:
                        error = f"resample_error: {re}"
                        break

                    if not df_dst.empty:
                        with lock_dst:
                            try:
                                n_dst = _insert_prices_df(db, symbol, interval, df_dst)
                                inserted_dst += n_dst
                            except Exception as ie2:
                                error = f"insert_dst_error: {ie2}"
                                break

            s = e + timedelta(days=1)

        # fetched_rows: gunakan df_src terakhir yang non-empty
        fetched_rows = (
            int(last_df_src_nonempty.shape[0])
            if (last_df_src_nonempty is not None and not last_df_src_nonempty.empty)
            else 0
        )

        return {
            "symbol": symbol,
            "interval": interval,
            "inserted": inserted_dst if derived else inserted_src,
            "skipped": 0,  # kita tidak menghitung bar-by-bar skip; unique constraint akan mengabaikan
            "fetched_rows": fetched_rows,
            "note": ("auto_resampled_from:" + fetch_interval) if derived else note,
            "yf_window": f"{_to_wib_aware(start).isoformat()} → {_to_wib_aware(end, True).isoformat()}",
            "started_at": started_at,
            "ended_at": datetime.now(WIB).isoformat(timespec="seconds"),
            "error": error,
            "chunks": chunks,
        }
    finally:
        try:
            db.close()
        except Exception:
            pass


# =====================================================================
# Route: /bulk/fetch
# =====================================================================
@router.post("/bulk/fetch")
def post_bulk_fetch(
        body: FetchBody,
        db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    DB-first → fallback YF per chunk (WIB-aligned).

    Body (satu interval per call):
    {"symbols":[...], "interval":"1d", "start":"YYYY-MM-DD", "end":"YYYY-MM-DD"}

    Catatan:
    - Jika 'symbols' kosong dan 'symbols_excel_path' diberikan → simbol akan di-load dari Excel.
    - Jumlah worker DIATUR server-side (env BULK_MAX_WORKERS).
    """
    started = time.perf_counter()
    chunk_days = body.chunk_days or _default_chunk_days(body.interval)

    # Resolve symbols: dari body.symbols atau Excel
    symbols = _dedup_keep_order(body.symbols or [])
    if not symbols and body.symbols_excel_path:
        symbols = _load_symbols_from_excel(
            path=body.symbols_excel_path,
            sheet=body.symbols_excel_sheet,
            col=body.symbols_excel_col,
        )

    if not symbols:
        raise HTTPException(422, "symbols required (provide symbols[] or symbols_excel_path)")

    total_inserted = 0
    total_errors = 0
    total_chunks = 0
    results: List[Dict[str, Any]] = []

    # Eksekusi paralel per-symbol (maks jumlah simbol agar efisien)
    workers = max(1, min(_DEFAULT_WORKERS, len(symbols)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _process_symbol,
                sym,
                body.interval,
                body.start,
                body.end,
                chunk_days,
                body.max_empty_chunks,
                body.verbose,
            ): sym
            for sym in symbols
        }

        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception as e:
                res = {
                    "symbol": futs[fut],
                    "interval": body.interval,
                    "inserted": 0,
                    "skipped": 0,
                    "fetched_rows": 0,
                    "error": f"worker_crash: {e}",
                    "started_at": datetime.now(WIB).isoformat(timespec="seconds"),
                    "ended_at": datetime.now(WIB).isoformat(timespec="seconds"),
                    "chunks": 0,
                }

            results.append(res)
            total_inserted += int(res.get("inserted", 0) or 0)
            total_errors += 1 if res.get("error") else 0
            total_chunks += int(res.get("chunks", 0) or 0)

    elapsed = time.perf_counter() - started

    return {
        "ok": True,
        "summary": {
            "tasks": len(symbols),
            "inserted": total_inserted,
            "errors": total_errors,
            "workers": workers,
            "chunks": total_chunks,
        },
        "details": results,
        "elapsed_s": elapsed,
        "tz": TZ_NAME,
    }


# =====================================================================
# Resample util
# =====================================================================
def _resample_ohlcv(df: pd.DataFrame, dst: str) -> pd.DataFrame:
    """Resample OHLCV; index tz-aware (WIB)."""
    if df.empty:
        return df

    rule = dst
    if dst.endswith("h"):
        rule = f"{dst[:-1]}H"
    if dst.endswith("m"):
        rule = f"{dst[:-1]}T"
    if dst in ("1w", "1mo"):
        rule = {"1w": "W", "1mo": "MS"}[dst]

    o = df["open"].resample(rule).first()
    h = df["high"].resample(rule).max()
    l = df["low"].resample(rule).min()
    c = df["close"].resample(rule).last()
    v = df["volume"].resample(rule).sum(min_count=1)

    out = pd.concat([o, h, l, c, v], axis=1).dropna(how="any")
    out.columns = ["open", "high", "low", "close", "volume"]
    return out


def _load_db_df_wib(
        db: Session,
        symbol: str,
        interval: str,
        s: date,
        e: date,
) -> pd.DataFrame:
    q = (
        select(m.StockPrice)
        .where(m.StockPrice.symbol == symbol)
        .where(m.StockPrice.interval == interval)
        .where(m.StockPrice.ts >= _to_wib_aware(s))
        .where(m.StockPrice.ts <= _to_wib_aware(e, True))
        .order_by(m.StockPrice.ts.asc())
    )

    rows = db.execute(q).scalars().all()
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame(
        {
            "ts": [r.ts for r in rows],  # aware
            "open": [r.open for r in rows],
            "high": [r.high for r in rows],
            "low": [r.low for r in rows],
            "close": [r.close for r in rows],
            "volume": [r.volume for r in rows],
        }
    ).set_index("ts")

    if df.index.tz is None:
        df = df.tz_localize(WIB)
    else:
        df = df.tz_convert(WIB)

    return df.dropna(how="any")


# =====================================================================
# Route: /bulk/resample
# =====================================================================
@router.post("/bulk/resample")
def post_bulk_resample(
        body: ResampleBody,
        db: Session = Depends(get_db),
) -> Dict[str, Any]:
    started = time.perf_counter()
    total_inserted = 0
    items: List[Dict[str, Any]] = []

    for sym in body.symbols:
        src_df = _load_db_df_wib(
            db,
            sym,
            body.src_interval,
            body.start or body.end,
            body.end or body.start,
            )

        if src_df.empty or len(src_df) < 2:
            items.append({"symbol": sym, "inserted": 0, "note": "no source data"})
            continue

        for dst in body.dst_intervals:
            # incremental dst: ambil mulai > last dst
            last_dst = _last_ts(db, sym, dst)

            df_sub = src_df
            if last_dst is not None:
                df_sub = src_df[src_df.index > pd.Timestamp(last_dst)]

            if df_sub.empty:
                items.append({"symbol": sym, "dst": dst, "inserted": 0, "note": "up-to-date"})
                continue

            resampled = _resample_ohlcv(df_sub, dst)
            if last_dst is not None:
                resampled = resampled[resampled.index > pd.Timestamp(last_dst)]

            n = _insert_prices_df(db, sym, dst, resampled)
            total_inserted += n
            items.append({"symbol": sym, "dst": dst, "inserted": n})

    elapsed = time.perf_counter() - started

    return {
        "ok": True,
        "elapsed_s": elapsed,
        "inserted": total_inserted,
        "items": items,
        "tz": TZ_NAME,
    }


# =====================================================================
# Helper: panggil ensure_feature_cache dengan kompatibilitas signature
# =====================================================================
def _call_ensure_feature_cache(
        *,
        db: Optional[Session],
        symbol: str,
        interval: str,
        lookback_bars: int,
        end_date: date,
        feature_cache_dir: str,
        incremental_enabled: bool,
        only_delta: bool,
        runtime: Optional[Dict[str, Any]],
        logger: logging.Logger,
) -> Tuple[bool, Optional[str]]:
    """
    Return (ok, note_or_error).
    Kompatibel dengan berbagai variasi signature ensure_feature_cache() di project.
    """
    if ensure_feature_cache is None:
        return False, "ensure_feature_cache not available"

    # Konversi end_date (WIB) ke aware datetime akhir hari
    end_wib = _to_wib_aware(end_date, end_of_day=True)

    # Siapkan payload umum
    inc_dict = {
        "enabled": bool(incremental_enabled),
        "only_delta": bool(only_delta),
    }
    rt_dict = dict(runtime or {})
    rt_dict.setdefault("feature_cache_dir", feature_cache_dir)

    # Coba beberapa signature umum (dari paling lengkap → minimal)
    try:
        ensure_feature_cache(
            db=db,
            symbol=symbol,
            interval=interval,
            lookback_bars=lookback_bars,
            end_ts=end_wib,
            runtime=rt_dict,
            incremental=inc_dict,
        )
        return True, "ok"
    except TypeError:
        pass

    try:
        ensure_feature_cache(
            db=db,
            symbol=symbol,
            interval=interval,
            lookback_bars=lookback_bars,
            runtime=rt_dict,
            incremental=inc_dict,
        )
        return True, "ok"
    except TypeError:
        pass

    try:
        ensure_feature_cache(
            symbol=symbol,
            interval=interval,
            lookback_bars=lookback_bars,
            end_ts=end_wib,
            runtime=rt_dict,
            incremental=inc_dict,
        )
        return True, "ok"
    except TypeError:
        pass

    try:
        ensure_feature_cache(
            symbol=symbol,
            interval=interval,
            lookback_bars=lookback_bars,
            feature_cache_dir=feature_cache_dir,
            incremental=incremental_enabled,
            only_delta=only_delta,
            end_ts=end_wib,
        )
        return True, "ok"
    except TypeError:
        pass

    try:
        ensure_feature_cache(
            symbol=symbol,
            interval=interval,
            lookback_bars=lookback_bars,
            feature_cache_dir=feature_cache_dir,
            incremental=incremental_enabled,
        )
        return True, "ok"
    except Exception as e:  # pragma: no cover
        logger.warning("ensure_feature_cache failed for %s %s: %s", symbol, interval, e)
        return False, f"{e}"

    return False, "unsupported signature"


# =====================================================================
# Helper: bridge ensure_indicator_stats / ensure_symbol_profile (optional)
# =====================================================================
def _call_ensure_indicator_stats(
        *,
        db: Optional[Session],
        symbol: str,
        interval: str,
        lookback_bars: int,
        end_date: date,
        runtime: Optional[Dict[str, Any]],
        incremental_enabled: bool,
        only_delta: bool,
        feature_last_before: Optional[datetime],
        feature_last_after: Optional[datetime],
        delta_bars_est: Optional[int],
        logger: logging.Logger,
) -> Tuple[bool, Optional[str]]:
    """
    Bridge opsional ke backend.features.indicator_stats.ensure_indicator_stats().
    Selalu best-effort & tidak melempar exception keluar.
    """
    if ensure_indicator_stats is None:
        return False, "ensure_indicator_stats not available"

    end_wib = _to_wib_aware(end_date, end_of_day=True)
    inc_dict = {
        "enabled": bool(incremental_enabled),
        "only_delta": bool(only_delta),
    }
    rt_dict = dict(runtime or {})

    fn = ensure_indicator_stats  # type: ignore
    # Signature paling lengkap (versi baru)
    try:
        fn(
            db=db,
            symbol=symbol,
            interval=interval,
            lookback_bars=lookback_bars,
            end_ts=end_wib,
            runtime=rt_dict,
            incremental=inc_dict,
            feature_last_before=feature_last_before,
            feature_last_after=feature_last_after,
            delta_bars_est=delta_bars_est,
        )
        return True, "ok"
    except TypeError:
        pass
    except Exception as e:  # pragma: no cover
        logger.warning("ensure_indicator_stats failed (full) for %s %s: %s", symbol, interval, e)
        return False, f"{e}"

    # Versi sedang (tanpa feature_* / delta info)
    try:
        fn(
            db=db,
            symbol=symbol,
            interval=interval,
            lookback_bars=lookback_bars,
            end_ts=end_wib,
            runtime=rt_dict,
            incremental=inc_dict,
        )
        return True, "ok"
    except TypeError:
        pass
    except Exception as e:  # pragma: no cover
        logger.warning("ensure_indicator_stats failed (mid) for %s %s: %s", symbol, interval, e)
        return False, f"{e}"

    # Versi minimal
    try:
        fn(
            db=db,
            symbol=symbol,
            interval=interval,
            end_ts=end_wib,
        )
        return True, "ok"
    except TypeError:
        pass
    except Exception as e:  # pragma: no cover
        logger.warning("ensure_indicator_stats failed (minimal) for %s %s: %s", symbol, interval, e)
        return False, f"{e}"

    return False, "unsupported signature"


def _call_ensure_symbol_profile(
        *,
        db: Optional[Session],
        symbol: str,
        interval: str,
        lookback_bars: int,
        end_date: date,
        runtime: Optional[Dict[str, Any]],
        incremental_enabled: bool,
        only_delta: bool,
        feature_last_before: Optional[datetime],
        feature_last_after: Optional[datetime],
        delta_bars_est: Optional[int],
        logger: logging.Logger,
) -> Tuple[bool, Optional[str]]:
    """
    Bridge opsional ke backend.features.symbol_profiles.ensure_symbol_profile().
    Selalu best-effort & tidak melempar exception keluar.
    """
    if ensure_symbol_profile is None:
        return False, "ensure_symbol_profile not available"

    end_wib = _to_wib_aware(end_date, end_of_day=True)
    inc_dict = {
        "enabled": bool(incremental_enabled),
        "only_delta": bool(only_delta),
    }
    rt_dict = dict(runtime or {})

    fn = ensure_symbol_profile  # type: ignore
    # Signature paling lengkap (versi baru)
    try:
        fn(
            db=db,
            symbol=symbol,
            interval=interval,
            lookback_bars=lookback_bars,
            end_ts=end_wib,
            runtime=rt_dict,
            incremental=inc_dict,
            feature_last_before=feature_last_before,
            feature_last_after=feature_last_after,
            delta_bars_est=delta_bars_est,
        )
        return True, "ok"
    except TypeError:
        pass
    except Exception as e:  # pragma: no cover
        logger.warning("ensure_symbol_profile failed (full) for %s %s: %s", symbol, interval, e)
        return False, f"{e}"

    # Versi sedang
    try:
        fn(
            db=db,
            symbol=symbol,
            interval=interval,
            lookback_bars=lookback_bars,
            end_ts=end_wib,
            runtime=rt_dict,
            incremental=inc_dict,
        )
        return True, "ok"
    except TypeError:
        pass
    except Exception as e:  # pragma: no cover
        logger.warning("ensure_symbol_profile failed (mid) for %s %s: %s", symbol, interval, e)
        return False, f"{e}"

    # Versi minimal
    try:
        fn(
            db=db,
            symbol=symbol,
            interval=interval,
            end_ts=end_wib,
        )
        return True, "ok"
    except TypeError:
        pass
    except Exception as e:  # pragma: no cover
        logger.warning("ensure_symbol_profile failed (minimal) for %s %s: %s", symbol, interval, e)
        return False, f"{e}"

    return False, "unsupported signature"


# =====================================================================
# Route: /learn/bulk (delta-aware; ensure feature cache + stats/profile)
# =====================================================================
@router.post("/learn/bulk")
def post_learn_bulk(
        body: LearnBody,
        db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Ensure-cache + light profiling untuk One-Click (Step 1).

    - Resolve symbols (list langsung / Excel) → jaga agar tidak kosong.
    - Hitung kebutuhan hari dari lookback_bars (bars_per_day IDX) → prefetch dengan clamp intraday,
    - Prefetch OHLCV (reuse worker _process_symbol),
    - Ensure Feature Cache (delta-aware, per (symbol, interval)),
    - OPTIONAL: ensure indicator_stats & symbol_profiles (modular, best-effort),
    - Kembalikan ringkasan 'profiles' (available bars & jendela efektif + feature_last_before/after).
    """
    started = time.perf_counter()

    # Resolve symbols
    symbols = _dedup_keep_order(body.symbols or [])
    if not symbols and body.symbols_excel_path:
        symbols = _load_symbols_from_excel(
            path=body.symbols_excel_path,
            sheet=body.symbols_excel_sheet,
            col=body.symbols_excel_col,
        )
    if not symbols:
        raise HTTPException(422, "symbols required (provide symbols[] or symbols_excel_path)")

    feature_cache_dir = str((body.runtime or {}).get("feature_cache_dir", ".cache/feature_cache"))
    incremental_enabled = bool((body.incremental or {}).get("enabled", True))
    only_delta = bool((body.incremental or {}).get("only_delta", True))
    runtime_cfg = dict(body.runtime or {})

    # Build pekerjaan (pair → window)
    jobs: List[Tuple[str, str, date, date, int]] = []
    for iv in body.intervals:
        bpd = _bars_per_day(iv)
        # margin 25% + 2 hari buffer
        days_needed = int(ceil(body.lookback_bars / max(1, bpd) * 1.25)) + 2
        end = body.end
        start = end - timedelta(days=days_needed)

        # clamp intraday sesuai interval
        start, end = _clamp_range(iv, start, end)
        chunk_days = _default_chunk_days(iv)

        for sym in symbols:
            jobs.append((sym, iv, start, end, chunk_days))

    # === Stage A: Prefetch OHLCV paralel
    workers = max(1, min(_DEFAULT_WORKERS, max(1, len(jobs))))
    fetch_results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _process_symbol,
                sym,
                iv,
                start,
                end,
                chunk_days,
                2,
                body.verbose,
            ): (sym, iv, start, end)
            for (sym, iv, start, end, chunk_days) in jobs
        }

        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception as e:
                sym, iv, start, end = futs[fut]
                res = {
                    "symbol": sym,
                    "interval": iv,
                    "inserted": 0,
                    "error": f"worker_crash: {e}",
                    "yf_window": f"{_to_wib_aware(start).isoformat()} → {_to_wib_aware(end, True).isoformat()}",
                }
            fetch_results.append(res)

    # === Stage B: Ensure Feature Cache + indicator_stats + symbol_profiles
    feat_details: List[Dict[str, Any]] = []

    def _feat_task(sym: str, iv: str) -> Dict[str, Any]:
        # per-thread session
        sdb = SessionLocal()
        try:
            # before
            last_before = _last_feature_ts(sdb, sym, iv)
            last_before_iso = last_before.isoformat() if last_before else None

            # estimasi delta bars (untuk info dan kontrol delta-only stats/profile)
            barsec = _bar_span_seconds(iv)
            delta_bars_est: Optional[int] = None
            end_ts = _to_wib_aware(body.end, end_of_day=True)
            if last_before is not None:
                dt = max(
                    0,
                    int(
                        end_ts.astimezone(timezone.utc).timestamp()
                        - last_before.astimezone(timezone.utc).timestamp()
                    ),
                )
                delta_bars_est = max(0, dt // max(1, barsec))

            ok = False
            note: Optional[str] = None
            err: Optional[str] = None

            # Selalu delegasikan delta-awareness ke ensure_feature_cache (dia sudah params_hash-aware)
            with _lock_for(sym, iv):
                ok, note_or_err = _call_ensure_feature_cache(
                    db=sdb,
                    symbol=sym,
                    interval=iv,
                    lookback_bars=int(body.lookback_bars),
                    end_date=body.end,
                    feature_cache_dir=feature_cache_dir,
                    incremental_enabled=incremental_enabled,
                    only_delta=only_delta,
                    runtime=runtime_cfg,
                    logger=log,
                )
            if ok:
                note = note_or_err
            else:
                err = note_or_err or "ensure failed"

            # after
            last_after = _last_feature_ts(sdb, sym, iv)
            last_after_iso = last_after.isoformat() if last_after else None

            # OPTIONAL: ensure indicator_stats & symbol_profiles (modular, best-effort)
            stats_ok: Optional[bool] = None
            stats_note: Optional[str] = None
            profile_ok: Optional[bool] = None
            profile_note: Optional[str] = None

            # Delta-only untuk stats/profile:
            if incremental_enabled and only_delta and (delta_bars_est == 0):
                stats_ok = True
                stats_note = "skip_no_delta"
                profile_ok = True
                profile_note = "skip_no_delta"
            else:
                if ensure_indicator_stats is not None:
                    s_ok, s_note = _call_ensure_indicator_stats(
                        db=sdb,
                        symbol=sym,
                        interval=iv,
                        lookback_bars=int(body.lookback_bars),
                        end_date=body.end,
                        runtime=runtime_cfg,
                        incremental_enabled=incremental_enabled,
                        only_delta=only_delta,
                        feature_last_before=last_before,
                        feature_last_after=last_after,
                        delta_bars_est=delta_bars_est,
                        logger=log,
                    )
                    stats_ok = s_ok
                    stats_note = s_note

                if ensure_symbol_profile is not None:
                    p_ok, p_note = _call_ensure_symbol_profile(
                        db=sdb,
                        symbol=sym,
                        interval=iv,
                        lookback_bars=int(body.lookback_bars),
                        end_date=body.end,
                        runtime=runtime_cfg,
                        incremental_enabled=incremental_enabled,
                        only_delta=only_delta,
                        feature_last_before=last_before,
                        feature_last_after=last_after,
                        delta_bars_est=delta_bars_est,
                        logger=log,
                    )
                    profile_ok = p_ok
                    profile_note = p_note

            return {
                "symbol": sym,
                "interval": iv,
                "ok": bool(ok),
                "note": note,
                "error": err,
                "feature_last_before": last_before_iso,
                "feature_last_after": last_after_iso,
                "delta_bars_est": delta_bars_est,
                # tambahan transparansi untuk modul stats/profile
                "indicator_stats_ok": stats_ok,
                "indicator_stats_note": stats_note,
                "symbol_profile_ok": profile_ok,
                "symbol_profile_note": profile_note,
            }
        finally:
            try:
                sdb.close()
            except Exception:
                pass

    # Jalankan ensure-feature paralel (gunakan 1 job per pair unik)
    uniq_pairs = {(sym, iv) for (sym, iv, _s, _e, _c) in jobs}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs2 = {ex.submit(_feat_task, sym, iv): (sym, iv) for (sym, iv) in uniq_pairs}
        for fut in as_completed(futs2):
            try:
                feat_details.append(fut.result())
            except Exception as e:
                sym, iv = futs2[fut]
                feat_details.append(
                    {
                        "symbol": sym,
                        "interval": iv,
                        "ok": False,
                        "error": f"feat_worker_crash: {e}",
                    }
                )

    # === Stage C: Profiling ringan dari DB (bars available) + inject feature_last_before/after
    profiles: List[Dict[str, Any]] = []

    # Quick map hasil feature ensure untuk lookup cepat
    feat_map: Dict[Tuple[str, str], Dict[str, Any]] = {
        (d.get("symbol"), d.get("interval")): d for d in feat_details
    }

    for sym, iv, start, end, _chunk in jobs:
        df = _load_db_df_wib(db, sym, iv, start, end)
        fdet = feat_map.get((sym, iv)) or {}
        last_before = fdet.get("feature_last_before")
        last_after = fdet.get("feature_last_after")
        last_feat = last_after or last_before

        if df.empty:
            profiles.append(
                {
                    "symbol": sym,
                    "interval": iv,
                    "available_bars": 0,
                    "start_used": start.isoformat(),
                    "end_used": end.isoformat(),
                    "last_ts": None,
                    "feature_last_ts": last_feat,
                    "feature_last_before": last_before,
                    "feature_last_after": last_after,
                    "note": "no_data",
                }
            )
            continue

        available = int(df.shape[0])
        start_used = df.index[0].astimezone(WIB).date().isoformat()
        end_used = df.index[-1].astimezone(WIB).date().isoformat()
        last_ts = df.index[-1].isoformat()

        profiles.append(
            {
                "symbol": sym,
                "interval": iv,
                "available_bars": available,
                "start_used": start_used,
                "end_used": end_used,
                "last_ts": last_ts,
                "feature_last_ts": last_feat,
                "feature_last_before": last_before,
                "feature_last_after": last_after,
                "note": None,
            }
        )

    elapsed = time.perf_counter() - started
    features_ok = sum(1 for d in feat_details if d.get("ok"))

    return {
        "ok": True,
        "profiles": profiles,
        "summary": {
            "pairs": len(jobs),
            "workers": workers,
            "elapsed_s": elapsed,
            "features_ensured": features_ok,
        },
        "details": fetch_results,         # transparansi fetch
        "feature_details": feat_details,  # transparansi ensure feature + stats/profile
        "tz": TZ_NAME,
    }


# =====================================================================
# Route: /bulk/preview-symbols (opsional bantu debugging Excel)
# =====================================================================
@router.get("/bulk/preview-symbols")
def get_bulk_preview_symbols(
        path: str,
        sheet: Optional[str] = None,
        col: Optional[str] = None,
) -> Dict[str, Any]:
    syms = _load_symbols_from_excel(path=path, sheet=sheet, col=col)
    return {
        "ok": True,
        "count": len(syms),
        "symbols": syms[:500],  # batasi output
        "path": path,
        "sheet": sheet,
        "col": col,
        "tz": TZ_NAME,
    }


# =====================================================================
# Route: /bulk/health
# =====================================================================
@router.get("/bulk/health")
def get_bulk_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "module": "bulk",
        "time_wib": datetime.now(WIB).isoformat(timespec="seconds"),
        "tz": TZ_NAME,
        "workers": _DEFAULT_WORKERS,
        "yf_concurrency": _YF_CONC,
        "locks_active": len(_LOCKS),
    }
