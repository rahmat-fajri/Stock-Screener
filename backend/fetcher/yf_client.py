# backend/fetcher/yf_client.py
from __future__ import annotations

from datetime import datetime, timedelta, timezone, date as date_cls
from typing import Optional, Dict, Any, List, Callable, Tuple, Union

import pandas as pd
import yfinance as yf
from sqlalchemy.orm import Session
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from zoneinfo import ZoneInfo  # <<< added

from backend.db import models as m

# =========================================================
# Konfigurasi
# =========================================================

# Interval native YF yang kita dukung langsung
NATIVE_INTERVALS = {"1d", "1h", "15m", "5m"}

# Batas lookback praktis intraday (server YF juga membatasi)
INTRADAY_LOOKBACK_DAYS = {
    "5m": 60,
    "10m": 60,  # 10m diturunkan dari 5m
    "15m": 60,
    "1h": 730,
    "4h": 730,  # 4h diturunkan dari 1h
}

# Timezone operasional aplikasi (WIB)
WIB = ZoneInfo("Asia/Jakarta")  # <<< added

# =========================================================
# Helpers: symbol & tanggal
# =========================================================

def resolve_yf_symbol(symbol: str, default_suffix: str = "JK") -> str:
    s = (symbol or "").strip().upper()
    if not s:
        return s
    if "." in s:
        return s
    return f"{s}.{default_suffix}"

def _as_date(s: Optional[Union[str, datetime, date_cls]]) -> Optional[datetime]:
    """
    Parse berbagai input menjadi datetime UTC:
      - 'YYYY-MM-DD'
      - ISO dengan 'T' dan timezone ('...Z' atau '+HH:MM')
      - datetime / date object
    Untuk 'YYYY-MM-DD' → midnight UTC pada tanggal tsb.
    """
    if not s:
        return None
    # Sudah datetime/date?
    if isinstance(s, datetime):
        return s.astimezone(timezone.utc) if s.tzinfo else s.replace(tzinfo=timezone.utc)
    if isinstance(s, date_cls):
        return datetime(s.year, s.month, s.day, tzinfo=timezone.utc)

    ss = str(s).strip()
    # ISO string dengan 'T'
    if "T" in ss:
        try:
            dt = datetime.fromisoformat(ss.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            return dt
        except Exception:
            pass
    # Fallback: ambil 10 char pertama (YYYY-MM-DD)
    try:
        ymd = ss[:10]
        return datetime.strptime(ymd, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except Exception:
        return None

def _end_of_day_utc(d: datetime) -> datetime:
    return d.replace(hour=23, minute=59, second=59, microsecond=0, tzinfo=timezone.utc)

def _normalize_req_range(interval: str, start: Optional[str], end: Optional[str]) -> Tuple[Optional[date_cls], Optional[date_cls]]:
    sdt = _as_date(start) if start else None
    edt = _as_date(end) if end else None
    if edt and sdt and edt < sdt:
        sdt, edt = edt, sdt
    sdate = sdt.date() if sdt else None
    edate = edt.date() if edt else None
    return sdate, edate

def _intraday_window_ok(interval: str, start: Optional[str], end: Optional[str]) -> bool:
    if interval not in INTRADAY_LOOKBACK_DAYS:
        return True  # daily bebas

    now_utc = datetime.now(timezone.utc)
    max_back = timedelta(days=INTRADAY_LOOKBACK_DAYS[interval])
    window_start = now_utc - max_back
    window_end = now_utc

    req_start = _as_date(start) or window_start
    req_end = _as_date(end) or window_end
    if req_end > window_end:
        req_end = window_end

    return (req_start <= window_end) and (req_end >= window_start)

# =========================================================
# PUBLIC: helper sederhana untuk logging price_gaps (dipakai bulk)
# =========================================================
def log_price_gap(db: Session, symbol: str, interval: str,
                  start_date: date_cls | None, end_date: date_cls | None) -> None:
    """
    Catat gap ke tabel price_gaps. Aman dipanggil berulang (ON CONFLICT DO NOTHING).
    start_date/end_date harus bertipe date (WIB). Bila end < start → otomatis diswap.
    """
    if start_date is None or end_date is None:
        return
    try:
        _insert_price_gap(db, symbol, interval, start_date, end_date)
    except Exception:
        db.rollback()
        # best effort; jangan lempar error ke caller bulk

# =========================================================
# Normalisasi DataFrame dari yfinance
# =========================================================

def _normalize_yf_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Normalisasi agresif:
      - Flatten MultiIndex
      - Pastikan kolom open/high/low/close/volume ada
      - Index Datetime → UTC naive
      - Drop duplicate index
      - Volume → numeric, NaN->0
      - Return df selalu dengan index name 'ts'
    """
    if df_raw is None or getattr(df_raw, "empty", True):
        out = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        out.index.name = "ts"
        return out

    df = df_raw.copy()

    # Flatten columns
    if isinstance(df.columns, pd.MultiIndex):
        flat_cols: List[str] = []
        for col in df.columns:
            last = str(col[-1]).lower().strip()
            first = str(col[0]).lower().strip()
            name = last if last in {"open", "high", "low", "close", "adj close", "volume"} else first
            flat_cols.append(name)
        df.columns = flat_cols
    else:
        df.columns = [str(c).lower().strip() for c in df.columns]

    # adj close fallback
    if "close" not in df.columns and "adj close" in df.columns:
        df["close"] = df["adj close"]

    # ensure all
    for k in ["open", "high", "low", "close", "volume"]:
        if k not in df.columns:
            df[k] = pd.NA

    # Index → DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]

    # ke UTC-naive (yfinance intraday biasanya tz-aware; jadikan UTC-naive konsisten utk downstream)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    df = df[~df.index.duplicated(keep="last")].sort_index()

    for k in ["open", "high", "low", "close", "volume"]:
        df[k] = pd.to_numeric(df[k], errors="coerce")
    df["volume"] = df["volume"].fillna(0)

    out = df[["open", "high", "low", "close", "volume"]].copy()
    out.index.name = "ts"
    return out

# =========================================================
# yfinance download (+ retry)
# =========================================================

def _build_dl_kwargs(yf_sym: str, interval: str, start: Optional[str], end: Optional[str]) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "tickers": yf_sym,
        "interval": interval,
        "auto_adjust": False,
        "prepost": False,
        "progress": False,
        "threads": False,  # stabil saat multi-worker
    }
    if start:
        kwargs["start"] = start
    if end:
        # YF: end eksklusif → +1 hari agar inklusif
        end_dt = _as_date(end)
        if end_dt:
            kwargs["end"] = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            kwargs["end"] = end
    return kwargs

def _with_retry(fn: Callable[[], Any], tries: int = 3):
    last_exc = None
    for _ in range(max(1, tries)):
        try:
            return fn()
        except Exception as e:
            last_exc = e
    if last_exc:
        raise last_exc
    return None

def _maybe_intraday_note(interval: str) -> Optional[str]:
    return "intraday_clamped" if interval in ("5m", "10m", "15m", "1h", "4h") else None

# =========================================================
# Clamp agar tidak melewati batas YF (buffer 2 hari saat end diisi)
# =========================================================

def _clamp_to_window(interval: str, start: Optional[str], end: Optional[str]) -> tuple[Optional[str], Optional[str], bool, bool]:
    if interval == "1d":
        return start, end, True, False

    base = "5m" if interval == "10m" else ("1h" if interval == "4h" else interval)
    max_days = INTRADAY_LOOKBACK_DAYS.get(base)
    if not max_days:
        return start, end, True, False

    now_utc = datetime.now(timezone.utc)
    sdt = _as_date(start) if start else None
    edt = _as_date(end) if end else None
    if edt and sdt and edt < sdt:
        sdt, edt = edt, sdt

    eff_end = min(edt or now_utc, now_utc)

    clamped = False
    if end and edt:
        effective_max = max(1, max_days - 2)  # buffer 2 hari
        lower_bound = eff_end - timedelta(days=effective_max)
    else:
        lower_bound = now_utc - timedelta(days=max_days)

    eff_start = sdt or lower_bound
    if eff_start < lower_bound:
        eff_start = lower_bound
        clamped = True
    if eff_start > eff_end:
        return start, end, False, clamped

    return eff_start.strftime("%Y-%m-%d"), eff_end.strftime("%Y-%m-%d"), True, clamped

# =========================================================
# PUBLIC: DataFrame fetcher (tanpa DB)
# =========================================================

def fetch_prices_df(
        symbol: str,
        interval: str,
        start: Union[str, datetime, None],
        end: Union[str, datetime, None],
) -> pd.DataFrame:
    """
    Unduh OHLCV via yfinance → kembalikan DataFrame ter-normalisasi (UTC-naive index).
    Tidak menulis ke DB.
    - interval harus native YF: {"1d","1h","15m","5m"} (10m/4h diturunkan via resample di layer lain).
    - start/end boleh str "YYYY-MM-DD" atau datetime (aware/naive). Disarankan UTC-aware.
    """
    yf_sym = resolve_yf_symbol(symbol, "JK")

    # Normalisasi start/end ke string "YYYY-MM-DD" untuk konsistensi YF
    def to_ymd(x: Union[str, datetime, None]) -> Optional[str]:
        if x is None:
            return None
        if isinstance(x, str):
            return x
        # datetime
        if x.tzinfo is None:
            x = x.replace(tzinfo=timezone.utc)
        else:
            x = x.astimezone(timezone.utc)
        return x.strftime("%Y-%m-%d")

    start_s = to_ymd(start)
    end_s = to_ymd(end)

    # Guard interval
    if interval not in NATIVE_INTERVALS:
        # Untuk 10m/4h, layer pemanggil akan resample
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    # Guard intraday window
    if not _intraday_window_ok(interval, start_s, end_s):
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    # Clamp aman
    start_c, end_c, in_range, _ = _clamp_to_window(interval, start_s, end_s)
    if not in_range:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    dl_kwargs = _build_dl_kwargs(yf_sym, interval, start_c, end_c)
    df_raw = _with_retry(lambda: yf.download(**dl_kwargs), tries=3)
    return _normalize_yf_df(df_raw)

# =========================================================
# DB UPSERT: dipakai endpoint per-symbol
# =========================================================

def _existing_ts_set(db: Session, symbol: str, interval: str, ts_list: List[pd.Timestamp]) -> set:
    if not ts_list:
        return set()
    ts_min, ts_max = min(ts_list), max(ts_list)
    q = select(m.StockPrice.ts).where(
        m.StockPrice.symbol == symbol,
        m.StockPrice.interval == interval,
        m.StockPrice.ts >= ts_min.to_pydatetime(),
        m.StockPrice.ts <= ts_max.to_pydatetime(),
        )
    return {r[0] for r in db.execute(q).all()}

def _df_index_to_wib(df: pd.DataFrame) -> pd.DataFrame:
    """
    Konversi index DataFrame:
      - Jika index naive → anggap UTC, lalu convert ke WIB (aware)
      - Jika index tz-aware → convert ke WIB (aware)
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, errors="coerce")
        out = out[~out.index.isna()]
    # index ke WIB-aware
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC").tz_convert(WIB)
    else:
        out.index = out.index.tz_convert(WIB)
    out.index.name = "ts"
    return out

def _upsert_prices(db: Session, symbol: str, interval: str, df: pd.DataFrame) -> Dict[str, int]:
    if df is None or df.empty:
        return {"inserted": 0, "skipped": 0, "bars_insertable": 0}

    # Pastikan index WIB-aware sebelum cek duplikasi & insert
    df_wib = _df_index_to_wib(df)  # <<< changed: gunakan WIB-aware index
    df2 = df_wib.dropna(subset=["open", "high", "low", "close"], how="all")
    if df2.empty:
        return {"inserted": 0, "skipped": int(len(df_wib.index)), "bars_insertable": 0}

    exist = _existing_ts_set(db, symbol, interval, list(df2.index))

    rows, skipped = [], 0
    for ts, row in df2.iterrows():
        ts_py = ts.to_pydatetime()  # tz-aware (WIB)
        if ts_py in exist:
            skipped += 1
            continue
        rows.append({
            "symbol": symbol,
            "ts": ts_py,  # disimpan sebagai timestamptz dengan zona WIB
            "interval": interval,
            "open": None if pd.isna(row.get("open")) else float(row.get("open")),
            "high": None if pd.isna(row.get("high")) else float(row.get("high")),
            "low":  None if pd.isna(row.get("low"))  else float(row.get("low")),
            "close":None if pd.isna(row.get("close")) else float(row.get("close")),
            "volume":None if pd.isna(row.get("volume")) else float(row.get("volume")),
        })

    if not rows:
        return {"inserted": 0, "skipped": skipped, "bars_insertable": 0}

    ins = pg_insert(m.StockPrice.__table__).values(rows)
    db.execute(ins.on_conflict_do_nothing(index_elements=["symbol", "ts", "interval"]))
    db.commit()
    return {"inserted": len(rows), "skipped": skipped, "bars_insertable": len(rows) + skipped}

def _gap_single_covers(db: Session, symbol: str, interval: str, sdate: date_cls, edate: date_cls) -> bool:
    if sdate is None or edate is None:
        return False
    stmt = (
        select(m.PriceGap)
        .where(
            m.PriceGap.symbol == symbol,
            m.PriceGap.interval == interval,
            m.PriceGap.start_date <= sdate,
            m.PriceGap.end_date >= edate,
            )
        .limit(1)
    )
    row = db.execute(stmt).first()
    return bool(row)

def _insert_price_gap(db: Session, symbol: str, interval: str, sdate: date_cls, edate: date_cls) -> None:
    if sdate is None or edate is None:
        return
    if edate < sdate:
        sdate, edate = edate, sdate
    ins = pg_insert(m.PriceGap.__table__).values(
        symbol=symbol,
        interval=interval,
        start_date=sdate,
        end_date=edate,
    ).on_conflict_do_nothing(
        index_elements=["symbol", "interval", "start_date", "end_date"]
    )
    db.execute(ins)
    db.commit()

def fetch_prices_if_needed(
        db: Session,
        symbol: str,
        interval: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fetch OHLCV dari yfinance untuk interval native lalu UPSERT ke DB.
    Idempotent (ON CONFLICT DO NOTHING).
    Menggunakan price_gaps untuk meminimalkan fetch kosong.
    """
    yf_sym = resolve_yf_symbol(symbol, "JK")

    if interval not in NATIVE_INTERVALS:
        return {
            "inserted": 0, "skipped": 0, "fetched_rows": 0, "bars_insertable": 0,
            "no_data": True,
            "note": f"interval_not_native:{interval}",
            "reason": "interval_not_native",
            "vendor_used": yf_sym,
        }

    if not _intraday_window_ok(interval, start, end):
        return {
            "inserted": 0, "skipped": 0, "fetched_rows": 0, "bars_insertable": 0,
            "no_data": True,
            "note": "out_of_intraday_window",
            "reason": "out_of_intraday_window",
            "vendor_used": yf_sym,
        }

    start_c, end_c, in_range, _ = _clamp_to_window(interval, start, end)
    if not in_range:
        return {
            "inserted": 0, "skipped": 0, "fetched_rows": 0, "bars_insertable": 0,
            "no_data": True,
            "note": "out_of_window",
            "reason": "out_of_window",
            "vendor_used": yf_sym,
        }

    sdate, edate = _normalize_req_range(interval, start_c, end_c)
    if sdate and edate and _gap_single_covers(db, symbol, interval, sdate, edate):
        return {
            "inserted": 0, "skipped": 0, "fetched_rows": 0, "bars_insertable": 0,
            "no_data": True,
            "note": "price_gaps_cover",
            "reason": "price_gaps_cover",
            "vendor_used": yf_sym,
        }

    dl_kwargs = _build_dl_kwargs(yf_sym, interval, start_c, end_c)

    try:
        df_raw = _with_retry(lambda: yf.download(**dl_kwargs), tries=3)
        df = _normalize_yf_df(df_raw)
        fetched_rows_raw = 0 if (df_raw is None or getattr(df_raw, "empty", True)) else int(getattr(df_raw, "shape", [0])[0] or 0)

        if df is None or df.empty:
            if sdate and edate:
                try:
                    _insert_price_gap(db, symbol, interval, sdate, edate)
                except Exception:
                    db.rollback()
            note = _maybe_intraday_note(interval) or "no_data"
            return {
                "inserted": 0, "skipped": 0, "fetched_rows": fetched_rows_raw, "bars_insertable": 0,
                "no_data": True,
                "note": note,
                "reason": "empty-fetch",
                "vendor_used": yf_sym,
            }

        up = _upsert_prices(db, symbol, interval, df)

        return {
            "inserted": int(up.get("inserted", 0)),
            "skipped": int(up.get("skipped", 0)),
            "bars_insertable": int(up.get("bars_insertable", 0)),
            "fetched_rows": int(df.shape[0]),
            "no_data": False,
            "note": _maybe_intraday_note(interval),
            "vendor_used": yf_sym,
        }

    except Exception as e:
        db.rollback()
        if sdate and edate:
            try:
                _insert_price_gap(db, symbol, interval, sdate, edate)
            except Exception:
                db.rollback()
        return {
            "inserted": 0, "skipped": 0, "fetched_rows": 0, "bars_insertable": 0,
            "no_data": True,
            "error": str(e),
            "note": _maybe_intraday_note(interval),
            "reason": "exception",
            "vendor_used": yf_sym,
        }
