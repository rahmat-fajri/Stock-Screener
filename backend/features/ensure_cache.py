# backend/features/ensure_cache.py
from __future__ import annotations

import json
import os
import math
import logging
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, List, Tuple

# === TZ (WIB) ===
from zoneinfo import ZoneInfo
TZ_NAME = os.getenv("EXCHANGE_TZ", "Asia/Jakarta")
WIB = ZoneInfo(TZ_NAME)

log = logging.getLogger("features.ensure_cache")


# === Optional deps (tidak memaksa) ===
try:
    from sqlalchemy.orm import Session as _Session  # type: ignore
except Exception:  # pragma: no cover
    _Session = object  # sentinel

try:
    # ORM models (jika tersedia)
    from backend.db import models as m  # type: ignore
except Exception:  # pragma: no cover
    m = None  # type: ignore

try:
    # Engine indikator (optional)
    from backend.screener.engine import (
        load_prices_df,
        compute_indicators,
        default_indicator_config,
    )  # type: ignore
    _HAS_ENGINE = True
except Exception:  # pragma: no cover
    load_prices_df = compute_indicators = default_indicator_config = None  # type: ignore
    _HAS_ENGINE = False


# =====================================================================================
# Bars-per-day helper
# =====================================================================================

_BPD_MAP = {
    "1d": 1,
    "4h": 6,    # (~jam dagang IDX terbatas, estimasi konservatif)
    "1h": 24,   # gunakan estimasi harian generik (aman untuk kalkulasi margin)
    "60m": 24,
    "30m": 48,
    "15m": 96,
    "10m": 144,
    "5m": 288,
}


def _bars_per_day(interval: str) -> int:
    iv = (interval or "").lower()
    return _BPD_MAP.get(iv, 24 if (iv.endswith("m") or iv.endswith("h")) else 1)


def _bar_span_seconds(iv: str) -> int:
    iv = (iv or "").lower()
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
    return 3600


def _to_wib(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).astimezone(WIB)
    return dt.astimezone(WIB)


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _now_wib() -> datetime:
    return datetime.now(WIB)


# =====================================================================================
# Introspeksi kolom/PK aman
# =====================================================================================

def _model_has_attr(model, colname: str) -> bool:
    try:
        return hasattr(model, colname)
    except Exception:
        return False


def _table_has_col(model, colname: str) -> bool:
    try:
        table = getattr(model, "__table__", None)
        if table is None:
            return False
        return colname in table.columns.keys()
    except Exception:
        return False


def _feature_pk_cols() -> List[str]:
    if m is None or not hasattr(m, "FeatureCache"):
        return []
    try:
        return [c.name for c in m.FeatureCache.__table__.primary_key.columns]  # type: ignore[attr-defined]
    except Exception:
        # fallback umum bila introspeksi gagal
        guess: List[str] = []
        for k in ("symbol", "interval", "params_hash", "start_ts", "end_ts"):
            try:
                if hasattr(m.FeatureCache, k):  # type: ignore
                    guess.append(k)
            except Exception:
                pass
        return guess


# =====================================================================================
# Query helper: max ts di StockPrice & FeatureCache
# =====================================================================================

def _max_price_ts(db, symbol: str, interval: str) -> Optional[datetime]:
    """Ambil max(ts) dari StockPrice (aware). Aman bila tabel tidak ada."""
    if db is None or m is None or not hasattr(m, "StockPrice"):
        return None
    try:
        from sqlalchemy import func, select  # local import to avoid hard dep
        q = select(func.max(m.StockPrice.ts)).where(
            m.StockPrice.symbol == symbol,
            m.StockPrice.interval == interval,
            )
        ts = db.execute(q).scalar()
        return ts  # bisa None / aware
    except Exception:  # pragma: no cover
        return None


def _max_feature_ts(db, symbol: str, interval: str, params_hash: Optional[str]) -> Optional[datetime]:
    """
    Ambil max(end_ts) dari FeatureCache (aware) untuk kombinasi symbol/interval[/params_hash].
    Jika skema tidak punya params_hash → filter hanya symbol+interval.
    """
    if db is None or m is None or not hasattr(m, "FeatureCache"):
        return None
    try:
        from sqlalchemy import func, select, and_
        conds = [m.FeatureCache.symbol == symbol, m.FeatureCache.interval == interval]  # type: ignore[attr-defined]
        if params_hash is not None and _table_has_col(m.FeatureCache, "params_hash"):  # type: ignore[arg-type]
            conds.append(m.FeatureCache.params_hash == params_hash)  # type: ignore[attr-defined]
        q = select(func.max(m.FeatureCache.end_ts)).where(and_(*conds))  # type: ignore[attr-defined]
        return db.execute(q).scalar()
    except Exception:  # pragma: no cover
        return None


def _approx_start_ts(end_ts: datetime, interval: str, lookback_bars: int) -> datetime:
    bpd = max(1, _bars_per_day(interval))
    days = int(math.ceil(lookback_bars / bpd * 1.25)) + 2  # margin 25% + 2 hari (selaras bulk)
    return end_ts - timedelta(days=days)


# =====================================================================================
# Stable hash untuk params_json → params_hash
# =====================================================================================

def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, datetime):
        # simpan bentuk ISO agar konsisten
        return obj.astimezone(timezone.utc).isoformat()
    # fallback: biarkan tipe primitif / str(obj)
    try:
        json.dumps(obj)
        return obj
    except Exception:
        return str(obj)


def _stable_hash_from_dict(d: Dict[str, Any]) -> str:
    payload = _jsonable(d or {})
    s = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _build_params_fingerprint(
        *,
        symbol: str,
        interval: str,
        compute_subset: bool,
) -> Tuple[Dict[str, Any], str]:
    """
    Bangun jejak 'params_json' yang stabil untuk FeatureCache.
    - Jika engine tersedia → sertakan default_indicator_config() (dibersihkan).
    - Kalau engine tidak ada, tetap isi dengan meta minimal agar hash stabil.
    """
    base: Dict[str, Any] = {
        "symbol": symbol.upper(),
        "interval": interval,
        "engine_present": bool(_HAS_ENGINE),
        "compute_subset": bool(compute_subset),
        "schema_ver": "v1",
    }
    if _HAS_ENGINE and default_indicator_config:
        try:
            cfg = default_indicator_config()  # type: ignore
            base["indicator_config"] = _jsonable(cfg)
        except Exception:
            base["indicator_config"] = {"_error": "default_indicator_config_failed"}
    params_hash = _stable_hash_from_dict(base)
    return base, params_hash


# =====================================================================================
# Filesystem marker (meta.json)
# =====================================================================================

def _save_meta_fs(
        base_dir: str,
        symbol: str,
        interval: str,
        start_ts: datetime,
        end_ts: datetime,
        extra: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Tulis marker meta JSON ke filesystem untuk transparansi (best-effort)."""
    try:
        path = os.path.join(base_dir, symbol.upper(), interval)
        _ensure_dir(path)
        meta_path = os.path.join(path, "meta.json")
        payload = {
            "symbol": symbol.upper(),
            "interval": interval,
            "start_ts": _to_wib(start_ts).isoformat(),
            "end_ts": _to_wib(end_ts).isoformat(),
            "built_at": _now_wib().isoformat(timespec="seconds"),
        }
        if isinstance(extra, dict):
            payload.update(extra)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return meta_path
    except Exception as e:  # pragma: no cover
        log.debug("skip writing meta.json for %s %s: %s", symbol, interval, e)
        return None


# =====================================================================================
# Upsert ke FeatureCache
# =====================================================================================

def _insert_or_update_feature_row(
        db,
        symbol: str,
        interval: str,
        start_ts: datetime,
        end_ts: datetime,
        *,
        nrows: Optional[int],
        path: Optional[str],
        params_json: Dict[str, Any],
        params_hash: str,
) -> None:
    """
    Upsert baris FeatureCache.
    - Mengisi params_hash (wajib bila kolom bagian dari PK) → menghindari SAWarning.
    - Menangani kolom NOT NULL n_rows → selalu diisi (pakai nrows atau 0).
    - Hanya menyentuh kolom yang ada di model.
    - Insert: set created_at/built_at bila ada; Update: set updated_at bila ada.
    """
    if db is None or m is None or not hasattr(m, "FeatureCache"):
        return

    # Siapkan payload kolom yang ada
    row_kwargs: Dict[str, Any] = {}

    # Kunci & kolom minimal
    if _model_has_attr(m.FeatureCache, "symbol"):  # type: ignore[arg-type]
        row_kwargs["symbol"] = symbol.upper()
    if _model_has_attr(m.FeatureCache, "interval"):  # type: ignore[arg-type]
        row_kwargs["interval"] = interval
    if _table_has_col(m.FeatureCache, "params_hash"):  # type: ignore[arg-type]
        row_kwargs["params_hash"] = params_hash

    # Waktu (disimpan sesuai tz dari start_ts/end_ts; keduanya sudah tz-aware WIB)
    if _model_has_attr(m.FeatureCache, "start_ts"):  # type: ignore[arg-type]
        row_kwargs["start_ts"] = start_ts
    if _model_has_attr(m.FeatureCache, "end_ts"):  # type: ignore[arg-type]
        row_kwargs["end_ts"] = end_ts

    # Opsional: params_json
    if _table_has_col(m.FeatureCache, "params_json"):  # type: ignore[arg-type]
        row_kwargs["params_json"] = params_json

    # n_rows: NOT NULL di DDL → pastikan selalu diisi
    n_rows_val = 0 if nrows is None else int(nrows)
    if _model_has_attr(m.FeatureCache, "n_rows"):  # type: ignore[arg-type]
        row_kwargs["n_rows"] = n_rows_val
    elif _model_has_attr(m.FeatureCache, "nrows"):  # fallback bila model lama
        row_kwargs["nrows"] = n_rows_val

    # path (opsional)
    if path and _model_has_attr(m.FeatureCache, "path"):  # type: ignore[arg-type]
        row_kwargs["path"] = path

    # Cek keberadaan existing via PK
    pk_cols = _feature_pk_cols()
    exists_row = None
    try:
        if pk_cols:
            from sqlalchemy import and_, select
            conds = []
            for k in pk_cols:
                if k in row_kwargs:
                    conds.append(getattr(m.FeatureCache, k) == row_kwargs[k])  # type: ignore[attr-defined]
            if conds:
                q = select(m.FeatureCache).where(and_(*conds)).limit(1)  # type: ignore[attr-defined]
                exists_row = db.execute(q).scalars().first()
    except Exception:
        exists_row = None

    now_utc = datetime.now(timezone.utc)

    if exists_row is None:
        # INSERT
        try:
            if _model_has_attr(m.FeatureCache, "created_at"):  # type: ignore[arg-type]
                row_kwargs["created_at"] = now_utc
            if _model_has_attr(m.FeatureCache, "built_at"):  # type: ignore[arg-type]
                row_kwargs["built_at"] = now_utc
            if _model_has_attr(m.FeatureCache, "updated_at"):  # type: ignore[arg-type]
                row_kwargs["updated_at"] = now_utc

            obj = m.FeatureCache(**row_kwargs)  # type: ignore
            db.add(obj)
            db.commit()
        except Exception as e:
            try:
                db.rollback()
            except Exception:
                pass
            log.debug("FeatureCache insert skipped for %s %s: %s", symbol, interval, e)
    else:
        # UPDATE ringan
        try:
            if _model_has_attr(m.FeatureCache, "start_ts"):  # type: ignore[arg-type]
                exists_row.start_ts = row_kwargs.get("start_ts", exists_row.start_ts)
            if _model_has_attr(m.FeatureCache, "end_ts"):  # type: ignore[arg-type]
                exists_row.end_ts = row_kwargs.get("end_ts", exists_row.end_ts)
            if _table_has_col(m.FeatureCache, "params_json"):  # type: ignore[arg-type]
                exists_row.params_json = row_kwargs.get(
                    "params_json",
                    getattr(exists_row, "params_json", None),
                )
            # update n_rows / nrows
            if _model_has_attr(m.FeatureCache, "n_rows"):  # type: ignore[arg-type]
                exists_row.n_rows = n_rows_val
            elif _model_has_attr(m.FeatureCache, "nrows"):  # type: ignore[arg-type]
                exists_row.nrows = n_rows_val
            if path and _model_has_attr(m.FeatureCache, "path"):  # type: ignore[arg-type]
                exists_row.path = path
            if _model_has_attr(m.FeatureCache, "updated_at"):  # type: ignore[arg-type]
                exists_row.updated_at = now_utc

            db.commit()
        except Exception as e:
            try:
                db.rollback()
            except Exception:
                pass
            log.debug("FeatureCache update skipped for %s %s: %s", symbol, interval, e)


# =====================================================================================
# Public API: ensure_feature_cache
# =====================================================================================

def ensure_feature_cache(
        *,
        # --- Superset signature (kompatibel dgn pemanggil di bulk.py & core.py) ---
        db: Optional[_Session] = None,
        symbol: str,
        interval: str,
        lookback_bars: int = 600,

        # variasi argumen lama/baru:
        runtime: Optional[Dict[str, Any]] = None,
        incremental: Optional[Dict[str, Any] | bool] = None,
        feature_cache_dir: Optional[str] = None,   # jalur langsung (variasi lama)
        incremental_enabled: Optional[bool] = None,  # variasi lama
        only_delta: Optional[bool] = None,           # variasi lama
        end_ts: Optional[datetime] = None,           # variasi bulk.py

        # absorb argumen tak dikenal supaya forward-compatible
        **_ignored,
) -> None:
    """
    Ensure/refresh feature cache (marker FS + (opsional) baris FeatureCache di DB) secara delta-aware.

    - Selalu mengisi params_hash bila kolomnya ada (menghindari SAWarning PK null).
    - Selalu mengisi n_rows (NOT NULL di DDL; pakai len(df) atau 0).
    - Tidak raise exception fatal; aman untuk dipanggil paralel.
    """
    symbol = str(symbol).upper().strip()
    interval = str(interval).strip()

    # ----- Normalisasi runtime & dir -----
    rt = dict(runtime or {})
    cache_dir = str(rt.get("feature_cache_dir") or feature_cache_dir or ".cache/feature_cache")
    compute_subset = bool(rt.get("compute_subset", True))

    # ----- Normalisasi incremental flags -----
    if isinstance(incremental, dict):
        inc_enabled = bool(incremental.get("enabled", True))
        inc_only_delta = bool(incremental.get("only_delta", False))
    elif isinstance(incremental, bool):
        inc_enabled = incremental
        inc_only_delta = False
    else:
        inc_enabled = True if incremental_enabled is None else bool(incremental_enabled)
        inc_only_delta = bool(only_delta)

    # ----- Tentukan end_ts target -----
    eff_end = end_ts
    if eff_end is None:
        # Idealnya pakai max(price.ts) agar sinkron dengan ketersediaan data
        last_px = _max_price_ts(db, symbol, interval)
        eff_end = last_px or _now_wib()
    # pastikan aware WIB (untuk perbandingan/log); DB tetap menyimpan tz-aware
    if eff_end.tzinfo is None:
        eff_end = eff_end.replace(tzinfo=timezone.utc).astimezone(WIB)
    else:
        eff_end = eff_end.astimezone(WIB)

    # ----- Siapkan fingerprint/params_hash (wajib bila kolom ada) -----
    params_json, params_hash = _build_params_fingerprint(
        symbol=symbol,
        interval=interval,
        compute_subset=compute_subset,
    )
    has_params_hash_col = bool(
        m is not None and hasattr(m, "FeatureCache") and _table_has_col(m.FeatureCache, "params_hash")
    )

    # ----- Cek last_feature_ts untuk delta short-circuit -----
    last_feat = _max_feature_ts(
        db,
        symbol,
        interval,
        params_hash if has_params_hash_col else None,
    )
    if last_feat is not None:
        if last_feat.tzinfo is None:
            last_feat = last_feat.replace(tzinfo=timezone.utc).astimezone(WIB)
        else:
            last_feat = last_feat.astimezone(WIB)

    # Hardening 1: skip jika tidak ada bar baru walau only_delta=False
    if last_feat is not None:
        if eff_end <= last_feat:
            log.info(
                "[ensure_feature_cache] %s %s no new bars; skip ensure (end<=last_feature)",
                symbol,
                interval,
            )
            return
        # Hardening 2: toleransi < 1 bar waktu
        if (eff_end - last_feat).total_seconds() < _bar_span_seconds(interval):
            log.info(
                "[ensure_feature_cache] %s %s up-to-date (Δ<1 bar); skip ensure",
                symbol,
                interval,
            )
            return

    # Hardening 3: jika only_delta=True dan last_feat ada & sudah up-to-date → skip
    if inc_enabled and inc_only_delta and last_feat is not None:
        if eff_end <= last_feat:
            log.info(
                "[ensure_feature_cache] %s %s up-to-date (end<=last_feature, only_delta); skip",
                symbol,
                interval,
            )
            return

    # ----- Hitung start_ts aproksimasi dari lookback_bars -----
    start_ts = _approx_start_ts(eff_end, interval, int(lookback_bars or 600))

    # ===== Optional warm-up (jika engine tersedia) =====
    nrows_used: Optional[int] = None
    if _HAS_ENGINE and db is not None:
        try:
            end_str = eff_end.date().isoformat()
            # safety: lookback minimal 400 bar
            lb = max(400, int(lookback_bars or 600))
            df = load_prices_df(db, symbol, interval, end_date=end_str, lookback_bars=lb)  # type: ignore
            if df is not None and not df.empty:
                nrows_used = int(len(df))
                # compute indicators (subset bila diizinkan)
                try:
                    icfg = default_indicator_config()  # type: ignore
                    cache_ctx = {"symbol": symbol, "interval": interval, "phase": "ensure"}
                    try:
                        compute_indicators(
                            df,
                            icfg,
                            compute_subset=compute_subset,
                            cache_ctx=cache_ctx,
                        )  # type: ignore
                    except TypeError:
                        compute_indicators(df, icfg)  # type: ignore
                except Exception:
                    # Tidak kritikal untuk ensure
                    pass
        except Exception:
            # Jangan gagalkan ensure
            pass

    # ===== Tulis marker FS (best-effort) =====
    meta_path = _save_meta_fs(
        cache_dir,
        symbol,
        interval,
        start_ts,
        eff_end,
        extra={
            "compute_subset": compute_subset,
            "incremental": {"enabled": inc_enabled, "only_delta": inc_only_delta},
            "params_hash": params_hash,
        },
    )

    # ===== Upsert ringan ke DB (best effort, mengisi params_hash & n_rows) =====
    try:
        _insert_or_update_feature_row(
            db,
            symbol,
            interval,
            start_ts,
            eff_end,
            nrows=nrows_used,
            path=meta_path,
            params_json=params_json,
            params_hash=params_hash,
        )
    except Exception:
        # Sudah di-handle di dalam; jangan raise
        pass

    log.info(
        "[ensure_feature_cache] ensured %s %s up to %s (subset=%s, delta_only=%s)",
        symbol,
        interval,
        eff_end.isoformat(timespec="seconds"),
        bool(compute_subset),
        bool(inc_only_delta),
    )
