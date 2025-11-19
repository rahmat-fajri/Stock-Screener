# backend/db/presets_dao.py
from __future__ import annotations

import os
import math
from decimal import Decimal
from typing import Any, Iterable, Optional, Dict, Tuple, List
from datetime import datetime
from zoneinfo import ZoneInfo

from sqlalchemy import select, and_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session
from sqlalchemy.exc import ProgrammingError, IntegrityError

from backend.db import models as m

# =========================
# TZ (WIB)
# =========================
TZ_NAME = os.getenv("EXCHANGE_TZ", "Asia/Jakarta")
WIB = ZoneInfo(TZ_NAME)

def _now_wib() -> datetime:
    return datetime.now(WIB)

# =========================
# Helpers & Normalization
# =========================
WILDCARD = "*"

def _nz(x: Optional[str]) -> Optional[str]:
    """Treat empty string as None; normalize whitespace."""
    if x is None:
        return None
    s = str(x).strip()
    return s if s else None

def _wild_or_value(x: Optional[str]) -> str:
    """
    Convert None/'' to '*' to match DB schema where symbol/interval are NOT NULL.
    """
    s = _nz(x)
    return s if s is not None else WILDCARD

def _copy_dict(d: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Shallow copy a dict; return {} if None."""
    return dict(d or {})

def _table_has_col(model, colname: str) -> bool:
    """
    Check declarative table columns safely (better than hasattr on hybrid/property).
    """
    try:
        return colname in getattr(model, "__table__").columns.keys()
    except Exception:
        return False

# ---------- JSON sanitizer (hindari NaN/Inf/numpy/Decimal/tipe aneh) ----------
def _json_sanitize(x: Any):
    if x is None:
        return None
    if isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return float(x)
    if isinstance(x, Decimal):
        f = float(x)
        return None if (math.isnan(f) or math.isinf(f)) else f
    try:
        import numpy as np  # type: ignore
        if isinstance(x, (np.floating, np.integer)):
            f = float(x)
            return None if (math.isnan(f) or math.isinf(f)) else f
        if isinstance(x, (np.bool_,)):
            return bool(x)
    except Exception:
        pass
    if isinstance(x, dict):
        return {str(k): _json_sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_sanitize(v) for v in x]
    # fallback: stringify tipe yang tidak JSON serializable (mis. Enum, Timestamp)
    try:
        return str(x)
    except Exception:
        return None

# -------------------------
# Per-regime naming helpers
# -------------------------
def _normalize_regime(regime: Optional[str]) -> str:
    """
    Normalisasi label regime menjadi 'TREND' | 'RANGE' | 'VOLATILE' | 'UNK'
    """
    if not regime:
        return "UNK"
    r = str(regime).strip().upper()
    if r in ("TREND", "RANGE", "VOLATILE"):
        return r
    return "UNK"

def make_per_regime_preset_name(base_name: str, regime: Optional[str]) -> str:
    """
    Format: Base@REG-<LABEL>
    """
    base = (base_name or "").strip()
    if not base:
        base = "Preset"
    r = _normalize_regime(regime)
    return f"{base}@REG-{r}"

def _extract_row_regime(row: Dict[str, Any]) -> Optional[str]:
    """
    Ambil regime dari row .top jika ada (regime/label/current_regime/regime_label).
    Atau dari metrics_json/meta bila tersedia.
    """
    for k in ("regime", "label", "current_regime", "regime_label"):
        if k in row and row[k]:
            return str(row[k])
    metrics = row.get("metrics") or row.get("metrics_json") or {}
    if isinstance(metrics, dict):
        for k in ("regime", "label", "current_regime", "regime_label"):
            v = metrics.get(k)
            if v:
                return str(v)
    return None

# =========================
# Queries (with wildcard)
# =========================
def load_effective_preset(
        db: Session,
        preset_name: str,
        symbol: str | None,
        interval: str | None,
) -> dict | None:
    """
    Resolusi paling spesifik → global (menggunakan wildcard '*'):
      (sym,itv) → (sym,'*') → ('*',itv) → ('*','*')

    MENGEMBALIKAN HANYA params_json (kompatibel versi lama).
    Jika Anda butuh group choices juga, gunakan:
      load_effective_preset_with_meta(...)
    """
    preset_name = str(preset_name).strip()
    sym = _wild_or_value(symbol)
    itv = _wild_or_value(interval)

    candidates: List[Tuple[str, str]] = [
        (sym, itv),
        (sym, WILDCARD),
        (WILDCARD, itv),
        (WILDCARD, WILDCARD),
    ]

    for s, i in candidates:
        conds = [
            m.IndicatorPresetCurrent.preset_name == preset_name,
            m.IndicatorPresetCurrent.symbol == s,
            m.IndicatorPresetCurrent.interval == i,
            ]
        q = select(m.IndicatorPresetCurrent.params_json).where(and_(*conds)).limit(1)
        row = db.execute(q).scalar_one_or_none()
        if row is not None:
            return _copy_dict(row)

    return None


def load_effective_preset_with_meta(
        db: Session,
        preset_name: str,
        symbol: str | None,
        interval: str | None,
) -> Tuple[dict | None, dict | None]:
    """
    Versi 'meta' yang juga mengembalikan group_choices_json bila tersedia.

    Return:
      (params_json | None, group_choices_json | None)

    Aman untuk skema lama: jika kolom tidak ada → group_choices_json = None.
    """
    preset_name = str(preset_name).strip()
    sym = _wild_or_value(symbol)
    itv = _wild_or_value(interval)

    has_gc = _table_has_col(m.IndicatorPresetCurrent, "group_choices_json")

    candidates: List[Tuple[str, str]] = [
        (sym, itv),
        (sym, WILDCARD),
        (WILDCARD, itv),
        (WILDCARD, WILDCARD),
    ]

    for s, i in candidates:
        conds = [
            m.IndicatorPresetCurrent.preset_name == preset_name,
            m.IndicatorPresetCurrent.symbol == s,
            m.IndicatorPresetCurrent.interval == i,
            ]
        if has_gc:
            q = select(
                m.IndicatorPresetCurrent.params_json,
                m.IndicatorPresetCurrent.group_choices_json,
            ).where(and_(*conds)).limit(1)
            row = db.execute(q).one_or_none()
            if row:
                params = _copy_dict(row[0])
                group_choices = _copy_dict(row[1])
                return params, group_choices
        else:
            q = select(m.IndicatorPresetCurrent.params_json).where(and_(*conds)).limit(1)
            row = db.execute(q).scalar_one_or_none()
            if row is not None:
                return _copy_dict(row), None

    return None, None

# =========================
# Mutations (UPSERT)
# =========================
def upsert_indicator_preset(
        db: Session,
        *,
        preset_name: str,
        params_json: dict,
        symbol: str | None = None,
        interval: str | None = None,
        source: str | None = None,
        author: str | None = None,
        group_choices_json: Optional[dict] = None,
) -> None:
    """
    UPSERT ke 'current' + append ke 'versions' (audit trail).
    - Menyimpan params_json (map indikator → params) — disanitasi agar JSON-safe.
    - Wildcard '*' dipakai saat symbol/interval tidak diisi (NOT NULL schema).
    - Bila kolom tersedia, juga menyimpan group_choices_json (mis. {"trend":"HMA", ...})
    Tidak melakukan commit; biarkan layer pemanggil yang commit.
    """
    if not preset_name:
        raise ValueError("preset_name wajib diisi")
    if not isinstance(params_json, dict):
        raise ValueError("params_json harus dict")

    # JSON-sanitize untuk mencegah NaN/Inf/numpy/Decimal
    payload_params = _json_sanitize(params_json)
    payload_choices = _json_sanitize(group_choices_json) if group_choices_json else None

    preset_name = str(preset_name).strip()
    sym = _wild_or_value(symbol)
    itv = _wild_or_value(interval)

    # dukungan kolom opsional
    has_gc_current   = _table_has_col(m.IndicatorPresetCurrent,  "group_choices_json")
    has_cj_current   = _table_has_col(m.IndicatorPresetCurrent,  "choices_json")
    has_gc_version   = _table_has_col(m.IndicatorPresetVersion, "group_choices_json")
    has_cj_version   = _table_has_col(m.IndicatorPresetVersion, "choices_json")
    has_created_curr = _table_has_col(m.IndicatorPresetCurrent,  "created_at")
    has_updated_curr = _table_has_col(m.IndicatorPresetCurrent,  "updated_at")
    has_created_ver  = _table_has_col(m.IndicatorPresetVersion, "created_at")

    # ----------------------
    # UPSERT current
    # ----------------------
    ins_vals: Dict[str, Any] = dict(
        preset_name=preset_name,
        symbol=sym,
        interval=itv,
        params_json=payload_params,
        source=source,
    )
    if has_gc_current and payload_choices is not None:
        ins_vals["group_choices_json"] = payload_choices
    if has_cj_current and payload_choices is not None:
        ins_vals["choices_json"] = payload_choices  # back-compat
    if has_created_curr:
        ins_vals["created_at"] = _now_wib()
    if has_updated_curr:
        ins_vals["updated_at"] = _now_wib()

    ins = pg_insert(m.IndicatorPresetCurrent).values(**ins_vals)

    set_dict: Dict[str, Any] = {
        "params_json": ins.excluded.params_json,
        "source": ins.excluded.source,
    }
    if has_gc_current and payload_choices is not None:
        set_dict["group_choices_json"] = ins.excluded.group_choices_json
    if has_cj_current and payload_choices is not None:
        set_dict["choices_json"] = ins.excluded.choices_json
    if has_updated_curr:
        set_dict["updated_at"] = _now_wib()  # sentuh updated_at saat UPDATE

    on_conflict = ins.on_conflict_do_update(
        index_elements=[
            m.IndicatorPresetCurrent.preset_name,
            m.IndicatorPresetCurrent.symbol,
            m.IndicatorPresetCurrent.interval,
        ],
        set_=set_dict,
    )
    db.execute(on_conflict)

    # ----------------------
    # Append versi (audit)
    # ----------------------
    ver_vals: Dict[str, Any] = dict(
        preset_name=preset_name,
        symbol=sym,
        interval=itv,
        params_json=payload_params,
        source=source,
        author=author,
    )
    if has_gc_version and payload_choices is not None:
        ver_vals["group_choices_json"] = payload_choices
    if has_cj_version and payload_choices is not None:
        ver_vals["choices_json"] = payload_choices  # back-compat
    if has_created_ver:
        ver_vals["created_at"] = _now_wib()

    try:
        db.add(m.IndicatorPresetVersion(**ver_vals))
    except (ProgrammingError, IntegrityError):
        # fallback jika skema lama tidak mengenal kolom ekstra
        ver_vals.pop("group_choices_json", None)
        ver_vals.pop("choices_json", None)
        ver_vals.pop("created_at", None)
        db.add(m.IndicatorPresetVersion(**ver_vals))

def bulk_upsert_indicator_presets(
        db: Session,
        rows: Iterable[dict[str, Any]],
        *,
        source: str | None = None,
        author: str | None = None,
) -> None:
    """
    Lakukan upsert banyak baris.
    Field opsional di tiap baris:
      - preset_name (wajib)
      - params_json (wajib)
      - symbol, interval, source, author
      - group_choices_json (opsional)
    """
    for r in rows or []:
        try:
            pname = r.get("preset_name")
            params = r.get("params_json")
            if not pname or not isinstance(params, dict):
                continue
            upsert_indicator_preset(
                db,
                preset_name=str(pname),
                params_json=params,
                symbol=r.get("symbol"),
                interval=r.get("interval"),
                source=r.get("source", source),
                author=r.get("author", author),
                group_choices_json=r.get("group_choices_json"),
            )
        except Exception as e:
            # fail-soft satu baris
            print(f"[presets][WARN] bulk upsert skip: {type(e).__name__}: {e}")
            continue

# =====================================================
# Convenience untuk endpoint publish_from_opt (WFO)
# =====================================================
def bulk_upsert_indicator_presets_from_opt_top(
        db: Session,
        *,
        top_rows: Iterable[dict[str, Any]],
        base_preset_name: str,
        run_id: str | None = None,
        per_regime: bool = False,
        default_author: str | None = None,
) -> int:
    """
    Publikasikan preset dari ringkasan best per-pair.
    - Membaca field umum: 'params', 'symbol', 'interval',
      [opsional] 'group_choices_json', 'regime'.
    - Bila per_regime=True → nama preset: Base@REG-<LABEL>; else base_preset_name.
    - Source otomatis 'opt:<run_id>' bila run_id diberikan.
    - Return: jumlah baris berhasil di-submit (commit di layer pemanggil).
    """
    if not base_preset_name:
        raise ValueError("base_preset_name wajib diisi")

    saved = 0
    src = f"opt:{run_id}" if run_id else None

    for r in top_rows or []:
        params = r.get("params")
        if not isinstance(params, dict):
            continue

        sym = r.get("symbol")
        itv = r.get("interval")
        gcj = r.get("group_choices_json")

        # tentukan nama preset
        pname = base_preset_name
        if per_regime:
            reg = _extract_row_regime(r)
            pname = make_per_regime_preset_name(base_preset_name, reg)

        try:
            upsert_indicator_preset(
                db,
                preset_name=pname,
                params_json=params,
                symbol=sym,
                interval=itv,
                source=src,
                author=default_author,
                group_choices_json=gcj,
            )
            saved += 1
        except Exception as e:
            print(f"[publish][WARN] upsert failed for {sym}/{itv}: {type(e).__name__}: {e}")
            continue

    return saved

# =====================================================
# NEW: Adaptor yang dicari tasks.py saat publish fallback
#      (dipanggil per-row OptResult fold==0)
# =====================================================
def _resolve_preset_name(base_name: str, *, per_regime: bool, extra: Optional[dict]) -> str:
    """Tentukan final preset name (per-regime atau base saja)."""
    if not per_regime:
        return (base_name or "Preset").strip() or "Preset"
    regime = _extract_row_regime({"metrics": extra or {}})  # baca dari metrics jika ada
    return make_per_regime_preset_name(base_name, regime)

def upsert_preset_from_opt_result(
        *,
        db_factory,
        symbol: str,
        interval: str,
        params: Dict[str, Any],
        preset_name: str,
        per_regime: bool = False,
        mode: Optional[str] = None,
        choices: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Dipanggil per OptResult row (fold==0) oleh tasks.py fallback.
    - Membuat/menimpa preset di IndicatorPresetCurrent + append versi.
    - Nama preset bisa per-regime (Base@REG-<LABEL>) jika per_regime=True.
    - 'choices' akan disimpan sebagai group_choices_json bila kolom tersedia.
    - Commit dilakukan di sini.
    """
    final_name = _resolve_preset_name(preset_name, per_regime=per_regime, extra=extra)
    s: Session = db_factory()
    try:
        upsert_indicator_preset(
            s,
            preset_name=final_name,
            params_json=_copy_dict(params),
            symbol=symbol,
            interval=interval,
            source=f"opt:{mode or 'wfo'}",
            author=None,
            group_choices_json=_copy_dict(choices) if choices else None,
        )
        s.commit()
        return {"ok": True, "preset_name": final_name, "symbol": symbol, "interval": interval}
    except Exception as e:
        s.rollback()
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "preset_name": final_name, "symbol": symbol, "interval": interval}
    finally:
        try:
            s.close()
        except Exception:
            pass

def upsert_preset_for_pair(
        *,
        db_factory,
        symbol: str,
        interval: str,
        params: Dict[str, Any],
        preset_name: str,
        per_regime: bool = False,
        mode: Optional[str] = None,
        choices: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Alias kompatibel ke upsert_preset_from_opt_result (dipanggil oleh tasks.py)."""
    return upsert_preset_from_opt_result(
        db_factory=db_factory,
        symbol=symbol,
        interval=interval,
        params=params,
        preset_name=preset_name,
        per_regime=per_regime,
        mode=mode,
        choices=choices,
        extra=extra,
    )

def save_preset_from_opt(
        *,
        db_factory,
        symbol: str,
        interval: str,
        params: Dict[str, Any],
        preset_name: str,
        per_regime: bool = False,
        mode: Optional[str] = None,
        choices: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Alias kompatibel ke upsert_preset_from_opt_result (dipanggil oleh tasks.py)."""
    return upsert_preset_from_opt_result(
        db_factory=db_factory,
        symbol=symbol,
        interval=interval,
        params=params,
        preset_name=preset_name,
        per_regime=per_regime,
        mode=mode,
        choices=choices,
        extra=extra,
    )

# =====================================================
# (Opsional) util publish dari OptResult tabel langsung
# =====================================================
def publish_opt_results_rows(
        *,
        db: Session,
        rows: Iterable[m.OptResult],
        preset_name: str,
        per_regime: bool = False,
        default_author: Optional[str] = None,
) -> int:
    """
    Utility kalau ingin mem-publish langsung dari ORM rows.
    Tidak dipakai oleh tasks.py saat ini, tapi berguna untuk endpoint manual.
    """
    saved = 0
    for r in rows or []:
        try:
            params = dict(r.params_json or {})
            if not params:
                continue
            choices = dict(r.choices_json or {}) if hasattr(r, "choices_json") else None
            extra = dict(r.metrics_json or {}) if hasattr(r, "metrics_json") else None
            name = _resolve_preset_name(preset_name, per_regime=per_regime, extra=extra)
            upsert_indicator_preset(
                db,
                preset_name=name,
                params_json=params,
                symbol=r.symbol,
                interval=r.interval,
                source="opt:manual",
                author=default_author,
                group_choices_json=choices,
            )
            saved += 1
        except Exception as e:
            print(f"[publish][WARN] publish_opt_results_rows skip {r.symbol}/{r.interval}: {e}")
            continue
    return saved

__all__ = [
    # queries
    "load_effective_preset",
    "load_effective_preset_with_meta",
    # mutations
    "upsert_indicator_preset",
    "bulk_upsert_indicator_presets",
    "bulk_upsert_indicator_presets_from_opt_top",
    # publish adaptors expected by tasks.py
    "upsert_preset_from_opt_result",
    "upsert_preset_for_pair",
    "save_preset_from_opt",
    # optional util
    "publish_opt_results_rows",
    # helpers
    "make_per_regime_preset_name",
]
