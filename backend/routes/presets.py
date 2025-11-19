# backend/routes/presets.py
from __future__ import annotations
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import select, func, delete

# Session & Models (ikuti pola import proyek)
from backend.db.session import get_db
from backend.db import models as m

# DAO resmi preset (DB-first)
from backend.db.presets_dao import (
    load_effective_preset,
    upsert_indicator_preset,
    bulk_upsert_indicator_presets,
)

router = APIRouter(prefix="/api/v1", tags=["presets"])


# =========================
# Pydantic payloads
# =========================
class PresetCreate(BaseModel):
    """
    Payload minimal yang dipakai frontend:
      {
        "name": "swing-calibrated",
        "profiles": {
            "BBCA|1d": {...},
            "PGEO|4h": {...},
            ...
        },
        "notes": "optional"
      }
    """
    name: str = Field(min_length=1)
    profiles: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    notes: Optional[str] = None


# =========================
# Helpers
# =========================
def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _parse_prof_key(key: str) -> tuple[str, str]:
    """
    key: "SYMB|interval" -> ("SYMB","interval")
    Valid interval: {"1d","4h","1h","15m","10m","5m"}
    """
    try:
        sym, iv = key.split("|", 1)
        sym = sym.strip().upper()
        iv = iv.strip()
        if iv not in {"1d", "4h", "1h", "15m", "10m", "5m"}:
            raise ValueError("invalid interval")
        if not sym:
            raise ValueError("empty symbol")
        return sym, iv
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid profile key: '{key}' (expected 'SYMB|interval')")


# =========================
# Endpoints
# =========================
@router.get("/presets")
def list_presets(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Kembalikan daftar preset yang tersedia.
    Bentuk respons mengikuti ekspektasi frontend: {"items":[{...}]}

    Minimal tiap item berisi:
      - name
      - total_profiles
      - updated_at (ISO)
    """
    # Ambil unique preset_name dari table current
    if not hasattr(m, "IndicatorPresetCurrent"):
        # Jika migrasi belum dibuat
        raise HTTPException(status_code=500, detail="Preset tables are not initialized")

    t = m.IndicatorPresetCurrent.__table__
    stmt = (
        select(
            t.c.preset_name.label("name"),
            func.count().label("total_profiles"),
            func.max(t.c.updated_at).label("updated_at"),
        )
        .group_by(t.c.preset_name)
        .order_by(t.c.preset_name.asc())
    )
    rows = db.execute(stmt).all()

    items: List[Dict[str, Any]] = []
    for name, total, updated in rows:
        items.append({
            "name": name,
            "total_profiles": int(total or 0),
            "updated_at": (updated or _now_utc()).isoformat(),
        })
    return {"items": items}


@router.get("/presets/{name}")
def get_preset_detail(name: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Detail preset menjadi bentuk:
      {"name": "...", "profiles": {"SYMB|interval": {params...}, ...}}
    """
    if not hasattr(m, "IndicatorPresetCurrent"):
        raise HTTPException(status_code=500, detail="Preset tables are not initialized")

    t = m.IndicatorPresetCurrent.__table__
    stmt = (
        select(t.c.symbol, t.c.interval, t.c.params_json)
        .where(t.c.preset_name == name)
        .order_by(t.c.symbol.nulls_last().asc(), t.c.interval.nulls_last().asc())
    )
    rows = db.execute(stmt).all()
    if not rows:
        # Tetap 404 agar UI bisa handle tidak ditemukan
        raise HTTPException(status_code=404, detail="Preset not found")

    profiles: Dict[str, Dict[str, Any]] = {}
    for sym, iv, params in rows:
        # Hanya materialkan profile yang spesifik (symbol & interval tidak None)
        if sym and iv:
            profiles[f"{sym}|{iv}"] = dict(params or {})
    return {"name": name, "profiles": profiles}


@router.post("/presets")
def create_or_update_preset(body: PresetCreate, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Simpan/replace preset secara transaksional:
      - Setiap entry "SYMB|interval" → UPSERT (preset_name, symbol, interval)
      - Tambahkan jejak ke indicator_presets_versions (handled di DAO)
    """
    if not body.profiles:
        raise HTTPException(status_code=400, detail="profiles is required and must be non-empty")

    rows = []
    for k, params in (body.profiles or {}).items():
        sym, iv = _parse_prof_key(k)
        if not isinstance(params, dict):
            raise HTTPException(status_code=400, detail=f"Invalid params for '{k}': must be object")
        rows.append({
            "preset_name": body.name,
            "symbol": sym,
            "interval": iv,
            "params_json": params,
        })

    # Satu transaksi untuk seluruh batch
    bulk_upsert_indicator_presets(
        db,
        rows,
        source="manual" if not body.notes else "manual:notes",
        author=None,
    )
    db.commit()

    return {"ok": True, "name": body.name, "upserted": len(rows)}


@router.delete("/presets/{name}")
def delete_preset(
        name: str = Path(..., min_length=1),
        db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Hapus semua profile pada preset 'name' dari tabel current.
    (Versi/riwayat tidak dihapus — tetap sebagai audit trail.)
    """
    if not hasattr(m, "IndicatorPresetCurrent"):
        raise HTTPException(status_code=500, detail="Preset tables are not initialized")

    t = m.IndicatorPresetCurrent.__table__
    res = db.execute(delete(t).where(t.c.preset_name == name))
    db.commit()

    if getattr(res, "rowcount", 0) == 0:
        raise HTTPException(status_code=404, detail="Preset not found")

    return {"ok": True, "deleted": name}
