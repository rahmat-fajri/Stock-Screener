# backend/routes/opt_status_fallback.py
from __future__ import annotations

import os
from typing import Any, Dict, Optional
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db.session import get_db
from backend.db import models as m

router = APIRouter(prefix="/api/v1", tags=["opt", "status"])

# TZ konsisten proyek (WIB)
TZ_NAME = os.getenv("EXCHANGE_TZ", "Asia/Jakarta")
WIB = ZoneInfo(TZ_NAME)


def _to_iso_wib(dt: Optional[datetime]) -> Optional[str]:
    """Konversi datetime ke ISO string WIB (seconds precision)."""
    if dt is None:
        return None
    try:
        if dt.tzinfo is None:
            # Asumsikan WIB bila naive (defensif agar konsisten tampilan)
            dt = dt.replace(tzinfo=WIB)
        else:
            dt = dt.astimezone(WIB)
        return dt.isoformat(timespec="seconds")
    except Exception:
        # fallback aman
        try:
            return dt.isoformat()
        except Exception:
            return None


def _row_to_status(row: m.OptRun) -> Dict[str, Any]:
    """Bangun payload status dari baris OptRun."""
    metrics = dict(row.metrics_json or {})
    progress = dict(metrics.get("progress") or {})

    pair_done = int(progress.get("pair_done", 0) or 0)
    pair_total = int(progress.get("pair_total", 0) or 0)

    payload: Dict[str, Any] = {
        "run_id": row.run_id,
        "status": (row.status or "unknown"),
        "pair_done": pair_done,
        "pair_total": pair_total,
        "started_at": _to_iso_wib(row.started_at),
        "updated_at": _to_iso_wib(row.updated_at),
        "ended_at": _to_iso_wib(getattr(row, "ended_at", None)),
    }

    # Info tambahan yang berguna untuk UI / debug (aman & kecil)
    if "last_best" in metrics:
        payload["last_best"] = metrics.get("last_best")
    if "tops" in metrics:
        payload["tops"] = metrics.get("tops")

    # Jika skema menyimpan body request di kolom params_json (seperti di tasks.py)
    if hasattr(row, "params_json") and row.params_json:
        # Jangan besar-besar — biarkan apa adanya (UI bisa pilih gunakan/abaikan)
        payload["body"] = row.params_json

    return payload


def _get_status_by_run_id(db: Session, run_id: str) -> Dict[str, Any]:
    q = select(m.OptRun).where(m.OptRun.run_id == str(run_id)).limit(1)
    row = db.execute(q).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"run_id '{run_id}' not found")
    return _row_to_status(row)


# === Aliases: semua memantulkan hasil akhir dari DB ===

@router.get("/opt/run/{run_id}")
def get_opt_run_status(run_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return _get_status_by_run_id(db, run_id)


@router.get("/opt/runs/{run_id}")
def get_opt_runs_status(run_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return _get_status_by_run_id(db, run_id)


@router.get("/opt/status/{run_id}")
def get_opt_status(run_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return _get_status_by_run_id(db, run_id)
