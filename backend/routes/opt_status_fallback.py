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


def _safe_int(val: Any, default: int = 0) -> int:
    """Konversi ke int dengan fallback."""
    try:
        if val is None:
            return default
        return int(val)
    except Exception:
        return default


def _row_to_status(row: m.OptRun) -> Dict[str, Any]:
    """
    Bangun payload status dari baris OptRun.

    - Tetap kompatibel dengan struktur lama (pair_done, pair_total, last_best, tops, body).
    - Tambahan:
        * progress_full: seluruh progress dict (kecil, tanpa best/big metrics).
        * workers: info worker (running/idle/total/queue) bila tersedia.
        * trials: info trials (done/total) bila tersedia.
        * field flatten:
            - trial_done, trial_total
            - workers_running, workers_idle, workers_total, workers_queue
            - eta_sec (ETA global, kalau ada)
    """
    metrics: Dict[str, Any] = dict(row.metrics_json or {})
    progress: Dict[str, Any] = dict(metrics.get("progress") or {})

    # --- Pairs progress (kompatibel dengan lama + format baru) ---
    pairs = progress.get("pairs") or {}
    pair_done = _safe_int(
        progress.get("pair_done")
        or pairs.get("done")
        or pairs.get("completed"),
        default=0,
        )
    pair_total = _safe_int(
        progress.get("pair_total")
        or pairs.get("total")
        or pairs.get("n_pairs"),
        default=0,
        )

    # --- Trials progress (baru) ---
    trials = progress.get("trials") or {}
    trial_done = _safe_int(
        progress.get("trial_done")
        or trials.get("done")
        or trials.get("completed")
        or trials.get("n_done"),
        default=0,
        )
    trial_total = _safe_int(
        progress.get("trial_total")
        or trials.get("total")
        or trials.get("n_trials"),
        default=0,
        )

    # --- Workers info (baru) ---
    # Prefer progress["workers"], fallback ke metrics["workers"] jika ada
    workers = (progress.get("workers") or metrics.get("workers") or {}) or {}
    workers_running = _safe_int(
        workers.get("running")
        or workers.get("active")
        or workers.get("busy"),
        default=0,
        )
    workers_idle = _safe_int(
        workers.get("idle")
        or workers.get("free"),
        default=0,
        )
    workers_total = _safe_int(
        workers.get("total")
        or (workers_running + workers_idle)
        or workers.get("n_workers"),
        default=workers_running + workers_idle,
        )
    workers_queue = _safe_int(
        workers.get("queue")
        or workers.get("pending")
        or workers.get("in_queue"),
        default=0,
        )

    # --- ETA (kalau ada, bisa di progress atau metrics.runtime) ---
    eta_sec = None
    if "eta_sec" in progress:
        eta_sec = progress.get("eta_sec")
    elif isinstance(metrics.get("runtime"), dict) and "eta_sec" in metrics["runtime"]:
        eta_sec = metrics["runtime"].get("eta_sec")

    payload: Dict[str, Any] = {
        "run_id": row.run_id,
        "status": (row.status or "unknown"),
        # lama (tetap dipertahankan)
        "pair_done": pair_done,
        "pair_total": pair_total,
        "started_at": _to_iso_wib(row.started_at),
        "updated_at": _to_iso_wib(row.updated_at),
        "ended_at": _to_iso_wib(getattr(row, "ended_at", None)),
        # baru: trials & workers (flatten)
        "trial_done": trial_done,
        "trial_total": trial_total,
        "workers_running": workers_running,
        "workers_idle": workers_idle,
        "workers_total": workers_total,
        "workers_queue": workers_queue,
    }

    # ETA hanya dikirim kalau angka (supaya UI bisa langsung pakai)
    if isinstance(eta_sec, (int, float)):
        payload["eta_sec"] = float(eta_sec)

    # --- Info tambahan kecil & aman untuk UI / debug ---
    if "last_best" in metrics:
        payload["last_best"] = metrics.get("last_best")
    if "tops" in metrics:
        payload["tops"] = metrics.get("tops")

    # expose progress baru, tapi hanya bagian yang kecil
    if progress:
        payload["progress_full"] = progress

    # expose workers/trials raw untuk UI yang butuh detail
    if workers:
        payload["workers"] = workers
    if trials:
        payload["trials"] = trials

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
