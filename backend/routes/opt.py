# backend/routes/opt.py
from __future__ import annotations

import os
import json
import uuid
import time
import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, Optional, List, Union

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Auto builder untuk search space (SoT: backend/screener/indicators.py)
# - Mendukung input list (lama) maupun dict per-grup (baru)
from backend.screener.indicators import (
    build_search_space_from_indicators,
    get_catalog as ind_get_catalog,
)

# ============================================================
# Redis (SSE state store)
# ============================================================
REDIS_URL = os.getenv("REDIS_URL") or os.getenv("CELERY_BROKER_URL") or "redis://redis:6379/0"
_redis = None
try:
    import redis  # type: ignore
    _redis = redis.from_url(REDIS_URL, decode_responses=True)
except Exception:
    _redis = None


# --- Keys/Channels (selaras dengan tasks.py) ---
def _chan(run_id: str) -> str:
    # channel SSE untuk publish/listen progress
    return f"opt:events:{run_id}"


def _cancel_key(run_id: str) -> str:
    # flag cancel yang dihormati worker
    return f"opt:cancel:{run_id}"


def _taskid_key(run_id: str) -> str:
    # mapping run_id -> celery task id (untuk revoke)
    return f"opt:taskid:{run_id}"


# Simpan body untuk resume/publish/audit
def _run_key(run_id: str, suffix: str) -> str:
    return f"opt:run:{run_id}:{suffix}"


def _pub_event(run_id: str, event: Dict[str, Any]) -> None:
    if _redis is None:
        return
    try:
        _redis.publish(_chan(run_id), json.dumps(event))
    except Exception:
        pass


def _save_body(run_id: str, body: Dict[str, Any]) -> None:
    if _redis is None:
        return
    try:
        _redis.set(_run_key(run_id, "body"), json.dumps(body))
    except Exception:
        pass


def _load_body(run_id: str) -> Optional[Dict[str, Any]]:
    if _redis is None:
        return None
    raw = _redis.get(_run_key(run_id, "body"))
    return json.loads(raw) if raw else None


def _set_cancel(run_id: str) -> None:
    if _redis is None:
        return
    try:
        # TTL 24 jam agar otomatis bersih
        _redis.setex(_cancel_key(run_id), 24 * 3600, "1")
    except Exception:
        pass


def _get_task_id(run_id: str) -> Optional[str]:
    """Ambil task_id yang dipetakan oleh worker (atau router) ke run_id."""
    if _redis is None:
        return None
    try:
        return _redis.get(_taskid_key(run_id))
    except Exception:
        return None


# ============================================================
# Utilities
# ============================================================
def _json_hash(obj: Any) -> str:
    """
    Hash deterministik untuk dict/list/primitive agar bisa dipakai sebagai signature
    (mis. space_hash, indicators_hash). Menggunakan JSON sort_keys.
    """
    try:
        s = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        s = str(obj)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _utc_iso(dt: Optional[datetime] = None) -> str:
    dt2 = dt or datetime.now(timezone.utc)
    return dt2.replace(microsecond=0).isoformat()


# ============================================================
# Runtime safeguards: clamp & guard max_workers
# ============================================================
try:
    _CPU_COUNT = os.cpu_count() or 1
except Exception:
    _CPU_COUNT = 1

# Env override untuk limit maksimal worker per-run (opsional)
# Misal: export WFO_MAX_WORKERS=4
_WFO_MAX_WORKERS_ENV = os.getenv("WFO_MAX_WORKERS", "").strip()
try:
    _WFO_MAX_WORKERS_ENV_INT: Optional[int] = int(_WFO_MAX_WORKERS_ENV) if _WFO_MAX_WORKERS_ENV else None
except Exception:
    _WFO_MAX_WORKERS_ENV_INT = None

# Default & hard cap
_WFO_DEFAULT_MAX_WORKERS = 4          # default soft-limit per run
_WFO_HARD_MAX_WORKERS = 32           # batas keras (safety, walau env minta besar)


def _clamp_max_workers(runtime: Dict[str, Any]) -> int:
    """
    Clamp runtime['max_workers'] ke batas aman:
    - minimal 1
    - maksimal: min(WFO_MAX_WORKERS env / CPU / default / hard cap)
    """
    raw = runtime.get("max_workers", 1)
    try:
        n = int(raw)
    except Exception:
        n = 1

    if n <= 0:
        n = 1

    # Hitung limit efektif
    # 1) Jika ada env WFO_MAX_WORKERS → pakai itu (dengan hard cap)
    # 2) Kalau tidak, limit = min(cpu_count, default)
    if _WFO_MAX_WORKERS_ENV_INT is not None and _WFO_MAX_WORKERS_ENV_INT > 0:
        limit = _WFO_MAX_WORKERS_ENV_INT
    else:
        # jangan otomatis paksa semua core; default min(cpu, 4)
        limit = min(max(1, _CPU_COUNT), _WFO_DEFAULT_MAX_WORKERS)

    # Pastikan tidak melebihi hard cap
    if limit > _WFO_HARD_MAX_WORKERS:
        limit = _WFO_HARD_MAX_WORKERS

    if n > limit:
        n = limit

    runtime["max_workers"] = n
    return n


# ============================================================
# Pydantic models (V2 only, clean)
# ============================================================
class WFOCV(BaseModel):
    scheme: str = "rolling"        # "rolling" | "expanding"
    folds: int = 4
    step_days: int = 20
    window_days: Optional[int] = None


class WFOSearch(BaseModel):
    # Mode dasar
    type: str = "adaptive"
    # >>> n_trials opsional agar core bisa default per-mode (swing/intraday/scalping)
    n_trials: Optional[int] = None
    seed: Optional[int] = 42
    timeout_sec: Optional[int] = None

    # ====== Hybrid/Advanced knobs (passthrough ke worker/core) ======
    # Contoh didukung worker: "", "fast", "deep", "hybrid" (lainnya → single-stage)
    strategy: str = "vanilla"
    stage_a_trials: Optional[int] = None   # budget tahap A (pilih kombinasi choices)
    stage_b_trials: Optional[int] = None   # budget tahap B (finetune param continuous)
    top_k_combos: Optional[int] = None     # K kandidat kombinasi terbaik untuk lanjut B

    # Bias untuk pemilihan kategori (*.choice)
    eps_choice: Optional[float] = None     # ε-greedy rate untuk eksplorasi choice baru (0..1)
    # Priors bobot kategori per grup
    priors: Optional[Dict[str, Dict[str, float]]] = None

    # Opsi bootstrap dari histori
    bootstrap_from_history: Optional[bool] = None

    # ====== Penalti min trades (opsional) ======
    min_trades: Optional[int] = 6
    min_trades_penalty: Optional[float] = 0.07

    # ====== Multi-Objective Light (opsional) ======
    # Jika True, worker dapat mengembalikan vektor (pf, winrate, -max_dd)
    multi_objective: Optional[bool] = None


class WFOObjective(BaseModel):
    # ★ weights opsional → bila None, core.objective() pakai default per-mode
    weights: Optional[Dict[str, float]] = None
    dd_penalty: Optional[float] = None
    pf_bonus: float = 0.05


class WFOPublish(BaseModel):
    preset_name: Optional[str] = None  # jika ingin auto publish di worker
    per_regime: bool = False


class WFORuntime(BaseModel):
    ensure_fetch_before_wfo: bool = True
    feature_cache_dir: Optional[str] = ".cache/feature_cache"
    max_workers: int = 1  # ⚠️ akan di-clamp di router via _clamp_max_workers
    lookback_bars: int = 600
    cache_prices: bool = True
    save_opt_results: bool = True
    log_every_pct: int = 5
    # ★ agar engine bisa melakukan subset komputasi indikator
    compute_subset: bool = True


class WFOIncremental(BaseModel):
    enabled: bool = True
    allow_backfill_days: int = 90
    hard_rebuild_if_catalog_major_changed: bool = True
    # Tambahan flag untuk kontrol ketat delta-only (dipakai UI & core)
    only_delta: Optional[bool] = None
    reject_full_rebuild: Optional[bool] = None


class WFOBodyV2(BaseModel):
    # Multi-pair
    symbols: List[str]
    intervals: List[str]
    # >>> mode dipakai core untuk default n_trials & weights objective
    mode: str = "swing"

    # Optional date clamp (router tidak memaksakan; core membuat folds)
    start: Optional[str] = None
    end: Optional[str] = None

    # CV & search
    cv: WFOCV = WFOCV()
    search: WFOSearch = WFOSearch()
    objective: WFOObjective = WFOObjective()
    publish: Optional[WFOPublish] = WFOPublish()
    runtime: WFORuntime = WFORuntime()
    incremental: WFOIncremental = WFOIncremental()

    # Advanced
    combos: Optional[List[List[str]]] = None
    space_meta: Dict[str, Any] = Field(default_factory=dict)
    max_combos: int = 12

    # ===== Pilihan indikator dari UI =====
    # Kompat lama: list indikator flat
    # Desain baru: multi-select per grup → dict {"trend":[...], "momentum":[...], ...}
    indicators: Optional[Union[List[str], Dict[str, List[str]]]] = None
    # (opsional) jika UI mengirim dengan nama khusus
    indicators_by_group: Optional[Dict[str, List[str]]] = None


# ============================================================
# Celery task (core-based only; no legacy path)
# ============================================================
_task_start = None
try:
    from backend.tasks import task_start_wfo  # type: ignore
    _task_start = task_start_wfo
except Exception:
    _task_start = None


# ============================================================
# Router
# ============================================================
router = APIRouter(prefix="/api/v1/opt", tags=["opt"])


@router.get("/catalog")
def catalog() -> Dict[str, Any]:
    """
    Katalog indikator (versi, groups, items) dari SoT indicators.py
    """
    return ind_get_catalog()


@router.post("/wfo/start")
def start_wfo(body: WFOBodyV2) -> Dict[str, Any]:
    """
    Start WFO/OPT (clean V2)

    Catatan:
    - Jika 'space_meta' kosong, router akan membangun otomatis dari pilihan UI
      via build_search_space_from_indicators(...).
    - Field hybrid/advanced di 'search' diteruskan apa adanya (passthrough).
    - Dengan n_trials=None & weights=None, core akan menerapkan default per-mode.
    - runtime.max_workers dari UI akan di-clamp ke batas aman (_clamp_max_workers).
    """
    if _task_start is None:
        raise HTTPException(status_code=500, detail="Core-based Celery task not available")

    run_id = str(uuid.uuid4())

    # Normalisasi body → dict
    body_dict: Dict[str, Any] = body.model_dump()

    # ======== Clamp max_workers (guard dari UI) ========
    runtime_cfg = body_dict.get("runtime") or {}
    _clamp_max_workers(runtime_cfg)
    body_dict["runtime"] = runtime_cfg

    # ======== Normalisasi pilihan indikator dari UI ========
    # Prioritas: indicators_by_group (baru) → indicators (bisa dict/list)
    selected_by_group: Optional[Dict[str, List[str]]] = None
    if isinstance(body_dict.get("indicators_by_group"), dict):
        selected_by_group = {k: list(v or []) for k, v in body_dict["indicators_by_group"].items()}
    else:
        inds = body_dict.get("indicators")
        if isinstance(inds, dict):
            selected_by_group = {k: list(v or []) for k, v in inds.items()}
        else:
            selected_by_group = None

    # Jika space_meta kosong → bangun otomatis dari pilihan UI
    if not body_dict.get("space_meta"):
        selected = selected_by_group if selected_by_group is not None else body_dict.get("indicators")
        body_dict["space_meta"] = build_search_space_from_indicators(selected)

    # Simpan pilihan per-grup untuk audit/logging (optional)
    if selected_by_group is not None:
        body_dict["selected_by_group"] = selected_by_group

    # ======== Tambahkan metadata untuk incremental/resume/publish deterministik ========
    catalog = ind_get_catalog() or {}
    catalog_version = catalog.get("version") or catalog.get("generated_at") or "unknown"
    # Indicators hash: hash dari pilihan user (by_group jika ada, else flat list), bukan dari space_meta
    indicators_hash = _json_hash(selected_by_group if selected_by_group is not None else body_dict.get("indicators"))
    # Space hash: hash dari space_meta final (yang akan dipakai engine)
    space_hash = _json_hash(body_dict.get("space_meta") or {})

    meta_block = {
        "created_at": _utc_iso(),
        "catalog_version": catalog_version,
        "space_hash": space_hash,
        "indicators_hash": indicators_hash,
        "api_version": "v2",
        "mode": body_dict.get("mode"),
    }
    # sisipkan ke body → bisa dipakai worker untuk validasi delta-only
    body_dict.setdefault("meta", {}).update(meta_block)

    # Persist request body untuk resume/publish
    _save_body(run_id, body_dict)

    # Publikasi status awal (SSE)
    _pub_event(run_id, {"type": "status", "status": "queued", "run_id": run_id})

    try:
        async_result = _task_start.delay(run_id, body_dict)  # core path (payload V2 apa adanya)

        # Router juga memetakan run_id → task_id (agar tersedia segera, sebelum worker sempat set)
        if _redis is not None:
            try:
                _redis.set(_taskid_key(run_id), async_result.id)
            except Exception:
                pass

        # Ambil task_id dari Redis (jika worker sudah overwrite), fallback ke async_result.id
        tid = _get_task_id(run_id) or async_result.id

        # Sertakan path SSE agar klien mudah subscribe
        return {
            "run_id": run_id,
            "task_id": tid,
            "status": "queued",
            "via": "celery(core)",
            "sse": f"/api/v1/opt/runs/{run_id}/events",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Celery enqueue failed: {e}")


@router.post("/runs/{run_id}/resume")
def resume_run(run_id: str) -> Dict[str, Any]:
    """
    Resume WFO run dengan body yang sama (diambil dari Redis).
    - Body lama akan tetap di-clamp ulang untuk max_workers (jaga safety)
    """
    if _task_start is None:
        raise HTTPException(status_code=500, detail="Core-based Celery task not available")

    body_json = _load_body(run_id)
    if not body_json:
        raise HTTPException(status_code=404, detail="run body not found; cannot resume")

    # Clamp max_workers juga untuk run lama (supaya mengikuti limit terbaru)
    if isinstance(body_json, dict):
        runtime_cfg = body_json.get("runtime") or {}
        _clamp_max_workers(runtime_cfg)
        body_json["runtime"] = runtime_cfg
        # Simpan ulang agar resume berikutnya pakai nilai yang sudah aman
        _save_body(run_id, body_json)

    try:
        # Re-enqueue dengan body identik → worker wajib meng-handle resume/incremental
        async_result = _task_start.delay(run_id, body_json)  # core path

        # Simpan task_id baru (re-queued)
        if _redis is not None:
            try:
                _redis.set(_taskid_key(run_id), async_result.id)
            except Exception:
                pass

        # Broadcast status re-queued
        _pub_event(run_id, {"type": "status", "status": "re-queued", "run_id": run_id})

        tid = _get_task_id(run_id) or async_result.id

        return {
            "run_id": run_id,
            "task_id": tid,
            "status": "re-queued",
            "via": "celery(core)",
            "sse": f"/api/v1/opt/runs/{run_id}/events",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Celery enqueue failed: {e}")


@router.get("/runs/{run_id}/events")
def events(run_id: str):
    """
    SSE endpoint untuk men-stream progress/event dari worker.
    - Memakai redis pubsub non-blocking (get_message(timeout=1.0))
    - Mengirim heartbeat 'ping' tiap ~15s dan 'retry' hint agar auto-reconnect klien stabil.
    """
    if _redis is None:
        raise HTTPException(status_code=500, detail="Redis not available for SSE")

    chan = _chan(run_id)
    pubsub = _redis.pubsub(ignore_subscribe_messages=True)
    pubsub.subscribe(chan)

    def stream():
        # Handshake + retry hint (2s)
        yield "event: hello\ndata: {}\n\n"
        yield "retry: 2000\n\n"
        last_ping = time.time()

        try:
            while True:
                msg = pubsub.get_message(timeout=1.0)
                now = time.time()

                if msg and msg.get("type") == "message":
                    data = msg.get("data")
                    # Payload dari worker sudah berupa JSON-string; kirim apa adanya
                    yield f"data: {data}\n\n"

                # Heartbeat tiap ~15 detik
                if now - last_ping >= 15:
                    yield "event: ping\ndata: {}\n\n"
                    last_ping = now
        finally:
            try:
                pubsub.unsubscribe(chan)
                pubsub.close()
            except Exception:
                pass

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str) -> Dict[str, Any]:
    """
    Set cancel-flag; worker akan menghentikan proses dengan rapi.
    Juga mencoba revoke task-id (best-effort) bila tersedia.
    """
    _set_cancel(run_id)
    try:
        from backend.tasks import revoke_run  # type: ignore
        return revoke_run(run_id, terminate=True)
    except Exception:
        return {"run_id": run_id, "status": "cancel_flag_set"}


# ============= Utilities: audit/resume helpers =============
@router.get("/runs/{run_id}/body")
def get_run_body(run_id: str) -> Dict[str, Any]:
    """
    Mengambil body (payload) yang disimpan untuk run_id ini.
    Berguna untuk audit, resume, atau publish ulang (manual).
    """
    b = _load_body(run_id)
    if not b:
        raise HTTPException(status_code=404, detail="run body not found")
    return {"run_id": run_id, "body": b}


@router.get("/runs/{run_id}/task")
def get_run_task(run_id: str) -> Dict[str, Any]:
    """
    Mendapatkan Celery task id yang terkait dengan run_id (jika ada).
    """
    tid = _get_task_id(run_id)
    return {"run_id": run_id, "task_id": tid}
