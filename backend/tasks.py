# backend/tasks.py
from __future__ import annotations

import os
import json
import uuid
import math
import traceback
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import defaultdict
from decimal import Decimal

from celery import Celery, current_task, group, chord
from celery.exceptions import SoftTimeLimitExceeded

# DB & Models
from backend.db.session import SessionLocal  # gunakan factory dari backend/db/session.py
from sqlalchemy import select
from backend.db import models as m

# Core WFO
from backend.opt.core import (
    CVConfig,
    ObjectiveConfig,
    RuntimeConfig,
    IncrementalConfig,  # IncrementalConfig opsional
    make_folds,
    suggest_params,
    evaluate_pair,
    objective,
    run_pair_study,
    build_space_from_indicators,  # delegasi ke builder indikator (mendukung per-grup)
)

# Redis (SSE + cancel flag + incremental state)
try:
    import redis  # type: ignore
except Exception:
    redis = None  # type: ignore

# =====================================================================================
# Celery setup
# =====================================================================================

BROKER_URL = os.environ.get("CELERY_BROKER_URL", "redis://redis:6379/0")
RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", "redis://redis:6379/1")

celery_app = Celery("screener", broker=BROKER_URL, backend=RESULT_BACKEND)
celery_app.conf.update(
    task_soft_time_limit=6 * 60 * 60,  # 6 jam soft
    task_time_limit=(6 * 60 * 60) + 300,  # +5 menit hard
)


def _db():
    return SessionLocal()


# =====================================================================================
# MODE PROFILES (selaras dengan engine.py)
# =====================================================================================

MODE_DEFAULT = "intraday"

MODE_PROFILES: Dict[str, Dict[str, Any]] = {
    "swing": {
        "min_rr": 1.5,
        "tp_mode": "atr",
        "tp_atr": 1.8,
        "sl_atr": 1.0,
        "max_hold": 72,
        "lookback_bars": 1000,
        "adx_min": 20.0,
        "vol_z_min": 0.0,
    },
    "intraday": {
        "min_rr": 1.0,
        "tp_mode": "atr",
        "tp_atr": 1.4,
        "sl_atr": 0.8,
        "max_hold": 24,
        "lookback_bars": 700,
        "adx_min": 18.0,
        "vol_z_min": -0.2,
    },
    "scalping": {
        "min_rr": 0.7,
        "tp_mode": "atr",
        "tp_atr": 1.0,
        "sl_atr": 0.6,
        "max_hold": 8,
        "lookback_bars": 400,
        "adx_min": 14.0,
        "vol_z_min": -0.5,
    },
}


def _mode_profile(mode: Optional[str]) -> Dict[str, Any]:
    mde = (mode or "").strip().lower()
    if mde not in MODE_PROFILES:
        mde = MODE_DEFAULT
    return MODE_PROFILES[mde]


# =====================================================================================
# Safe converters (anti-None / anti-invalid)
# =====================================================================================

def _to_int(x: Any, default: int) -> int:
    try:
        if x is None:
            return int(default)
        return int(x)
    except Exception:
        return int(default)


def _to_float(x: Any, default: float) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def _to_opt_int(x: Any) -> Optional[int]:
    """Coba konversi ke int, bila gagal/None → None (untuk field opsional)."""
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


# =====================================================================================
# WIB time helpers
# =====================================================================================

TZ_WIB = ZoneInfo(os.getenv("EXCHANGE_TZ", "Asia/Jakarta"))


def _now_wib() -> datetime:
    """Timestamp tz-aware Asia/Jakarta untuk semua penyimpanan waktu."""
    return datetime.now(TZ_WIB)


# =====================================================================================
# JSON sanitizer (hindari NaN/Inf/numpy/Decimal) — sinkron dengan presets_dao
# =====================================================================================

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

    try:
        return str(x)
    except Exception:
        return None


# =====================================================================================
# SSE Publisher & Cancel Flag (via Redis) + Incremental Pair State
# =====================================================================================

def _redis_client():
    if redis is None:
        return None
    try:
        return redis.StrictRedis.from_url(BROKER_URL, decode_responses=True)
    except Exception:
        return None


_R = _redis_client()


def _chan(run_id: str) -> str:
    return f"opt:events:{run_id}"


def _pub(run_id: str, payload: Dict[str, Any]) -> None:
    if _R is None:
        return
    try:
        _R.publish(_chan(run_id), json.dumps(payload, default=str))
    except Exception:
        pass


def _cancel_key(run_id: str) -> str:
    return f"opt:cancel:{run_id}"


def set_cancel_flag(run_id: str, val: bool = True) -> None:
    if _R is None:
        return
    try:
        if val:
            _R.setex(_cancel_key(run_id), 24 * 3600, "1")
        else:
            _R.delete(_cancel_key(run_id))
    except Exception:
        pass


def is_cancelled(run_id: str) -> bool:
    if _R is None:
        return False
    try:
        return _R.get(_cancel_key(run_id)) == "1"
    except Exception:
        return False


# mapping run_id → celery task id (opsional)
def _taskid_key(run_id: str) -> str:
    return f"opt:taskid:{run_id}"


def _set_task_id(run_id: str, tid: str) -> None:
    if _R is None:
        return
    try:
        _R.setex(_taskid_key(run_id), 24 * 3600, tid)
    except Exception:
        pass


def _get_task_id(run_id: str) -> Optional[str]:
    if _R is None:
        return None
    try:
        return _R.get(_taskid_key(run_id))
    except Exception:
        return None


# Incremental pair state (delta-only skip bila tidak ada bar baru)
def _pair_state_key(symbol: str, interval: str) -> str:
    return f"opt:pairstate:{symbol}:{interval}"


def _save_pair_state(symbol: str, interval: str, state: Dict[str, Any]) -> None:
    if _R is None:
        return
    try:
        _R.hset(
            _pair_state_key(symbol, interval),
            mapping={k: json.dumps(v, default=str) for k, v in state.items()},
        )
        _R.expire(_pair_state_key(symbol, interval), 30 * 24 * 3600)  # 30 hari
    except Exception:
        pass


def _load_pair_state(symbol: str, interval: str) -> Dict[str, Any]:
    if _R is None:
        return {}
    try:
        raw = _R.hgetall(_pair_state_key(symbol, interval))
        out: Dict[str, Any] = {}
        for k, v in (raw or {}).items():
            try:
                out[k] = json.loads(v)
            except Exception:
                out[k] = v
        return out
    except Exception:
        return {}


# =====================================================================================
# Persist Helpers
# =====================================================================================

def _ensure_run_header(db, run_id: str, body_v2: Dict[str, Any]) -> None:
    row = (
        db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
        .scalar_one_or_none()
    )

    payload = {
        "mode": str(body_v2.get("mode") or MODE_DEFAULT),
        "intervals": list(body_v2.get("intervals") or []),
        "symbols_count": len(list(body_v2.get("symbols") or [])),
        "params_json": body_v2,  # simpan body V2 apa adanya (termasuk meta)
        "metrics_json": {
            "progress": {
                "pair_done": 0,
                "pair_total": len(body_v2.get("symbols", []))
                              * len(body_v2.get("intervals", [])),
            }
        },
        "status": "running",
        "started_at": _now_wib(),
        "updated_at": _now_wib(),
    }

    if row is None:
        db.add(m.OptRun(run_id=run_id, **payload))
    else:
        for k, v in payload.items():
            setattr(row, k, v)
    db.commit()


def _update_progress(
        db, run_id: str, *, pair_done_inc: int = 1, best: Optional[Dict[str, Any]] = None
) -> None:
    row = (
        db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
        .scalar_one_or_none()
    )
    if not row:
        return

    metrics = dict(row.metrics_json or {})
    prog = dict(metrics.get("progress") or {})

    prog["pair_done"] = int(prog.get("pair_done", 0)) + int(pair_done_inc)
    prog["pair_total"] = int(prog.get("pair_total", 0))

    if best is not None:
        metrics["last_best"] = best
        tops = list(metrics.get("tops", []))
        tops.append(best)
        metrics["tops"] = tops[-50:]

    metrics["progress"] = prog
    row.metrics_json = metrics
    row.updated_at = _now_wib()
    db.commit()


def _extract_choices_from_params(params: Dict[str, Any]) -> Tuple[Dict[str, str], str]:
    """Ambil *.choice → {group: choice}, dan bentuk 'choice_str' seperti 'HMA+CMO+ATR'."""
    groups: Dict[str, str] = {}
    for k, v in (params or {}).items():
        if not isinstance(k, str):
            continue
        if k.endswith(".choice"):
            grp = k.split(".", 1)[0].strip()
            if grp:
                groups[grp] = str(v)

    if groups:
        parts = [
            groups[g]
            for g in sorted(groups.keys())
            if groups[g] not in (None, "", "None")
        ]
        choice_str = "+".join(parts) if parts else ""
    else:
        choice_str = ""

    return groups, choice_str


def _extract_choices_and_meta_from_params(
        params: Dict[str, Any],
) -> Tuple[Dict[str, str], Dict[str, Any], str]:
    groups, choice_str = _extract_choices_from_params(params)
    meta: Dict[str, Any] = {}
    for k in ("trigger_count", "trigger_logic", "tp_mode"):
        if k in (params or {}):
            meta[k] = params[k]
    return groups, meta, choice_str


def _persist_opt_results(
        db,
        run_id: str,
        symbol: str,
        interval: str,
        best_params: Dict[str, Any],
        fold_metrics: List[Dict[str, Any]],
        extra_json: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Simpan OptResult untuk fold 0..N-1, dengan JSON yang sudah bersih (sanitize).
    """
    best_params = _json_sanitize(best_params) or {}
    fold_metrics = _json_sanitize(fold_metrics) or []
    extra_json = _json_sanitize(extra_json) if extra_json is not None else None

    choices_json, choice_str = _extract_choices_from_params(best_params)

    cols = {c.name for c in m.OptResult.__table__.columns}

    for i, fm in enumerate(fold_metrics):
        rec_kwargs = dict(
            run_id=run_id,
            symbol=symbol,
            interval=interval,
            fold=i,
            params_json=best_params or {},
            metrics_json=fm or {},
            choices_json=choices_json or {},
            choice_str=choice_str or None,
        )
        if "extra_json" in cols and extra_json is not None:
            rec_kwargs["extra_json"] = extra_json

        rec = m.OptResult(**rec_kwargs)
        db.merge(rec)
    db.commit()


# =====================================================================================
# Internal helpers
# =====================================================================================

def _bars_per_day(interval: str) -> int:
    """
    Estimasi bar per hari untuk pasar IDX (jam dagang terbatas),
    agar prefetch realistis untuk intraday. Selaras dengan engine.
    """
    iv = (interval or "").lower()
    if iv in ("1d", "1day", "day", "d"):
        return 1
    if iv in ("4h", "4hr", "240m"):
        return 2  # ~2 bar 4-jam per hari
    if iv in ("1h", "60m"):
        return 6  # ~6 bar 1-jam per hari
    if iv in ("30m", "30min", "1800s"):
        return 12  # ~12 bar 30-menit per hari
    if iv in ("15m", "15min", "900s"):
        return 24  # ~24 bar 15-menit per hari
    if iv in ("5m", "5min", "300s"):
        return 72  # ~72 bar 5-menit per hari
    return 6  # default konservatif intraday


def _is_intraday(interval: str) -> bool:
    iv = (interval or "").lower()
    return iv not in ("1d", "1day", "day", "d", "1wk", "1w", "week", "wk")


def _estimate_prefetch_bars(
        interval: str, cv: CVConfig, runtime_lb: Optional[int]
) -> int:
    """
    Estimasi total bar yang perlu diprefetch (warmup + kebutuhan liputan fold).
    Jika runtime_lb diberikan → gunakan sebagai warmup agar selaras profil mode/engine.
    """
    folds_days = max(1, int(cv.folds)) * max(1, int(cv.step_days))
    if runtime_lb is not None:
        warmup_bars = int(runtime_lb)
    else:
        warmup_bars = 300 if _is_intraday(interval) else 400

    iv = (interval or "").lower()
    if iv in ("1wk", "1w", "week", "wk"):
        fold_bars = max(1, math.ceil(folds_days / 7.0))
    else:
        bpd = _bars_per_day(interval)
        fold_bars = folds_days * bpd

    return max(200, warmup_bars + fold_bars)


def _space_only_choices(space_meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ambil hanya kunci *.choice untuk Stage A, + meta strategi: trigger_count, trigger_logic, tp_mode.
    """
    out: Dict[str, Any] = {}
    for k, spec in (space_meta or {}).items():
        if isinstance(k, str) and (
                k.endswith(".choice") or k in ("trigger_count", "trigger_logic", "tp_mode")
        ):
            out[k] = dict(spec or {})
    return out


def _lock_choices(
        space_meta: Dict[str, Any], combo: Dict[str, str], meta: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    out = dict(space_meta or {})
    for grp, val in (combo or {}).items():
        key = f"{grp}.choice"
        out[key] = {"type": "fixed", "value": val}
    for k in ("trigger_count", "trigger_logic", "tp_mode"):
        if meta and (k in meta):
            out[k] = {"type": "fixed", "value": meta[k]}
    return out


def _choice_str(combo: Dict[str, str]) -> str:
    if not combo:
        return ""
    parts = [combo[g] for g in sorted(combo.keys()) if combo[g] not in (None, "", "None")]
    return "+".join(parts)


def _hist_merge(hist: Dict[str, int], combo: Dict[str, str]) -> None:
    s = _choice_str(combo)
    if not s:
        s = "(blank)"
    hist[s] = int(hist.get(s, 0)) + 1


def _load_choice_priors(db, symbol: str, interval: str) -> Dict[str, Dict[str, float]]:
    priors: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    try:
        q = select(m.OptResult.choices_json).where(
            (m.OptResult.symbol == symbol) & (m.OptResult.interval == interval)
        ).limit(1000)
        rows = db.execute(q).all()
        for r in rows:
            cj = (r[0] if isinstance(r, tuple) else r) or {}
            if isinstance(cj, dict):
                for g, ch in cj.items():
                    priors[g][str(ch)] += 1.0
    except Exception:
        return {}

    out: Dict[str, Dict[str, float]] = {}
    for g, mp in priors.items():
        tot = sum(mp.values()) or 1.0
        out[g] = {c: v / tot for c, v in mp.items()}
    return out


# ===== Mode → injeksi default sizing ke search space =====

def _inject_mode_defaults_into_space_meta(
        space_meta: Dict[str, Any], mode: str, allow_tune_sizing: bool
) -> Dict[str, Any]:
    """
    - Jika allow_tune_sizing=False → kunci tp_mode/tp_atr/sl_atr/max_hold ke profil mode.
    - Jika True & belum ada di space_meta → tambahkan search spec kecil di sekitar default.
    """
    prof = _mode_profile(mode)
    out = dict(space_meta or {})

    def _ensure_fixed(key: str, val: Any):
        out[key] = {"type": "fixed", "value": val}

    def _ensure_float_window(key: str, center: float, pct: float = 0.4, low: float = 0.05):
        if key in out:
            return
        lo = max(low, center * (1.0 - pct))
        hi = max(lo + 1e-6, center * (1.0 + pct))
        out[key] = {"type": "float", "low": lo, "high": hi}

    def _ensure_int_window(key: str, center: int, span: int = 6, min_val: int = 1):
        if key in out:
            return
        lo = max(min_val, int(center - span))
        hi = max(lo + 1, int(center + span))
        out[key] = {"type": "int", "low": lo, "high": hi}

    if allow_tune_sizing:
        out.setdefault(
            "tp_mode",
            {"type": "categorical", "choices": ["atr", "percent", "bars"], "p": [0.7, 0.2, 0.1]},
        )

        if isinstance(out.get("tp_mode"), dict) and out["tp_mode"].get("type") == "fixed":
            pass
        else:
            if "tp_mode" not in out:
                _ensure_fixed("tp_mode", prof["tp_mode"])
            _ensure_float_window("tp_atr", float(prof["tp_atr"]))
            _ensure_float_window("sl_atr", float(prof["sl_atr"]), pct=0.4)
            _ensure_int_window("max_hold", int(prof["max_hold"]), span=8, min_val=2)

        out.setdefault("tp_pct", {"type": "float", "low": 0.01, "high": 0.08})
        out.setdefault("sl_pct", {"type": "float", "low": 0.005, "high": 0.05})
    else:
        _ensure_fixed("tp_mode", prof["tp_mode"])
        _ensure_fixed("tp_atr", float(prof["tp_atr"]))
        _ensure_fixed("sl_atr", float(prof["sl_atr"]))
        _ensure_fixed("max_hold", int(prof["max_hold"]))

        out.setdefault("tp_pct", {"type": "fixed", "value": 0.03})
        out.setdefault("sl_pct", {"type": "fixed", "value": 0.02})

    return out


# =====================================================================================
# Payload shrinkers (untuk keamanan logging/DB/SSE)
# =====================================================================================

def _shrink_text(s: str, max_len: int = 8000) -> str:
    if s is None:
        return ""
    s = str(s)
    if len(s) <= max_len:
        return s
    head = s[: max_len // 2]
    tail = s[-max_len // 2 :]
    return f"{head}\n…[TRUNCATED {len(s) - max_len} CHARS]…\n{tail}"


def _safe_params(obj: Dict[str, Any], max_keys: int = 200) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    out = {}
    for i, (k, v) in enumerate(obj.items()):
        if i >= max_keys:
            out["_truncated"] = f"params truncated to {max_keys} keys"
            break
        if isinstance(v, (dict, list, tuple)):
            out[k] = _shrink_text(json.dumps(v, default=str), 500)
        else:
            out[k] = v
    return out


# =====================================================================================
# Core implementation: WFO runner (selalu SEQUENTIAL di dalam task / sync helper)
# =====================================================================================

def _start_wfo_impl(
        run_id: str,
        body_v2: Dict[str, Any],
        *,
        task_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Implementasi utama orkestrator WFO multi-pair (V2) SECARA SEQUENTIAL.

    Dipakai oleh:
      * Sync helper: run_wfo_v2()
      * (tidak lagi dipakai oleh task_start_wfo paralel chord)

    Penting:
    - Di sini TIDAK ADA pemanggilan Celery group().get() sama sekali.
    - Semua pair dijalankan SEQUENTIAL di dalam 1 task/flow sync.
    """
    tid = task_id or str(uuid.uuid4())

    updated_state: Dict[str, Any] = {
        "ok": False,
        "run_id": str(run_id or ""),
        "status": "running",
        "reason": "init",
        "error": None,
        "task_id": tid,
        "started_at": _now_wib().isoformat(),
        "finished_at": None,
        "pairs": {"total": 0, "done": 0},
        "best_samples": [],  # ringkasan best per pair untuk UI
        "publish": None,
    }

    # KUMPULKAN kandidat publish preset (params asli, disanitasi)
    best_rows_for_publish: List[Dict[str, Any]] = []

    def _add_publish_row(sym: str, iv: str, best_dict: Dict[str, Any]) -> None:
        """
        Simpan kandidat publish dari hasil 'best' per pair.

        Struktur yang diharapkan DAO bulk:
        {
            "symbol": ...,
            "interval": ...,
            "params": {...},
            "group_choices_json": {...}
        }
        """
        try:
            params = dict((best_dict or {}).get("params") or {})
            if not params:
                return
            params = _json_sanitize(params) or {}
            choices_map, _ = _extract_choices_from_params(params)

            row = {
                "symbol": sym,
                "interval": iv,
                "params": params,
                "group_choices_json": (choices_map or None),
            }
            best_rows_for_publish.append(row)
        except Exception:
            pass

    # simpan task id untuk revoke (untuk flow sync opsional)
    _set_task_id(run_id, updated_state["task_id"])

    db = _db()
    try:
        # ======== SEARCH SPACE (efektif) ========
        space_meta: Dict[str, Any] = dict(body_v2.get("space_meta") or {})
        selected_by_group: Optional[Dict[str, List[str]]] = None

        if not space_meta:
            inds_bg = body_v2.get("indicators_by_group")
            if isinstance(inds_bg, dict):
                selected_by_group = {k: list(v or []) for k, v in inds_bg.items()}
            else:
                inds_any = body_v2.get("indicators")
                if isinstance(inds_any, dict):
                    selected_by_group = {k: list(v or []) for k, v in inds_any.items()}
                else:
                    selected_by_group = None

            selected = (
                selected_by_group
                if selected_by_group is not None
                else body_v2.get("indicators")
            )
            space_meta = build_space_from_indicators(selected)  # delegasi ke SoT
            body_v2["space_meta"] = space_meta
            if selected_by_group is not None:
                body_v2["selected_by_group"] = selected_by_group

        # ======== Persist header run ========
        _ensure_run_header(db, run_id, body_v2)
        _pub(run_id, {"type": "status", "status": "started", "run_id": run_id})

        symbols: List[str] = list(body_v2.get("symbols") or [])
        intervals: List[str] = list(body_v2.get("intervals") or [])
        end: Optional[str] = body_v2.get("end")
        mode: str = str(body_v2.get("mode") or MODE_DEFAULT).lower()
        profile = _mode_profile(mode)

        updated_state["meta"] = {
            "mode": mode,
            "end": end,
            "intervals": intervals,
            "symbols": symbols,
        }
        updated_state["pairs"]["total"] = len(symbols) * len(intervals)

        # === Runtime flags ===
        runtime_body = dict(body_v2.get("runtime") or {})
        ensure_prefetch: bool = bool(runtime_body.get("ensure_fetch_before_wfo", True))
        log_every_pct: int = _to_int(runtime_body.get("log_every_pct"), 5)
        compute_subset: bool = bool(runtime_body.get("compute_subset", True))
        runtime_lookback_bars: Optional[int] = _to_opt_int(
            runtime_body.get("lookback_bars")
        )
        if runtime_lookback_bars is None:
            runtime_lookback_bars = int(profile["lookback_bars"])

        # apakah sizing boleh di-tune? default: False → kunci sesuai profil
        search_body = dict(body_v2.get("search") or {})
        allow_tune_sizing: bool = bool(search_body.get("tune_sizing", False))

        # optional timeout (diteruskan ke core bila tersedia)
        timeout_sec_opt = _to_opt_int(search_body.get("timeout_sec"))

        # injeksi sizing default ke space_meta (bisa locked / small window)
        space_meta = _inject_mode_defaults_into_space_meta(
            space_meta, mode, allow_tune_sizing
        )

        runtime_cfg = RuntimeConfig(
            compute_subset=compute_subset,
            ensure_fetch_before_wfo=ensure_prefetch,
            log_every_pct=log_every_pct,
        )

        # CV & Objective
        cv_body = dict(body_v2.get("cv") or {})
        cv = CVConfig(
            scheme=str(cv_body.get("scheme") or "rolling"),
            folds=_to_int(cv_body.get("folds"), 4),
            step_days=_to_int(cv_body.get("step_days"), 20),
            window_days=_to_opt_int(cv_body.get("window_days")),
        )

        obj_body = dict(body_v2.get("objective") or {})
        dd_raw = obj_body.get("dd_penalty", None)
        oc = ObjectiveConfig(
            weights=(
                dict(obj_body["weights"])
                if "weights" in obj_body and obj_body.get("weights") is not None
                else None
            ),
            dd_penalty=(_to_float(dd_raw, 0.0) if dd_raw is not None else None),
            pf_bonus=_to_float(obj_body.get("pf_bonus"), 0.05),
        )

        # Budget & Hybrid knobs
        search = dict(body_v2.get("search") or {})
        strategy = str(search.get("strategy", "") or "").lower()  # "", "fast", "deep", "hybrid"
        n_trials_default = _to_int(search.get("n_trials"), 120)
        seed_default = _to_int(search.get("seed"), 42)
        stage_a_trials = _to_int(search.get("stage_a_trials"), 60)
        stage_b_trials = _to_int(search.get("stage_b_trials"), max(100, n_trials_default))
        top_k_combos = _to_int(search.get("top_k_combos"), 3)
        eps_choice = _to_float(search.get("eps_choice"), 0.0)
        bootstrap_from_history = bool(search.get("bootstrap_from_history", False))

        # Incremental config (opsional; aman bila core mengabaikan)
        incr_body = dict(body_v2.get("incremental") or {})
        incr_enabled = bool(incr_body.get("enabled", True))
        allow_backfill_days = _to_int(incr_body.get("allow_backfill_days"), 90)
        hard_rebuild_catalog = bool(
            incr_body.get("hard_rebuild_if_catalog_major_changed", True)
        )

        meta = dict(body_v2.get("meta") or {})
        catalog_version = meta.get("catalog_version")
        space_hash = meta.get("space_hash")
        indicators_hash = meta.get("indicators_hash")

        try:
            incr_cfg = IncrementalConfig(
                enabled=incr_enabled,
                allow_backfill_days=allow_backfill_days,
                catalog_version=catalog_version,
                space_hash=space_hash,
                indicators_hash=indicators_hash,
                hard_rebuild_if_catalog_major_changed=hard_rebuild_catalog,
            )
        except Exception:
            incr_cfg = IncrementalConfig(
                enabled=incr_enabled, allow_backfill_days=allow_backfill_days
            )  # type: ignore

        # Audit hybrid cfg + profil mode + incremental
        row = (
            db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
            .scalar_one_or_none()
        )
        if row:
            mets = dict(row.metrics_json or {})
            mets["hybrid_cfg"] = {
                "strategy": strategy or "single",
                "stage_a_trials": stage_a_trials,
                "stage_b_trials": stage_b_trials,
                "top_k_combos": top_k_combos,
                "eps_choice": eps_choice,
                "bootstrap_from_history": bootstrap_from_history,
                "compute_subset": compute_subset,
                "mode_profile": {
                    k: profile[k]
                    for k in (
                        "min_rr",
                        "tp_mode",
                        "tp_atr",
                        "sl_atr",
                        "max_hold",
                        "lookback_bars",
                    )
                },
                "allow_tune_sizing": allow_tune_sizing,
                "incremental": {
                    "enabled": incr_enabled,
                    "allow_backfill_days": allow_backfill_days,
                },
            }
            row.metrics_json = mets
            row.updated_at = _now_wib()
            db.commit()

        pair_total = len(symbols) * len(intervals)
        pair_idx = 0

        # ===== Helpers SSE callbacks =====
        def _mk_callbacks(sym: str, iv: str):
            def _on_trial(ev: Dict[str, Any]) -> None:
                payload = {"type": "trial_update", "pair": {"symbol": sym, "interval": iv}}
                if timeout_sec_opt is not None:
                    payload["timeout_sec"] = timeout_sec_opt
                payload.update(ev)
                _pub(run_id, payload)

            def _on_best(ev: Dict[str, Any]) -> None:
                bp = ev.get("best") or {}
                payload = {
                    "type": "best_update",
                    "pair": {"symbol": sym, "interval": iv},
                    "best": bp,
                }
                _pub(run_id, payload)

            def _on_fold(ev: Dict[str, Any]) -> None:
                payload = {
                    "type": "fold_progress",
                    "pair": {"symbol": sym, "interval": iv},
                }
                payload.update(ev)
                _pub(run_id, payload)

            return _on_trial, _on_best, _on_fold

        # ===== Prefetch util (async hint ke core) =====
        def _mk_prefetch(sym: str, iv: str):
            def _prefetch_cb() -> None:
                if not ensure_prefetch:
                    return
                try:
                    from backend.screener.engine import (
                        load_prices_df as _load_prices_df,
                    )  # type: ignore

                    lookback_bars = _estimate_prefetch_bars(
                        iv, cv, runtime_lookback_bars
                    )
                    s = _db()
                    try:
                        _load_prices_df(
                            s, sym, iv, end_date=end, lookback_bars=lookback_bars
                        )  # warm-up
                    finally:
                        try:
                            s.close()
                        except Exception:
                            pass
                except Exception:
                    pass

            return _prefetch_cb

        # ===== Prefetch guard sinkron (skip-on-fail, delta-only no-change) =====
        def _prefetch_or_skip(sym: str, iv: str) -> Tuple[bool, Optional[str]]:
            """
            Prefetch sinkron; kembalikan (ok, last_end_iso).
            - Gagal data → SSE 'pair_skipped'
            - Jika incremental+no new bars → SSE 'pair_skipped_no_new_bars'
            """
            if not ensure_prefetch:
                return True, None
            try:
                from backend.screener.engine import (
                    load_prices_df as _load_prices_df,
                )  # type: ignore

                lookback_bars = _estimate_prefetch_bars(iv, cv, runtime_lookback_bars)
                df = _load_prices_df(
                    db, sym, iv, end_date=end, lookback_bars=lookback_bars
                )

                need_bars = max(80, int(0.5 * lookback_bars))  # selaras engine
                have_bars = (
                    0 if (df is None or getattr(df, "empty", True)) else len(df)
                )

                if df is None or getattr(df, "empty", True) or have_bars < need_bars:
                    _pub(
                        run_id,
                        {
                            "type": "pair_skipped",
                            "pair": {"symbol": sym, "interval": iv},
                            "reason": "prefetch_failed_or_not_enough_data",
                            "have_bars": have_bars,
                            "need_bars": need_bars,
                            "lookback_bars": lookback_bars,
                            "window_start": (
                                None
                                if (df is None or getattr(df, "empty", True))
                                else df.index[0].isoformat()
                            ),
                            "window_end": (
                                None
                                if (df is None or getattr(df, "empty", True))
                                else df.index[-1].isoformat()
                            ),
                        },
                    )
                    _update_progress(db, run_id, pair_done_inc=1)
                    updated_state["pairs"]["done"] = int(
                        updated_state["pairs"]["done"]
                    ) + 1
                    return False, None

                # Delta-only skip: bandingkan last_end
                last_end = df.index[-1].isoformat()
                if incr_enabled:
                    st = _load_pair_state(sym, iv)
                    prev_end = st.get("last_end")
                    prev_space = st.get("space_hash")
                    prev_catalog = st.get("catalog_version")
                    if (
                            prev_end == last_end
                            and prev_space == space_hash
                            and prev_catalog == catalog_version
                    ):
                        _pub(
                            run_id,
                            {
                                "type": "pair_skipped_no_new_bars",
                                "pair": {"symbol": sym, "interval": iv},
                                "last_end": last_end,
                                "reason": "no_new_bars_and_same_space",
                                "space_hash": space_hash,
                                "catalog_version": catalog_version,
                            },
                        )
                        _update_progress(db, run_id, pair_done_inc=1)
                        updated_state["pairs"]["done"] = int(
                            updated_state["pairs"]["done"]
                        ) + 1
                        return False, last_end

                # Publish OK agar terlihat guard lolos
                _pub(
                    run_id,
                    {
                        "type": "pair_prefetch_ok",
                        "pair": {"symbol": sym, "interval": iv},
                        "have_bars": have_bars,
                        "need_bars": need_bars,
                        "lookback_bars": lookback_bars,
                        "window_start": df.index[0].isoformat(),
                        "window_end": last_end,
                        "delta_mode": incr_enabled,
                    },
                )
                return True, last_end
            except Exception as e:
                _pub(
                    run_id,
                    {
                        "type": "pair_skipped",
                        "pair": {"symbol": sym, "interval": iv},
                        "reason": f"prefetch_exception: {e}",
                    },
                )
                _update_progress(db, run_id, pair_done_inc=1)
                updated_state["pairs"]["done"] = int(
                    updated_state["pairs"]["done"]
                ) + 1
                return False, None

        # ===== MAIN LOOP: per pair (selalu SEQUENTIAL) =====
        for sym in symbols:
            for iv in intervals:
                pair_idx += 1

                if is_cancelled(run_id):
                    row = (
                        db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
                        .scalar_one_or_none()
                    )
                    if row:
                        row.status = "aborted"
                        row.updated_at = _now_wib()
                        row.ended_at = _now_wib()
                        db.commit()
                    updated_state["ok"] = False
                    updated_state["status"] = "aborted"
                    updated_state["reason"] = "cancelled"
                    updated_state["finished_at"] = _now_wib().isoformat()
                    _pub(
                        run_id,
                        {
                            "type": "status",
                            "status": "aborted",
                            "run_id": run_id,
                            "reason": "cancelled",
                        },
                    )
                    return updated_state

                _pub(
                    run_id,
                    {
                        "type": "pair_start",
                        "pair": {"symbol": sym, "interval": iv},
                        "idx": pair_idx,
                        "total": pair_total,
                        "mode": mode,
                    },
                )

                # Prefetch guard sinkron: skip bila gagal atau delta-only tidak ada bar baru
                ok, last_end = _prefetch_or_skip(sym, iv)
                if not ok:
                    if last_end is not None and incr_enabled:
                        _save_pair_state(
                            sym,
                            iv,
                            {
                                "last_end": last_end,
                                "space_hash": space_hash,
                                "catalog_version": catalog_version,
                                "run_id": run_id,
                            },
                        )
                    continue

                on_trial, on_best, on_fold = _mk_callbacks(sym, iv)
                prefetch_cb = _mk_prefetch(sym, iv)

                # ==== STRATEGY DISPATCH ====
                def _attach_common_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
                    if timeout_sec_opt is not None:
                        kwargs["timeout_sec"] = timeout_sec_opt
                    try:
                        kwargs["incremental"] = incr_cfg  # type: ignore
                    except Exception:
                        pass
                    return kwargs

                def _finish_pair_and_record(best: Dict[str, Any]) -> None:
                    # persist opt results (sanitize dulu)
                    _persist_opt_results(
                        db,
                        run_id,
                        sym,
                        iv,
                        best.get("params", {}) or {},
                        best.get("folds", []) or [],
                        best.get("extra"),
                        )
                    _add_publish_row(sym, iv, best)

                    _update_progress(
                        db,
                        run_id,
                        pair_done_inc=1,
                        best={"symbol": sym, "interval": iv, **best},
                    )
                    updated_state["pairs"]["done"] = int(
                        updated_state["pairs"]["done"]
                    ) + 1

                    # simpan sample best yang aman ke updated_state untuk UI kecil
                    best_safe = dict(best)
                    if "params" in best_safe:
                        best_safe["params"] = _safe_params(
                            best_safe.get("params") or {}
                        )
                    updated_state["best_samples"].append(
                        {"symbol": sym, "interval": iv, **best_safe}
                    )

                    _pub(
                        run_id,
                        {
                            "type": "pair_done",
                            "pair": {"symbol": sym, "interval": iv},
                            "idx": pair_idx,
                            "total": pair_total,
                            "best": best,
                            "mode": mode,
                        },
                    )

                if strategy == "hybrid":
                    # -------- Stage A: only choices + meta --------
                    space_A = _space_only_choices(space_meta)

                    cv_A = CVConfig(
                        scheme=cv.scheme,
                        folds=max(1, min(2, int(cv.folds))),
                        step_days=max(
                            5, int(max(1, int(cv.step_days)) * 0.5)
                        ),
                    )

                    priors = (
                        _load_choice_priors(db, sym, iv)
                        if bootstrap_from_history
                        else {}
                    )

                    sse_cfg = {
                        "stage": "A",
                        "strategy": "hybrid",
                        "stage_trials": stage_a_trials,
                        "cv_folds": int(cv_A.folds),
                        "step_days": int(cv_A.step_days),
                        "priors": {
                            g: list(p.items()) for g, p in priors.items()
                        }
                        if priors
                        else {},
                        "mode": mode,
                    }
                    _pub(
                        run_id,
                        {
                            "type": "stage_begin",
                            "pair": {"symbol": sym, "interval": iv},
                            "cfg": sse_cfg,
                        },
                    )

                    loops = max(top_k_combos * 2, 4)
                    combo_scores: List[Tuple[float, Dict[str, str], Dict[str, Any]]] = []
                    choice_hist: Dict[str, int] = {}

                    for lp in range(loops):
                        if is_cancelled(run_id):
                            break

                        search_A: Dict[str, Any] = {
                            "n_trials": stage_a_trials,
                            "seed": seed_default + lp,
                        }
                        if eps_choice > 0:
                            search_A["eps_choice"] = eps_choice
                        if priors:
                            search_A["priors"] = priors
                        if timeout_sec_opt is not None:
                            search_A["timeout_sec"] = timeout_sec_opt

                        kwargs = dict(
                            session_factory=_db,
                            run_id=f"{run_id}:A",
                            symbol=sym,
                            interval=iv,
                            cv=cv_A,
                            end=end,
                            space_meta=space_A,
                            objective_cfg=oc,
                            search=search_A,
                            storage_dir=".cache/optuna",
                            on_trial_update=on_trial,
                            on_best_update=on_best,
                            is_cancelled=lambda: is_cancelled(run_id),
                            on_fold_progress=on_fold,
                            log_every_pct=log_every_pct,
                            mode=mode,
                            prefetch_cb=prefetch_cb,
                            runtime=runtime_cfg,
                        )
                        kwargs = _attach_common_kwargs(kwargs)
                        resA = run_pair_study(**kwargs)

                        bestA = resA.get("best", {}) or {}
                        scoreA = _to_float(bestA.get("score"), 0.0)
                        paramsA = dict(bestA.get("params") or {})
                        comboA, metaA, _ = _extract_choices_and_meta_from_params(
                            paramsA
                        )
                        if comboA:
                            _hist_merge(choice_hist, comboA)
                            combo_scores.append((scoreA, comboA, metaA))

                        _pub(
                            run_id,
                            {
                                "type": "stage_best",
                                "stage": "A",
                                "pair": {"symbol": sym, "interval": iv},
                                "score": scoreA,
                                "combo": {
                                    "choices": comboA,
                                    "meta": metaA,
                                },
                                "mode": mode,
                            },
                        )

                    # Commit histogram
                    try:
                        row = (
                            db.execute(
                                select(m.OptRun).where(m.OptRun.run_id == run_id)
                            )
                            .scalar_one_or_none()
                        )
                        if row:
                            mets = dict(row.metrics_json or {})
                            mets.setdefault("choice_hist", {})
                            for k, v in choice_hist.items():
                                mets["choice_hist"][k] = int(
                                    mets["choice_hist"].get(k, 0)
                                ) + int(v)
                            row.metrics_json = mets
                            row.updated_at = _now_wib()
                            db.commit()
                    except Exception:
                        pass

                    if not combo_scores:
                        # fallback: langsung stage single
                        _pub(
                            run_id,
                            {
                                "type": "stage_fallback",
                                "pair": {"symbol": sym, "interval": iv},
                                "mode": mode,
                            },
                        )

                        kwargs = dict(
                            session_factory=_db,
                            run_id=run_id,
                            symbol=sym,
                            interval=iv,
                            cv=cv,
                            end=end,
                            space_meta=space_meta,
                            objective_cfg=oc,
                            search={
                                "n_trials": n_trials_default,
                                "seed": seed_default,
                                **(
                                    {"timeout_sec": timeout_sec_opt}
                                    if timeout_sec_opt is not None
                                    else {}
                                ),
                            },
                            storage_dir=".cache/optuna",
                            on_trial_update=on_trial,
                            on_best_update=on_best,
                            is_cancelled=lambda: is_cancelled(run_id),
                            on_fold_progress=on_fold,
                            log_every_pct=log_every_pct,
                            mode=mode,
                            prefetch_cb=prefetch_cb,
                            runtime=runtime_cfg,
                        )
                        kwargs = _attach_common_kwargs(kwargs)
                        result = run_pair_study(**kwargs)
                        best = result.get("best", {}) or {}
                        _finish_pair_and_record(best)

                        if incr_enabled and last_end is not None:
                            _save_pair_state(
                                sym,
                                iv,
                                {
                                    "last_end": last_end,
                                    "space_hash": space_hash,
                                    "catalog_version": catalog_version,
                                    "run_id": run_id,
                                },
                            )

                        continue

                    combo_scores.sort(key=lambda x: x[0], reverse=True)
                    picked: List[Dict[str, Any]] = []
                    seen_lbl = set()
                    for _, cmb_choices, cmb_meta in combo_scores:
                        lbl = _choice_str(cmb_choices)
                        if lbl in seen_lbl:
                            continue
                        picked.append({"choices": cmb_choices, "meta": cmb_meta})
                        seen_lbl.add(lbl)
                        if len(picked) >= max(1, top_k_combos):
                            break

                    _pub(
                        run_id,
                        {
                            "type": "stage_end",
                            "stage": "A",
                            "pair": {"symbol": sym, "interval": iv},
                            "picked": picked,
                            "mode": mode,
                        },
                    )

                    best_overall: Optional[Dict[str, Any]] = None
                    best_score = float("-inf")

                    for j, item in enumerate(picked, start=1):
                        if is_cancelled(run_id):
                            break

                        combo = item.get("choices", {})
                        metaC = item.get("meta", {})

                        space_B = _lock_choices(space_meta, combo, meta=metaC)
                        _pub(
                            run_id,
                            {
                                "type": "stage_begin",
                                "stage": "B",
                                "pair": {"symbol": sym, "interval": iv},
                                "combo": {
                                    "choices": combo,
                                    "meta": metaC,
                                },
                                "rank": j,
                                "of": len(picked),
                                "mode": mode,
                            },
                        )

                        kwargs = dict(
                            session_factory=_db,
                            run_id=f"{run_id}:B{j}",
                            symbol=sym,
                            interval=iv,
                            cv=cv,
                            end=end,
                            space_meta=space_B,
                            objective_cfg=oc,
                            search={
                                "n_trials": stage_b_trials,
                                "seed": seed_default + 1000 + j,
                                **(
                                    {"timeout_sec": timeout_sec_opt}
                                    if timeout_sec_opt is not None
                                    else {}
                                ),
                            },
                            storage_dir=".cache/optuna",
                            on_trial_update=on_trial,
                            on_best_update=on_best,
                            is_cancelled=lambda: is_cancelled(run_id),
                            on_fold_progress=on_fold,
                            log_every_pct=log_every_pct,
                            mode=mode,
                            prefetch_cb=prefetch_cb,
                            runtime=runtime_cfg,
                        )
                        kwargs = _attach_common_kwargs(kwargs)
                        resB = run_pair_study(**kwargs)
                        bestB = resB.get("best", {}) or {}
                        scoreB = _to_float(bestB.get("score"), 0.0)

                        _pub(
                            run_id,
                            {
                                "type": "stage_best",
                                "stage": "B",
                                "pair": {"symbol": sym, "interval": iv},
                                "score": scoreB,
                                "combo": {
                                    "choices": combo,
                                    "meta": metaC,
                                },
                                "mode": mode,
                            },
                        )

                        if scoreB > best_score:
                            best_score = scoreB
                            best_overall = {"best": bestB}

                    final_best = (best_overall or {}).get("best", {}) or {}
                    _finish_pair_and_record(final_best)

                elif strategy in ("fast", "deep"):
                    trials = (
                        n_trials_default if strategy == "fast" else max(n_trials_default, 400)
                    )
                    search_ss: Dict[str, Any] = {
                        "n_trials": trials,
                        "seed": seed_default,
                    }
                    if timeout_sec_opt is not None:
                        search_ss["timeout_sec"] = timeout_sec_opt
                    if strategy == "deep":
                        if eps_choice > 0:
                            search_ss["eps_choice"] = eps_choice
                        if bootstrap_from_history:
                            pri = _load_choice_priors(db, sym, iv)
                            if pri:
                                search_ss["priors"] = pri

                    kwargs = dict(
                        session_factory=_db,
                        run_id=run_id,
                        symbol=sym,
                        interval=iv,
                        cv=cv,
                        end=end,
                        space_meta=space_meta,
                        objective_cfg=oc,
                        search=search_ss,
                        storage_dir=".cache/optuna",
                        on_trial_update=on_trial,
                        on_best_update=on_best,
                        is_cancelled=lambda: is_cancelled(run_id),
                        on_fold_progress=on_fold,
                        log_every_pct=log_every_pct,
                        mode=mode,
                        prefetch_cb=prefetch_cb,
                        runtime=runtime_cfg,
                    )
                    kwargs = _attach_common_kwargs(kwargs)
                    result = run_pair_study(**kwargs)
                    best = result.get("best", {}) or {}
                    _finish_pair_and_record(best)
                else:
                    # single-stage default
                    kwargs = dict(
                        session_factory=_db,
                        run_id=run_id,
                        symbol=sym,
                        interval=iv,
                        cv=cv,
                        end=end,
                        space_meta=space_meta,
                        objective_cfg=oc,
                        search={
                            "n_trials": n_trials_default,
                            "seed": seed_default,
                            **(
                                {"timeout_sec": timeout_sec_opt}
                                if timeout_sec_opt is not None
                                else {}
                            ),
                        },
                        storage_dir=".cache/optuna",
                        on_trial_update=on_trial,
                        on_best_update=on_best,
                        is_cancelled=lambda: is_cancelled(run_id),
                        on_fold_progress=on_fold,
                        log_every_pct=log_every_pct,
                        mode=mode,
                        prefetch_cb=prefetch_cb,
                        runtime=runtime_cfg,
                    )
                    kwargs = _attach_common_kwargs(kwargs)
                    result = run_pair_study(**kwargs)
                    best = result.get("best", {}) or {}
                    _finish_pair_and_record(best)

                # simpan state incremental setelah pair selesai sukses
                if incr_enabled and last_end is not None:
                    _save_pair_state(
                        sym,
                        iv,
                        {
                            "last_end": last_end,
                            "space_hash": space_hash,
                            "catalog_version": catalog_version,
                            "run_id": run_id,
                        },
                    )

        # finalize run header
        row = (
            db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
            .scalar_one_or_none()
        )
        if row:
            row.status = "done"
            row.ended_at = _now_wib()
            row.updated_at = _now_wib()
            db.commit()

        # ======= PUBLISH PRESET (auto) =======
        publish_cfg = dict(body_v2.get("publish") or {})
        preset_name = publish_cfg.get("preset_name")
        per_regime = bool(publish_cfg.get("per_regime", False))

        # Fallback: jika tidak ada best di memori, ambil dari OptResult fold==0
        if not best_rows_for_publish:
            try:
                rows = (
                    db.execute(
                        select(m.OptResult)
                        .where(m.OptResult.run_id == run_id)
                        .where(m.OptResult.fold == 0)
                    )
                    .scalars()
                    .all()
                )
                for r in rows or []:
                    params = _json_sanitize(dict(r.params_json or {})) or {}
                    if not params:
                        continue
                    choices = dict(r.choices_json or {}) or None
                    best_rows_for_publish.append(
                        {
                            "symbol": r.symbol,
                            "interval": r.interval,
                            "params": params,
                            "group_choices_json": choices,
                        }
                    )
            except Exception:
                pass

        _pub(
            run_id,
            {
                "type": "publish_begin",
                "run_id": run_id,
                "preset_name": preset_name,
                "per_regime": per_regime,
            },
        )

        publish_info = {
            "ok": False,
            "note": None,
            "preset_name": preset_name,
            "per_regime": per_regime,
        }
        saved = 0

        try:
            from backend.db.presets_dao import (
                bulk_upsert_indicator_presets_from_opt_top,
            )  # type: ignore

            if best_rows_for_publish:
                with SessionLocal() as sdb:
                    saved = bulk_upsert_indicator_presets_from_opt_top(
                        sdb,
                        top_rows=best_rows_for_publish,
                        base_preset_name=preset_name,
                        run_id=run_id,
                        per_regime=per_regime,
                        default_author="wfo",
                    )
                    sdb.commit()
                publish_info.update({"ok": saved > 0, "note": f"saved={int(saved)}"})
            else:
                # jika incremental dan memang tidak ada bar baru, treat as OK agar "PASS"
                if dict(body_v2.get("incremental") or {}).get("enabled", True):
                    publish_info.update(
                        {"ok": True, "note": "no new bars; preset unchanged"}
                    )
                else:
                    publish_info.update(
                        {"ok": False, "note": "no top rows to publish"}
                    )
        except Exception as e:
            # tampilkan pesan error agar mudah investigasi
            publish_info.update(
                {"ok": False, "note": f"presets_dao error: {type(e).__name__}: {e}"}
            )

        # pantulkan via SSE
        if publish_info["ok"]:
            _pub(run_id, {"type": "publish_ok", **publish_info})
        else:
            _pub(run_id, {"type": "publish_error", **publish_info})

        # === Persist publish: publish_info_json & metrics_json.publish (1x commit) ===
        try:
            row = (
                db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
                .scalar_one_or_none()
            )
            if row:
                mets = dict(row.metrics_json or {})
                mets["publish"] = {
                    "ok": bool(publish_info.get("ok")),
                    "note": publish_info.get("note"),
                    "preset_name": preset_name,
                    "per_regime": per_regime,
                    "saved": int(saved or 0),
                    "at": _now_wib().isoformat(),
                }
                row.metrics_json = mets
                row.published_at = _now_wib()
                row.publish_info_json = publish_info
                row.updated_at = _now_wib()
                db.commit()
        except Exception:
            pass

        updated_state["ok"] = True
        updated_state["status"] = "done"
        updated_state["reason"] = "done"
        updated_state["publish"] = publish_info
        _pub(run_id, {"type": "status", "status": "done", "run_id": run_id})
        return updated_state

    except SoftTimeLimitExceeded:
        row = (
            db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
            .scalar_one_or_none()
        )
        if row:
            row.status = "aborted"
            row.ended_at = _now_wib()
            row.updated_at = _now_wib()
            db.commit()

        updated_state["ok"] = False
        updated_state["status"] = "aborted"
        updated_state["reason"] = "time_limit"
        updated_state["error"] = "SoftTimeLimitExceeded"
        _pub(
            run_id,
            {
                "type": "status",
                "status": "aborted",
                "run_id": run_id,
                "reason": "time_limit",
            },
        )
        return updated_state

    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        tb = _shrink_text(traceback.format_exc(), 12000)

        row = (
            db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
            .scalar_one_or_none()
        )
        if row:
            metrics = dict(row.metrics_json or {})
            metrics["error"] = msg
            metrics["traceback"] = tb
            row.metrics_json = metrics
            row.status = "failed"
            row.updated_at = _now_wib()
            row.ended_at = _now_wib()
            db.commit()

        updated_state["ok"] = False
        updated_state["status"] = "failed"
        updated_state["reason"] = "error"
        updated_state["error"] = msg
        updated_state["traceback"] = tb
        _pub(run_id, {"type": "error", "run_id": run_id, "error": msg})
        return updated_state

    finally:
        updated_state["finished_at"] = _now_wib().isoformat()
        try:
            db.close()
        except Exception:
            pass


# =====================================================================================
# Celery Task per Pair: task_run_wfo_pair
# (dipakai chord untuk parallel per symbol/interval)
# =====================================================================================

@celery_app.task(name="task_run_wfo_pair")
def task_run_wfo_pair(
        run_id: str,
        body_v2: Dict[str, Any],
        symbol: str,
        interval: str,
        pair_idx: int,
        pair_total: int,
) -> Dict[str, Any]:
    """
    Task WFO untuk 1 pair (symbol + interval).
    Dipakai di dalam chord(task_run_wfo_pair, task_finalize_wfo).
    """
    db = _db()
    sym = symbol
    iv = interval

    try:
        # ==== Build config subset mirip _start_wfo_impl ====
        space_meta: Dict[str, Any] = dict(body_v2.get("space_meta") or {})
        selected_by_group: Optional[Dict[str, List[str]]] = None

        if not space_meta:
            inds_bg = body_v2.get("indicators_by_group")
            if isinstance(inds_bg, dict):
                selected_by_group = {k: list(v or []) for k, v in inds_bg.items()}
            else:
                inds_any = body_v2.get("indicators")
                if isinstance(inds_any, dict):
                    selected_by_group = {k: list(v or []) for k, v in inds_any.items()}
                else:
                    selected_by_group = None

            selected = (
                selected_by_group
                if selected_by_group is not None
                else body_v2.get("indicators")
            )
            space_meta = build_space_from_indicators(selected)
            body_v2["space_meta"] = space_meta
            if selected_by_group is not None:
                body_v2["selected_by_group"] = selected_by_group

        end: Optional[str] = body_v2.get("end")
        mode: str = str(body_v2.get("mode") or MODE_DEFAULT).lower()
        profile = _mode_profile(mode)

        runtime_body = dict(body_v2.get("runtime") or {})
        ensure_prefetch: bool = bool(runtime_body.get("ensure_fetch_before_wfo", True))
        log_every_pct: int = _to_int(runtime_body.get("log_every_pct"), 5)
        compute_subset: bool = bool(runtime_body.get("compute_subset", True))
        runtime_lookback_bars: Optional[int] = _to_opt_int(
            runtime_body.get("lookback_bars")
        )
        if runtime_lookback_bars is None:
            runtime_lookback_bars = int(profile["lookback_bars"])

        search_body = dict(body_v2.get("search") or {})
        allow_tune_sizing: bool = bool(search_body.get("tune_sizing", False))
        timeout_sec_opt = _to_opt_int(search_body.get("timeout_sec"))

        space_meta = _inject_mode_defaults_into_space_meta(
            space_meta, mode, allow_tune_sizing
        )

        runtime_cfg = RuntimeConfig(
            compute_subset=compute_subset,
            ensure_fetch_before_wfo=ensure_prefetch,
            log_every_pct=log_every_pct,
        )

        cv_body = dict(body_v2.get("cv") or {})
        cv = CVConfig(
            scheme=str(cv_body.get("scheme") or "rolling"),
            folds=_to_int(cv_body.get("folds"), 4),
            step_days=_to_int(cv_body.get("step_days"), 20),
            window_days=_to_opt_int(cv_body.get("window_days")),
        )

        obj_body = dict(body_v2.get("objective") or {})
        dd_raw = obj_body.get("dd_penalty", None)
        oc = ObjectiveConfig(
            weights=(
                dict(obj_body["weights"])
                if "weights" in obj_body and obj_body.get("weights") is not None
                else None
            ),
            dd_penalty=(_to_float(dd_raw, 0.0) if dd_raw is not None else None),
            pf_bonus=_to_float(obj_body.get("pf_bonus"), 0.05),
        )

        search = dict(body_v2.get("search") or {})
        strategy = str(search.get("strategy", "") or "").lower()
        n_trials_default = _to_int(search.get("n_trials"), 120)
        seed_default = _to_int(search.get("seed"), 42)
        stage_a_trials = _to_int(search.get("stage_a_trials"), 60)
        stage_b_trials = _to_int(
            search.get("stage_b_trials"), max(100, n_trials_default)
        )
        top_k_combos = _to_int(search.get("top_k_combos"), 3)
        eps_choice = _to_float(search.get("eps_choice"), 0.0)
        bootstrap_from_history = bool(search.get("bootstrap_from_history", False))

        incr_body = dict(body_v2.get("incremental") or {})
        incr_enabled = bool(incr_body.get("enabled", True))
        allow_backfill_days = _to_int(incr_body.get("allow_backfill_days"), 90)
        hard_rebuild_catalog = bool(
            incr_body.get("hard_rebuild_if_catalog_major_changed", True)
        )

        meta = dict(body_v2.get("meta") or {})
        catalog_version = meta.get("catalog_version")
        space_hash = meta.get("space_hash")
        indicators_hash = meta.get("indicators_hash")

        try:
            incr_cfg = IncrementalConfig(
                enabled=incr_enabled,
                allow_backfill_days=allow_backfill_days,
                catalog_version=catalog_version,
                space_hash=space_hash,
                indicators_hash=indicators_hash,
                hard_rebuild_if_catalog_major_changed=hard_rebuild_catalog,
            )
        except Exception:
            incr_cfg = IncrementalConfig(
                enabled=incr_enabled, allow_backfill_days=allow_backfill_days
            )  # type: ignore

        # SSE: pair_start
        _pub(
            run_id,
            {
                "type": "pair_start",
                "pair": {"symbol": sym, "interval": iv},
                "idx": pair_idx,
                "total": pair_total,
                "mode": mode,
            },
        )

        # Prefetch sinkron
        def _prefetch_or_skip(sym: str, iv: str) -> Tuple[bool, Optional[str]]:
            if not ensure_prefetch:
                return True, None
            try:
                from backend.screener.engine import (
                    load_prices_df as _load_prices_df,
                )  # type: ignore

                lookback_bars = _estimate_prefetch_bars(iv, cv, runtime_lookback_bars)
                df = _load_prices_df(
                    db, sym, iv, end_date=end, lookback_bars=lookback_bars
                )

                need_bars = max(80, int(0.5 * lookback_bars))
                have_bars = (
                    0 if (df is None or getattr(df, "empty", True)) else len(df)
                )

                if df is None or getattr(df, "empty", True) or have_bars < need_bars:
                    _pub(
                        run_id,
                        {
                            "type": "pair_skipped",
                            "pair": {"symbol": sym, "interval": iv},
                            "reason": "prefetch_failed_or_not_enough_data",
                            "have_bars": have_bars,
                            "need_bars": need_bars,
                            "lookback_bars": lookback_bars,
                            "window_start": (
                                None
                                if (df is None or getattr(df, "empty", True))
                                else df.index[0].isoformat()
                            ),
                            "window_end": (
                                None
                                if (df is None or getattr(df, "empty", True))
                                else df.index[-1].isoformat()
                            ),
                        },
                    )
                    return False, None

                last_end = df.index[-1].isoformat()
                if incr_enabled:
                    st = _load_pair_state(sym, iv)
                    prev_end = st.get("last_end")
                    prev_space = st.get("space_hash")
                    prev_catalog = st.get("catalog_version")
                    if (
                            prev_end == last_end
                            and prev_space == space_hash
                            and prev_catalog == catalog_version
                    ):
                        _pub(
                            run_id,
                            {
                                "type": "pair_skipped_no_new_bars",
                                "pair": {"symbol": sym, "interval": iv},
                                "last_end": last_end,
                                "reason": "no_new_bars_and_same_space",
                                "space_hash": space_hash,
                                "catalog_version": catalog_version,
                            },
                        )
                        return False, last_end

                _pub(
                    run_id,
                    {
                        "type": "pair_prefetch_ok",
                        "pair": {"symbol": sym, "interval": iv},
                        "have_bars": have_bars,
                        "need_bars": need_bars,
                        "lookback_bars": lookback_bars,
                        "window_start": df.index[0].isoformat(),
                        "window_end": last_end,
                        "delta_mode": incr_enabled,
                    },
                )
                return True, last_end
            except Exception as e:
                _pub(
                    run_id,
                    {
                        "type": "pair_skipped",
                        "pair": {"symbol": sym, "interval": iv},
                        "reason": f"prefetch_exception: {e}",
                    },
                )
                return False, None

        ok, last_end = _prefetch_or_skip(sym, iv)
        if not ok:
            if last_end is not None and incr_enabled:
                _save_pair_state(
                    sym,
                    iv,
                    {
                        "last_end": last_end,
                        "space_hash": space_hash,
                        "catalog_version": catalog_version,
                        "run_id": run_id,
                    },
                )
            # >>> penting: meski skip, tetap naikkan progress supaya konsisten <<<
            try:
                _update_progress(db, run_id, pair_done_inc=1, best=None)
            except Exception:
                pass
            return {
                "symbol": sym,
                "interval": iv,
                "best": None,
                "skipped": True,
                "last_end": last_end,
            }

        # SSE callbacks
        def _mk_callbacks(sym: str, iv: str):
            def _on_trial(ev: Dict[str, Any]) -> None:
                payload = {"type": "trial_update", "pair": {"symbol": sym, "interval": iv}}
                if timeout_sec_opt is not None:
                    payload["timeout_sec"] = timeout_sec_opt
                payload.update(ev)
                _pub(run_id, payload)

            def _on_best(ev: Dict[str, Any]) -> None:
                bp = ev.get("best") or {}
                payload = {
                    "type": "best_update",
                    "pair": {"symbol": sym, "interval": iv},
                    "best": bp,
                }
                _pub(run_id, payload)

            def _on_fold(ev: Dict[str, Any]) -> None:
                payload = {
                    "type": "fold_progress",
                    "pair": {"symbol": sym, "interval": iv},
                }
                payload.update(ev)
                _pub(run_id, payload)

            return _on_trial, _on_best, _on_fold

        on_trial, on_best, on_fold = _mk_callbacks(sym, iv)

        def _prefetch_cb() -> None:
            if not ensure_prefetch:
                return
            try:
                from backend.screener.engine import (
                    load_prices_df as _load_prices_df,
                )  # type: ignore

                lookback_bars = _estimate_prefetch_bars(iv, cv, runtime_lookback_bars)
                s = _db()
                try:
                    _load_prices_df(
                        s, sym, iv, end_date=end, lookback_bars=lookback_bars
                    )
                finally:
                    try:
                        s.close()
                    except Exception:
                        pass
            except Exception:
                pass

        def _attach_common_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
            if timeout_sec_opt is not None:
                kwargs["timeout_sec"] = timeout_sec_opt
            try:
                kwargs["incremental"] = incr_cfg  # type: ignore
            except Exception:
                pass
            return kwargs

        best: Dict[str, Any] = {}

        # STRATEGY DISPATCH mirip _start_wfo_impl (dipersingkat)
        if strategy == "hybrid":
            space_A = _space_only_choices(space_meta)
            cv_A = CVConfig(
                scheme=cv.scheme,
                folds=max(1, min(2, int(cv.folds))),
                step_days=max(
                    5, int(max(1, int(cv.step_days)) * 0.5)
                ),
            )
            priors = (
                _load_choice_priors(db, sym, iv) if bootstrap_from_history else {}
            )

            _pub(
                run_id,
                {
                    "type": "stage_begin",
                    "stage": "A",
                    "pair": {"symbol": sym, "interval": iv},
                    "cfg": {
                        "stage": "A",
                        "strategy": "hybrid",
                        "stage_trials": stage_a_trials,
                        "cv_folds": int(cv_A.folds),
                        "step_days": int(cv_A.step_days),
                        "priors": {
                            g: list(p.items()) for g, p in priors.items()
                        }
                        if priors
                        else {},
                        "mode": mode,
                    },
                },
            )

            loops = max(top_k_combos * 2, 4)
            combo_scores: List[Tuple[float, Dict[str, str], Dict[str, Any]]] = []

            for lp in range(loops):
                if is_cancelled(run_id):
                    break

                search_A: Dict[str, Any] = {
                    "n_trials": stage_a_trials,
                    "seed": seed_default + lp,
                }
                if eps_choice > 0:
                    search_A["eps_choice"] = eps_choice
                if priors:
                    search_A["priors"] = priors
                if timeout_sec_opt is not None:
                    search_A["timeout_sec"] = timeout_sec_opt

                kwargs = dict(
                    session_factory=_db,
                    run_id=f"{run_id}:A",
                    symbol=sym,
                    interval=iv,
                    cv=cv_A,
                    end=end,
                    space_meta=space_A,
                    objective_cfg=oc,
                    search=search_A,
                    storage_dir=".cache/optuna",
                    on_trial_update=on_trial,
                    on_best_update=on_best,
                    is_cancelled=lambda: is_cancelled(run_id),
                    on_fold_progress=on_fold,
                    log_every_pct=log_every_pct,
                    mode=mode,
                    prefetch_cb=_prefetch_cb,
                    runtime=runtime_cfg,
                )
                kwargs = _attach_common_kwargs(kwargs)
                resA = run_pair_study(**kwargs)

                bestA = resA.get("best", {}) or {}
                scoreA = _to_float(bestA.get("score"), 0.0)
                paramsA = dict(bestA.get("params") or {})
                comboA, metaA, _ = _extract_choices_and_meta_from_params(paramsA)
                if comboA:
                    combo_scores.append((scoreA, comboA, metaA))

                _pub(
                    run_id,
                    {
                        "type": "stage_best",
                        "stage": "A",
                        "pair": {"symbol": sym, "interval": iv},
                        "score": scoreA,
                        "combo": {
                            "choices": comboA,
                            "meta": metaA,
                        },
                        "mode": mode,
                    },
                )

            if not combo_scores:
                _pub(
                    run_id,
                    {
                        "type": "stage_fallback",
                        "pair": {"symbol": sym, "interval": iv},
                        "mode": mode,
                    },
                )
                kwargs = dict(
                    session_factory=_db,
                    run_id=run_id,
                    symbol=sym,
                    interval=iv,
                    cv=cv,
                    end=end,
                    space_meta=space_meta,
                    objective_cfg=oc,
                    search={
                        "n_trials": n_trials_default,
                        "seed": seed_default,
                        **(
                            {"timeout_sec": timeout_sec_opt}
                            if timeout_sec_opt is not None
                            else {}
                        ),
                    },
                    storage_dir=".cache/optuna",
                    on_trial_update=on_trial,
                    on_best_update=on_best,
                    is_cancelled=lambda: is_cancelled(run_id),
                    on_fold_progress=on_fold,
                    log_every_pct=log_every_pct,
                    mode=mode,
                    prefetch_cb=_prefetch_cb,
                    runtime=runtime_cfg,
                )
                kwargs = _attach_common_kwargs(kwargs)
                result = run_pair_study(**kwargs)
                best = result.get("best", {}) or {}
            else:
                combo_scores.sort(key=lambda x: x[0], reverse=True)
                picked: List[Dict[str, Any]] = []
                seen_lbl = set()
                for _, cmb_choices, cmb_meta in combo_scores:
                    lbl = _choice_str(cmb_choices)
                    if lbl in seen_lbl:
                        continue
                    picked.append({"choices": cmb_choices, "meta": cmb_meta})
                    seen_lbl.add(lbl)
                    if len(picked) >= max(1, top_k_combos):
                        break

                _pub(
                    run_id,
                    {
                        "type": "stage_end",
                        "stage": "A",
                        "pair": {"symbol": sym, "interval": iv},
                        "picked": picked,
                        "mode": mode,
                    },
                )

                best_overall: Optional[Dict[str, Any]] = None
                best_score = float("-inf")

                for j, item in enumerate(picked, start=1):
                    if is_cancelled(run_id):
                        break

                    combo = item.get("choices", {})
                    metaC = item.get("meta", {})

                    space_B = _lock_choices(space_meta, combo, meta=metaC)
                    _pub(
                        run_id,
                        {
                            "type": "stage_begin",
                            "stage": "B",
                            "pair": {"symbol": sym, "interval": iv},
                            "combo": {
                                "choices": combo,
                                "meta": metaC,
                            },
                            "rank": j,
                            "of": len(picked),
                            "mode": mode,
                        },
                    )

                    kwargs = dict(
                        session_factory=_db,
                        run_id=f"{run_id}:B{j}",
                        symbol=sym,
                        interval=iv,
                        cv=cv,
                        end=end,
                        space_meta=space_B,
                        objective_cfg=oc,
                        search={
                            "n_trials": stage_b_trials,
                            "seed": seed_default + 1000 + j,
                            **(
                                {"timeout_sec": timeout_sec_opt}
                                if timeout_sec_opt is not None
                                else {}
                            ),
                        },
                        storage_dir=".cache/optuna",
                        on_trial_update=on_trial,
                        on_best_update=on_best,
                        is_cancelled=lambda: is_cancelled(run_id),
                        on_fold_progress=on_fold,
                        log_every_pct=log_every_pct,
                        mode=mode,
                        prefetch_cb=_prefetch_cb,
                        runtime=runtime_cfg,
                    )
                    kwargs = _attach_common_kwargs(kwargs)
                    resB = run_pair_study(**kwargs)
                    bestB = resB.get("best", {}) or {}
                    scoreB = _to_float(bestB.get("score"), 0.0)

                    _pub(
                        run_id,
                        {
                            "type": "stage_best",
                            "stage": "B",
                            "pair": {"symbol": sym, "interval": iv},
                            "score": scoreB,
                            "combo": {
                                "choices": combo,
                                "meta": metaC,
                            },
                            "mode": mode,
                        },
                    )

                    if scoreB > best_score:
                        best_score = scoreB
                        best_overall = {"best": bestB}

                final_best = (best_overall or {}).get("best", {}) or {}
                best = final_best

        elif strategy in ("fast", "deep"):
            trials = n_trials_default if strategy == "fast" else max(
                n_trials_default, 400
            )
            search_ss: Dict[str, Any] = {
                "n_trials": trials,
                "seed": seed_default,
            }
            if timeout_sec_opt is not None:
                search_ss["timeout_sec"] = timeout_sec_opt
            if strategy == "deep":
                if eps_choice > 0:
                    search_ss["eps_choice"] = eps_choice
                if bootstrap_from_history:
                    pri = _load_choice_priors(db, sym, iv)
                    if pri:
                        search_ss["priors"] = pri

            kwargs = dict(
                session_factory=_db,
                run_id=run_id,
                symbol=sym,
                interval=iv,
                cv=cv,
                end=end,
                space_meta=space_meta,
                objective_cfg=oc,
                search=search_ss,
                storage_dir=".cache/optuna",
                on_trial_update=on_trial,
                on_best_update=on_best,
                is_cancelled=lambda: is_cancelled(run_id),
                on_fold_progress=on_fold,
                log_every_pct=log_every_pct,
                mode=mode,
                prefetch_cb=_prefetch_cb,
                runtime=runtime_cfg,
            )
            kwargs = _attach_common_kwargs(kwargs)
            result = run_pair_study(**kwargs)
            best = result.get("best", {}) or {}
        else:
            # single-stage default
            kwargs = dict(
                session_factory=_db,
                run_id=run_id,
                symbol=sym,
                interval=iv,
                cv=cv,
                end=end,
                space_meta=space_meta,
                objective_cfg=oc,
                search={
                    "n_trials": n_trials_default,
                    "seed": seed_default,
                    **(
                        {"timeout_sec": timeout_sec_opt}
                        if timeout_sec_opt is not None
                        else {}
                    ),
                },
                storage_dir=".cache/optuna",
                on_trial_update=on_trial,
                on_best_update=on_best,
                is_cancelled=lambda: is_cancelled(run_id),
                on_fold_progress=on_fold,
                log_every_pct=log_every_pct,
                mode=mode,
                prefetch_cb=_prefetch_cb,
                runtime=runtime_cfg,
            )
            kwargs = _attach_common_kwargs(kwargs)
            result = run_pair_study(**kwargs)
            best = result.get("best", {}) or {}

        # Persist OptResult bila ada best
        if best:
            _persist_opt_results(
                db,
                run_id,
                sym,
                iv,
                best.get("params", {}) or {},
                best.get("folds", []) or [],
                best.get("extra"),
                )

        # Simpan incremental state
        if incr_enabled and last_end is not None:
            _save_pair_state(
                sym,
                iv,
                {
                    "last_end": last_end,
                    "space_hash": space_hash,
                    "catalog_version": catalog_version,
                    "run_id": run_id,
                },
            )

        # SSE pair_done
        _pub(
            run_id,
            {
                "type": "pair_done",
                "pair": {"symbol": sym, "interval": iv},
                "idx": pair_idx,
                "total": pair_total,
                "best": best,
                "mode": mode,
            },
        )

        # (Opsional) update progress di OptRun (baik sukses maupun error/skip)
        try:
            _update_progress(
                db,
                run_id,
                pair_done_inc=1,
                best={"symbol": sym, "interval": iv, **(best or {})}
                if best
                else None,
            )
        except Exception:
            pass

        return {
            "symbol": sym,
            "interval": iv,
            "best": best,
            "skipped": False,
            "last_end": last_end,
        }

    except SoftTimeLimitExceeded:
        _pub(
            run_id,
            {
                "type": "pair_error",
                "pair": {"symbol": sym, "interval": iv},
                "error": "SoftTimeLimitExceeded",
            },
        )
        # walaupun timeout, tetap naikkan progress supaya konsisten
        try:
            _update_progress(db, run_id, pair_done_inc=1, best=None)
        except Exception:
            pass
        return {
            "symbol": sym,
            "interval": iv,
            "best": None,
            "skipped": True,
            "error": "time_limit",
        }
    except Exception as e:
        _pub(
            run_id,
            {
                "type": "pair_error",
                "pair": {"symbol": sym, "interval": iv},
                "error": f"{type(e).__name__}: {e}",
            },
        )
        # error per pair juga tetap dihitung selesai untuk progress
        try:
            _update_progress(db, run_id, pair_done_inc=1, best=None)
        except Exception:
            pass
        return {
            "symbol": sym,
            "interval": iv,
            "best": None,
            "skipped": True,
            "error": f"{type(e).__name__}: {e}",
        }
    finally:
        try:
            db.close()
        except Exception:
            pass


# =====================================================================================
# Celery Task finalizer: dijalankan otomatis oleh chord setelah semua pair selesai
# =====================================================================================

@celery_app.task(name="task_finalize_wfo")
def task_finalize_wfo(
        pair_results: List[Dict[str, Any]],
        run_id: str,
        body_v2: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Dipanggil otomatis oleh Celery chord setelah SEMUA task_run_wfo_pair selesai.

    pair_results = list hasil dari masing-masing task_run_wfo_pair:
      {
        "symbol": "...",
        "interval": "...",
        "best": {...} | None,
        "skipped": bool,
        "last_end": "..."
      }

    Job:
    - Mark OptRun.status = done
    - Kumpulkan best per pair
    - Publish preset ke IndicatorPresetCurrent
    - Update OptRun.metrics_json.publish & publish_info_json
    """
    db = _db()
    updated_state: Dict[str, Any] = {
        "ok": False,
        "run_id": run_id,
        "status": "running",
        "reason": "init",
        "error": None,
        "pairs": {
            "total": len(list(body_v2.get("symbols") or []))
                     * len(list(body_v2.get("intervals") or [])),
            "done": len(pair_results or []),
        },
        "best_samples": [],
        "publish": None,
    }

    try:
        publish_cfg = dict(body_v2.get("publish") or {})
        preset_name = publish_cfg.get("preset_name")
        per_regime = bool(publish_cfg.get("per_regime", False))

        incr_body = dict(body_v2.get("incremental") or {})
        incr_enabled = bool(incr_body.get("enabled", True))

        # Info ke UI bahwa kita masuk fase finalisasi
        _pub(
            run_id,
            {
                "type": "status",
                "status": "finalizing",
                "run_id": run_id,
            },
        )

        # Mark run di DB sebagai done (high-level)
        row = (
            db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
            .scalar_one_or_none()
        )
        if row:
            row.status = "done"
            row.ended_at = _now_wib()
            row.updated_at = _now_wib()
            db.commit()

        # Kumpulkan "best" per pair untuk publish preset
        best_rows_for_publish: List[Dict[str, Any]] = []

        for res in pair_results or []:
            if not isinstance(res, dict):
                continue

            sym = res.get("symbol")
            iv = res.get("interval")
            best = res.get("best") or {}

            if not sym or not iv or not best:
                continue

            params = _json_sanitize((best.get("params") or {})) or {}
            if not params:
                continue

            choices_map, _ = _extract_choices_from_params(params)

            best_rows_for_publish.append(
                {
                    "symbol": sym,
                    "interval": iv,
                    "params": params,
                    "group_choices_json": choices_map or None,
                }
            )

            # Simpan sample kecil untuk debug/insight
            best_safe = dict(best)
            if "params" in best_safe:
                best_safe["params"] = _safe_params(best_safe.get("params") or {})
            updated_state["best_samples"].append(
                {"symbol": sym, "interval": iv, **best_safe}
            )

        # Mulai fase publish preset
        _pub(
            run_id,
            {
                "type": "publish_begin",
                "run_id": run_id,
                "preset_name": preset_name,
                "per_regime": per_regime,
            },
        )

        publish_info = {
            "ok": False,
            "note": None,
            "preset_name": preset_name,
            "per_regime": per_regime,
        }
        saved = 0

        try:
            from backend.db.presets_dao import (
                bulk_upsert_indicator_presets_from_opt_top,
            )  # type: ignore

            if best_rows_for_publish:
                with SessionLocal() as sdb:
                    saved = bulk_upsert_indicator_presets_from_opt_top(
                        sdb,
                        top_rows=best_rows_for_publish,
                        base_preset_name=preset_name,
                        run_id=run_id,
                        per_regime=per_regime,
                        default_author="wfo",
                    )
                    sdb.commit()

                publish_info.update(
                    {
                        "ok": saved > 0,
                        "note": f"saved={int(saved)}",
                    }
                )
            else:
                # Tidak ada best baru. Kalau incremental mode ON, ini bukan error.
                if incr_enabled:
                    publish_info.update(
                        {"ok": True, "note": "no new bars; preset unchanged"}
                    )
                else:
                    publish_info.update(
                        {"ok": False, "note": "no top rows to publish"}
                    )
        except Exception as e:
            publish_info.update(
                {"ok": False, "note": f"presets_dao error: {type(e).__name__}: {e}"}
            )

        # Broadcast hasil publish
        if publish_info["ok"]:
            _pub(run_id, {"type": "publish_ok", **publish_info})
        else:
            _pub(run_id, {"type": "publish_error", **publish_info})

        # Update OptRun.metrics_json.publish + publish_info_json
        try:
            row = (
                db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
                .scalar_one_or_none()
            )
            if row:
                mets = dict(row.metrics_json or {})
                mets["publish"] = {
                    "ok": bool(publish_info.get("ok")),
                    "note": publish_info.get("note"),
                    "preset_name": preset_name,
                    "per_regime": per_regime,
                    "saved": int(saved or 0),
                    "at": _now_wib().isoformat(),
                }
                row.metrics_json = mets
                row.published_at = _now_wib()
                row.publish_info_json = publish_info
                row.updated_at = _now_wib()
                db.commit()
        except Exception:
            pass

        updated_state["ok"] = True
        updated_state["status"] = "done"
        updated_state["reason"] = "done"
        updated_state["publish"] = publish_info

        _pub(run_id, {"type": "status", "status": "done", "run_id": run_id})
        return updated_state

    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        tb = _shrink_text(traceback.format_exc(), 12000)

        # Catat error di OptRun.metrics_json
        try:
            row = (
                db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
                .scalar_one_or_none()
            )
            if row:
                mets = dict(row.metrics_json or {})
                mets["error"] = msg
                mets["traceback"] = tb
                row.metrics_json = mets
                row.status = "failed"
                row.updated_at = _now_wib()
                row.ended_at = _now_wib()
                db.commit()
        except Exception:
            pass

        updated_state["ok"] = False
        updated_state["status"] = "failed"
        updated_state["reason"] = "error"
        updated_state["error"] = msg
        updated_state["traceback"] = tb
        _pub(run_id, {"type": "error", "run_id": run_id, "error": msg})
        return updated_state

    finally:
        try:
            db.close()
        except Exception:
            pass


# =====================================================================================
# Public sync helper: run WFO tanpa Celery (untuk test / CLI)
# =====================================================================================

def run_wfo_v2(run_id: str, body_v2: Dict[str, Any]) -> Dict[str, Any]:
    """
    Jalankan WFO V2 secara sinkron tanpa Celery.

    Cocok untuk:
    - tools/test_incremental_flow.py (bila mau non-Celery)
    - script CLI lokal (tanpa worker Celery)

    Di sini tetap memanggil _start_wfo_impl yang SEQUENTIAL per pair.
    """
    return _start_wfo_impl(run_id, body_v2, task_id=None)


# =====================================================================================
# Celery Task wrapper: start WFO (V2 payload) - ORKESTRATOR CHORD
# =====================================================================================

@celery_app.task(name="task_start_wfo")
def task_start_wfo(run_id: str, body_v2: Dict[str, Any]) -> Dict[str, Any]:
    """
    Orkestrator WFO multi-pair (V2) via Celery chord.

    Desain:
    - _ensure_run_header() → set OptRun.status='running', progress.pair_total
    - Broadcast SSE 'status=started'
    - Buat group(task_run_wfo_pair.s(...)) untuk semua (symbol, interval)
    - Bungkus dengan chord(...)(task_finalize_wfo.s(run_id, body_v2))
      sehingga setelah SEMUA pair selesai:
        * task_finalize_wfo akan:
            - gabungkan hasil per pair,
            - update OptRun.metrics_json,
            - publish preset.
    """
    try:
        tid = current_task.request.id  # type: ignore[attr-defined]
    except Exception:
        tid = str(uuid.uuid4())

    symbols: List[str] = list(body_v2.get("symbols") or [])
    intervals: List[str] = list(body_v2.get("intervals") or [])

    # Pastikan OptRun header ada + progress pair_total
    db = _db()
    try:
        _ensure_run_header(db, run_id, body_v2)
    finally:
        try:
            db.close()
        except Exception:
            pass

    # Beritahu UI bahwa WFO sudah start
    _pub(run_id, {"type": "status", "status": "started", "run_id": run_id})

    jobs = []
    pair_idx = 0
    pair_total = len(symbols) * len(intervals)

    for sym in symbols:
        for iv in intervals:
            pair_idx += 1
            jobs.append(
                task_run_wfo_pair.s(
                    run_id,
                    body_v2,
                    sym,
                    iv,
                    pair_idx,
                    pair_total,
                )
            )

    if jobs:
        # Jalankan semua pair secara paralel di worker berbeda,
        # lalu otomatis panggil task_finalize_wfo di akhir.
        ch = chord(jobs)(task_finalize_wfo.s(run_id, body_v2))

        # Simpan id chord aggregator untuk revoke_run()
        _set_task_id(run_id, ch.id)

        return {
            "run_id": run_id,
            "task_id": ch.id,
            "status": "started",
            "via": "celery_chord",
            "sse": True,
        }
    else:
        # Tidak ada pasangan symbol-interval -> langsung mark done
        db = _db()
        try:
            row = (
                db.execute(select(m.OptRun).where(m.OptRun.run_id == run_id))
                .scalar_one_or_none()
            )
            if row:
                row.status = "done"
                row.ended_at = _now_wib()
                row.updated_at = _now_wib()
                db.commit()
        finally:
            try:
                db.close()
            except Exception:
                pass

        _pub(run_id, {"type": "status", "status": "done", "run_id": run_id})
        _set_task_id(run_id, tid)

        return {
            "run_id": run_id,
            "task_id": tid,
            "status": "done",
            "via": "no_pairs",
            "sse": True,
        }


# =====================================================================================
# Cancel / Revoke
# =====================================================================================

@celery_app.task(name="task_revoke_placeholder")
def task_revoke_placeholder() -> None:
    # pragma: no cover
    return None


def revoke_run(run_id: str, terminate: bool = True) -> Dict[str, Any]:
    """
    Set cancel-flag dan (opsional) revoke task lewat Celery control bila task id tersedia.
    """
    set_cancel_flag(run_id, True)
    tid = _get_task_id(run_id)
    if not tid:
        return {"run_id": run_id, "status": "cancel_flag_set"}

    try:
        celery_app.control.revoke(tid, terminate=terminate, signal="SIGTERM")
        return {"run_id": run_id, "status": "revoked"}
    except Exception as e:
        return {
            "run_id": run_id,
            "status": "cancel_flag_set",
            "note": f"revoke_error: {e}",
        }
