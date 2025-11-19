# tools/test_incremental_flow.py
from __future__ import annotations

import os
import sys
import json
import time
import argparse
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# ------------------------------------------------------------
# Pastikan root repo (punya folder 'backend/') ada di sys.path
# ------------------------------------------------------------
def _ensure_repo_root_on_path() -> str:
    here = Path(__file__).resolve()
    for parent in [here.parent] + list(here.parents)[1:6]:
        if (parent / "backend").exists() and (parent / "backend" / "db" / "session.py").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return str(parent)
    fallback = here.parent.parent
    if str(fallback) not in sys.path:
        sys.path.insert(0, str(fallback))
    return str(fallback)

REPO_ROOT = _ensure_repo_root_on_path()

# HTTP
try:
    import requests
except Exception:
    print("Please install requests: pip install requests")
    raise

# DB & Models
try:
    from sqlalchemy import select, func
    from backend.db.session import SessionLocal
    from backend.db import models as m
except Exception:
    print("ERROR: gagal import SessionLocal/models.")
    print(f"Hint: jalankan dari root repo atau set PYTHONPATH ke: {REPO_ROOT}")
    raise

# Redis (opsional)
try:
    import redis
except Exception:
    redis = None

# ------------------------------------------------------------
# Konfigurasi via ENV
# ------------------------------------------------------------
API_BASE = os.getenv("API_BASE", "http://localhost:8000").rstrip("/")
API_PREFIX = os.getenv("API_PREFIX", "/api/v1").rstrip("/")
API_TOKEN = os.getenv("API_TOKEN", "")
REDIS_URL = os.getenv("REDIS_URL", os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0"))

DEFAULT_WFO_START = [
    f"{API_PREFIX}/opt/wfo/start",
    f"{API_PREFIX}/opt/run/v2",
    f"{API_PREFIX}/opt/start",
    f"{API_PREFIX}/opt/run",
    f"{API_PREFIX}/wfo/run/v2",
    f"{API_PREFIX}/wfo/run",
    f"{API_PREFIX}/wfo/start",
]
DEFAULT_LEARN = [
    f"{API_PREFIX}/learn/bulk",
    f"{API_PREFIX}/bulk/learn",
]
DEFAULT_WFO_STATUS_PATTERNS = [
    f"{API_PREFIX}/opt/runs/{{run_id}}",
    f"{API_PREFIX}/opt/status/{{run_id}}",
    f"{API_PREFIX}/wfo/status/{{run_id}}",
    f"{API_PREFIX}/opt/run/{{run_id}}",
]
DEFAULT_REGIME_REBUILD = [
    f"{API_PREFIX}/regime/rebuild",
    f"{API_PREFIX}/regimes/rebuild",
    f"{API_PREFIX}/regime/bulk/rebuild",
]

# ------------------------------------------------------------
# Util HTTP
# ------------------------------------------------------------
def _headers() -> Dict[str, str]:
    h = {"Content-Type": "application/json"}
    if API_TOKEN:
        h["Authorization"] = f"Bearer {API_TOKEN}"
    return h

def _full_url(path: str) -> str:
    if path.startswith(("http://", "https://")):
        return path
    return API_BASE + path

def http_post_json(path: str, payload: Dict[str, Any], timeout=180) -> Tuple[int, Dict[str, Any]]:
    url = _full_url(path)
    r = requests.post(url, data=json.dumps(payload), headers=_headers(), timeout=timeout)
    try:
        data = r.json()
    except Exception:
        data = {"text": r.text}
    return r.status_code, data

def http_get_json(path: str, timeout=30) -> Tuple[int, Dict[str, Any]]:
    url = _full_url(path)
    r = requests.get(url, headers=_headers(), timeout=timeout)
    try:
        data = r.json()
    except Exception:
        data = {"text": r.text}
    return r.status_code, data

def sha1_of(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")

# ------------------------------------------------------------
# OpenAPI autodiscovery
# ------------------------------------------------------------
def discover_endpoints() -> Dict[str, Any]:
    """
    Cari:
      - learn bulk endpoint (POST)
      - WFO start endpoints (POST, tanpa {run_id})
      - WFO status endpoints (GET, dengan {run_id}) — exclude SSE/stream
      - Regime rebuild endpoint (POST, tanpa {run_id})
    """
    out = {
        "learn": None,
        "wfo_start": [],
        "wfo_status": [],
        "regime_rebuild": None,
    }
    code, data = http_get_json("/openapi.json", timeout=10)
    if code != 200 or not isinstance(data, dict) or "paths" not in data:
        out["learn"] = DEFAULT_LEARN[0]
        out["wfo_start"] = DEFAULT_WFO_START[:]
        out["wfo_status"] = DEFAULT_WFO_STATUS_PATTERNS[:]
        out["regime_rebuild"] = DEFAULT_REGIME_REBUILD[0]
        return out

    paths: Dict[str, Any] = data.get("paths") or {}

    def _has(pobj: Dict[str, Any], method: str) -> bool:
        return method.lower() in {k.lower() for k in pobj.keys()}

    for p, pobj in paths.items():
        if not isinstance(pobj, dict):
            continue
        plower = p.lower()
        full = p if p.startswith("/") else "/" + p
        if not full.startswith(API_PREFIX + "/"):
            full = API_PREFIX + (full if full.startswith("/") else ("/" + full))

        # learn bulk (POST)
        if _has(pobj, "post") and ("learn" in plower) and ("bulk" in plower):
            out["learn"] = full

        # WFO start (POST, tanpa {run_id})
        if _has(pobj, "post") and (("opt" in plower) or ("wfo" in plower)) and (("start" in plower) or ("run" in plower)):
            if "{run_id" not in plower:
                out["wfo_start"].append(full)

        # WFO status (GET, dengan {run_id}) — exclude SSE/event/stream
        if _has(pobj, "get") and (("opt" in plower) or ("wfo" in plower)) and "{run_id" in plower:
            if any(x in plower for x in ("events", "event", "sse", "stream")):
                continue
            out["wfo_status"].append(full)

        # Regime rebuild (POST, tanpa {run_id})
        if _has(pobj, "post") and ("regime" in plower) and any(x in plower for x in ("rebuild", "refresh", "recompute", "build")):
            if "{" not in plower:
                out["regime_rebuild"] = full

    if not out["learn"]:
        out["learn"] = DEFAULT_LEARN[0]
    if not out["wfo_start"]:
        out["wfo_start"] = DEFAULT_WFO_START[:]

    # Merge dengan default pattern status (unik)
    seen = set()
    merged = []
    for x in out["wfo_status"] + DEFAULT_WFO_STATUS_PATTERNS:
        if x not in seen:
            seen.add(x)
            merged.append(x)
    out["wfo_status"] = merged

    if not out["regime_rebuild"]:
        out["regime_rebuild"] = DEFAULT_REGIME_REBUILD[0]

    return out

# ------------------------------------------------------------
# DB helpers
# ------------------------------------------------------------
def db_session():
    return SessionLocal()

def get_last_price_end(db, symbol: str, interval: str) -> Optional[datetime]:
    try:
        q = select(func.max(m.StockPrice.ts)).where(
            m.StockPrice.symbol == symbol,
            m.StockPrice.interval == interval
        )
        return db.execute(q).scalar()
    except Exception:
        return None

def get_feature_max_end(db, symbol: str, interval: str) -> Optional[datetime]:
    try:
        if not hasattr(m, "FeatureCache"):
            return None
        q = select(func.max(m.FeatureCache.end_ts)).where(
            m.FeatureCache.symbol == symbol,
            m.FeatureCache.interval == interval
        )
        return db.execute(q).scalar()
    except Exception:
        return None

def count_opt_results(db, run_id: str) -> int:
    try:
        if not hasattr(m, "OptResult"):
            return 0
        q = select(func.count()).select_from(m.OptResult).where(m.OptResult.run_id == run_id)
        return int(db.execute(q).scalar() or 0)
    except Exception:
        return 0

def read_optrun_row(db, run_id: str):
    try:
        if not hasattr(m, "OptRun"):
            return None
        q = select(m.OptRun).where(m.OptRun.run_id == run_id)
        return db.execute(q).scalar_one_or_none()
    except Exception:
        return None

# ---------- Regime model helpers (heuristic discovery) ----------
_regime_model_cache: Optional[Dict[str, Any]] = None

def discover_regime_model() -> Optional[Dict[str, Any]]:
    """
    Coba temukan model regime di backend.db.models secara heuristik:
      - Punya kolom 'symbol' & 'interval'
      - Punya salah satu kolom end_ts/end/end_time/ts_end
      - Punya salah satu kolom start_ts/start/start_time/ts_start
      - Ada kolom yang mengandung 'regime'/'state'/'label'
    """
    global _regime_model_cache
    if _regime_model_cache is not None:
        return _regime_model_cache

    try:
        for attr_name in dir(m):
            if attr_name.startswith("_"):
                continue
            model = getattr(m, attr_name, None)
            table = getattr(model, "__table__", None)
            if table is None:
                continue
            try:
                colnames = {c.name for c in table.columns}
            except Exception:
                continue

            if "symbol" not in colnames or "interval" not in colnames:
                continue

            label_candidates = [c for c in colnames if any(k in c.lower() for k in ("regime", "state", "label"))]
            if not label_candidates:
                continue

            start_candidates = [c for c in colnames if c in ("start_ts", "start", "start_time", "ts_start")]
            end_candidates = [c for c in colnames if c in ("end_ts", "end", "end_time", "ts_end")]
            if not start_candidates or not end_candidates:
                continue

            info = {
                "model": model,
                "model_name": attr_name,
                "symbol_col": "symbol",
                "interval_col": "interval",
                "start_col": start_candidates[0],
                "end_col": end_candidates[0],
                "label_col": label_candidates[0],
            }
            _regime_model_cache = info
            return info
    except Exception:
        _regime_model_cache = None
        return None

    _regime_model_cache = None
    return None

def count_regimes_for_pair(db, symbol: str, interval: str) -> Optional[int]:
    info = discover_regime_model()
    if not info:
        return None
    try:
        Model = info["model"]
        sym_col = getattr(Model, info["symbol_col"])
        int_col = getattr(Model, info["interval_col"])
        q = select(func.count()).select_from(Model).where(sym_col == symbol, int_col == interval)
        return int(db.execute(q).scalar() or 0)
    except Exception:
        return None

def get_last_regime_end(db, symbol: str, interval: str) -> Optional[datetime]:
    info = discover_regime_model()
    if not info:
        return None
    try:
        Model = info["model"]
        sym_col = getattr(Model, info["symbol_col"])
        int_col = getattr(Model, info["interval_col"])
        end_col = getattr(Model, info["end_col"])
        q = select(func.max(end_col)).where(sym_col == symbol, int_col == interval)
        return db.execute(q).scalar()
    except Exception:
        return None

# ------------------------------------------------------------
# Status helpers (HTTP)
# ------------------------------------------------------------
_DONE_SET = {"done", "success", "succeeded", "finished", "complete", "completed"}
_FAIL_SET = {"failed", "error", "aborted", "stopped", "cancelled", "canceled", "timeout"}

def _norm_status(obj: Any) -> Optional[str]:
    """
    Normalisasi status jadi: 'done' | 'failed' | 'running' | 'pending' | None
    """
    if obj is None:
        return None
    if isinstance(obj, str):
        s = obj.lower()
        if s in _DONE_SET: return "done"
        if s in _FAIL_SET: return "failed"
        if s in {"pending", "queued", "received", "started", "running"}: return "running"
        return s
    if isinstance(obj, dict):
        for k in ("status", "state", "task_status", "task_state", "result_status", "reason"):
            if k in obj and isinstance(obj[k], str):
                n = _norm_status(obj[k])
                if n: return n
        if "result" in obj and isinstance(obj["result"], dict):
            n = _norm_status(obj["result"])
            if n: return n
    return None

def http_probe_status(run_id: str, status_endpoints: List[str]) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    """
    GET ke beberapa endpoint status (non-SSE). Return:
      (normalized_status, raw_json, endpoint_used)
    """
    for tmpl in status_endpoints:
        path = tmpl.replace("{run_id}", run_id)
        code, data = http_get_json(path, timeout=10)
        if 200 <= code < 300:
            st = _norm_status(data) or _norm_status(data.get("data")) if isinstance(data, dict) else None
            if st:
                return st, data, path
    return None, None, None

# ------------------------------------------------------------
# API helpers
# ------------------------------------------------------------
def _default_indicators_by_group() -> Dict[str, List[str]]:
    return {
        "trend": ["EMA", "HMA"],
        "momentum": ["MACD"],
        "volume": ["VolumeSpike"],
        "support": ["Donchian"],
    }

def call_bulk_learn(learn_endpoint: str, symbols: List[str], intervals: List[str], lookback_bars: int = 600) -> Tuple[int, Dict[str, Any]]:
    payload = {
        "symbols": symbols,
        "intervals": intervals,
        "lookback_bars": lookback_bars,
        "runtime": {"compute_subset": True},
        "incremental": {"enabled": True, "only_delta": True}
    }
    return http_post_json(learn_endpoint, payload)

def start_wfo_with_candidates(
        candidates: List[str],
        symbols: List[str],
        intervals: List[str],
        mode: str,
        preset_name: str,
        end: Optional[str] = None,
        reuse_meta: Optional[Dict[str, Any]] = None
) -> Tuple[str, str, Dict[str, Any], Optional[str]]:
    indicators_by_group = _default_indicators_by_group()
    meta = reuse_meta or {
        "catalog_version": "v1",
        "space_hash": sha1_of(indicators_by_group),
        "indicators_hash": sha1_of(indicators_by_group),
    }
    body = {
        "symbols": symbols,
        "intervals": intervals,
        "mode": mode,
        "end": end,
        "indicators_by_group": indicators_by_group,
        "search": {
            "strategy": "hybrid",
            "n_trials": 120,
            "stage_a_trials": 40,
            "stage_b_trials": 120,
            "top_k_combos": 2,
            "seed": 42 if reuse_meta is None else 99,
            "bootstrap_from_history": True
        },
        "cv": {"scheme": "rolling", "folds": 4, "step_days": 20},
        "objective": {"weights": None, "dd_penalty": 0.0, "pf_bonus": 0.05},
        "runtime": {"compute_subset": True, "ensure_fetch_before_wfo": True, "log_every_pct": 5, "lookback_bars": 700},
        "incremental": {"enabled": True, "allow_backfill_days": 90, "hard_rebuild_if_catalog_major_changed": True},
        "meta": meta,
        "publish": {"preset_name": preset_name, "per_regime": False}
    }
    last_err = None
    for ep in candidates:
        code, data = http_post_json(ep, body)
        if 200 <= code < 300 and isinstance(data, dict):
            run_id = str(data.get("run_id") or data.get("id") or data.get("task_id") or data.get("uuid") or "")
            task_id = str(data.get("task_id") or "")
            if run_id:
                return ep, run_id, data, (task_id or None)
        last_err = (ep, code, data)
    raise RuntimeError(f"Gagal memanggil WFO pada semua endpoint kandidat. Terakhir: {last_err}")

def call_regime_rebuild(regime_endpoint: str, symbol: str, interval: str, end: Optional[str]) -> Tuple[int, Dict[str, Any]]:
    """
    Panggil endpoint regime rebuild dengan beberapa variasi payload agar robust
    terhadap perbedaan skema di backend.
    """
    if not regime_endpoint:
        return 0, {"error": "no regime endpoint configured"}

    payloads = []

    # Varian umum (bulk-style)
    payloads.append({
        "symbols": [symbol],
        "intervals": [interval],
        "end": end,
    })

    # Varian single
    payloads.append({
        "symbol": symbol,
        "interval": interval,
        "end": end,
    })

    # Varian minimal tanpa end
    payloads.append({
        "symbols": [symbol],
        "intervals": [interval],
    })

    last_code = 0
    last_data: Dict[str, Any] = {}
    for body in payloads:
        code, data = http_post_json(regime_endpoint, body, timeout=300)
        last_code, last_data = code, data
        if 200 <= code < 300:
            return code, data
        # Untuk 4xx, coba varian payload lain
        if code in (400, 404, 405, 422):
            continue

    return last_code, last_data

# ------------------------------------------------------------
# Wait logic: DB-first, HTTP-fallback, short-circuit
# ------------------------------------------------------------
def wait_wfo_done_smart(db, run_id: str, status_endpoints: List[str], timeout_sec: int = 7200, poll_sec: int = 5) -> Dict[str, Any]:
    """
    1) Cek DB tabel OptRun (kalau ada).
    2) Kalau belum jelas, cek HTTP status endpoints non-SSE.
    3) Ulang sampai done/failed/aborted atau timeout.
    """
    t0 = time.time()
    used_endpoint = None
    last_http_state = None

    while True:
        # 1) DB
        row = read_optrun_row(db, run_id)
        if row is not None:
            st = (getattr(row, "status", "") or "").lower()
            if st in _DONE_SET:
                return {"status": "done", "via": "db", "row": row, "endpoint": used_endpoint}
            if st in _FAIL_SET:
                return {"status": "failed", "via": "db", "row": row, "endpoint": used_endpoint}

        # 2) HTTP fallback
        st_http, raw_http, ep_used = http_probe_status(run_id, status_endpoints)
        if st_http:
            last_http_state = st_http
            used_endpoint = ep_used or used_endpoint
            if st_http == "done":
                return {"status": "done", "via": "http", "row": None, "endpoint": used_endpoint, "raw": raw_http}
            if st_http == "failed":
                return {"status": "failed", "via": "http", "row": None, "endpoint": used_endpoint, "raw": raw_http}

        # 3) timeout?
        if (time.time() - t0) > timeout_sec:
            return {
                "status": "timeout",
                "via": ("http" if used_endpoint else "db"),
                "row": row,
                "endpoint": used_endpoint,
                "last_http": last_http_state,
            }
        time.sleep(poll_sec)

# ------------------------------------------------------------
# Pair state (Redis) & preset check
# ------------------------------------------------------------
def read_pair_state(symbol: str, interval: str) -> Dict[str, Any]:
    if redis is None:
        return {}
    try:
        r = redis.StrictRedis.from_url(REDIS_URL, decode_responses=True)
        key = f"opt:pairstate:{symbol}:{interval}"
        raw = r.hgetall(key)
        out = {}
        for k, v in (raw or {}).items():
            try:
                out[k] = json.loads(v)
            except Exception:
                out[k] = v
        return out
    except Exception:
        return {}

def find_preset_any(
        db,
        preset_name: str,
        symbol: Optional[str] = None,
        interval: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Cari preset yang dipublish di DB, tanpa bergantung langsung ke struktur tabel tertentu.
    Strategi:
      - Scan semua ORM model di backend.db.models yang punya kolom 'preset_name' atau 'name'.
      - Kalau ada kolom 'symbol' dan/atau 'interval', ikut difilter.
      - Kalau minimal satu row match → dianggap preset sudah tersimpan.
    """
    out: Dict[str, Any] = {"found": False, "where": None, "count": 0}
    try:
        checked: List[str] = []
        for attr_name in dir(m):
            if attr_name.startswith("_"):
                continue
            model = getattr(m, attr_name, None)
            table = getattr(model, "__table__", None)
            if table is None:
                continue
            try:
                colnames = {c.name for c in table.columns}
            except Exception:
                continue

            # Hanya model yang jelas-jelas terkait preset/config (punya name/preset_name)
            if "preset_name" in colnames:
                name_col = "preset_name"
            elif "name" in colnames:
                name_col = "name"
            else:
                continue

            checked.append(attr_name)

            # Susun kondisi
            conds = [getattr(model, name_col) == preset_name]
            if symbol and "symbol" in colnames:
                conds.append(getattr(model, "symbol") == symbol)
            if interval and "interval" in colnames:
                conds.append(getattr(model, "interval") == interval)

            try:
                q = select(model).where(*conds)
                rows = db.execute(q).scalars().all()
            except Exception:
                continue

            if rows:
                out.update({
                    "found": True,
                    "where": attr_name,
                    "count": len(rows),
                })
                return out

        # Tidak ketemu di model-model yang discan
        if checked:
            out["checked_models"] = checked
    except Exception:
        pass
    return out

# ------------------------------------------------------------
# Main test flow
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Test incremental delta-only untuk learn/bulk, regime & WFO + verifikasi preset."
    )
    parser.add_argument("--symbol", default="RAJA")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--preset", default="TEST_PRESET_AUTO")
    parser.add_argument("--mode", default="intraday", choices=["intraday", "swing", "scalping"])
    parser.add_argument("--end", default=None, help="YYYY-MM-DD (optional, disarankan untuk hasil deterministik)")
    parser.add_argument("--timeout", type=int, default=7200, help="timeout WFO (detik)")
    args = parser.parse_args()

    symbol = args.symbol.upper()
    interval = args.interval
    preset_name = args.preset
    mode = args.mode
    end = args.end

    print(f"=== Test Start === {now_iso()}")
    print(f"REPO_ROOT on sys.path: {REPO_ROOT}")
    print(f"API_BASE = {API_BASE}  API_PREFIX = {API_PREFIX}")
    print(f"SYMBOL={symbol} INTERVAL={interval} MODE={mode} PRESET={preset_name} END={end}")

    ep = discover_endpoints()
    learn_ep: str = ep["learn"]
    wfo_start_candidates: List[str] = ep["wfo_start"]
    wfo_status_endpoints: List[str] = ep["wfo_status"]
    regime_ep: Optional[str] = ep.get("regime_rebuild")

    print(f"[INFO] Discovered learn endpoint: {learn_ep}")
    print(f"[INFO] Discovered WFO start candidates: {wfo_start_candidates}")
    print(f"[INFO] Discovered WFO status endpoints: {wfo_status_endpoints}")
    print(f"[INFO] Discovered Regime rebuild endpoint: {regime_ep}")

    db = db_session()
    try:
        # ---------- Precheck data ----------
        last_px_end = get_last_price_end(db, symbol, interval)
        if not last_px_end:
            print(f"[FAIL] Tidak ada data StockPrice untuk {symbol} {interval}. Prefetch/ingest dulu.")
            sys.exit(1)
        print(f"[INFO] Last price end in DB: {last_px_end}")

        # ---------- LEARN #1 ----------
        print("\n[STEP] LEARN #1 (delta-only ON)")
        code1, data1 = call_bulk_learn(learn_ep, [symbol], [interval], lookback_bars=700)
        print(f"[HTTP] {learn_ep} -> {code1}, resp keys={list((data1 or {}).keys())}")
        if code1 >= 400:
            print("[FAIL] learn/bulk #1 HTTP error:", data1)
            sys.exit(1)

        feat_end_1 = get_feature_max_end(db, symbol, interval)
        fd_map1 = {(d.get("symbol"), d.get("interval")): d for d in (data1.get("feature_details") or [])}
        fd1 = fd_map1.get((symbol, interval)) or {}
        api_feat_before_1 = fd1.get("feature_last_before")
        api_feat_after_1 = fd1.get("feature_last_after")
        print(f"[INFO] FeatureCache DB after LEARN#1: {feat_end_1} | API before/after: {api_feat_before_1} -> {api_feat_after_1}")

        # ---------- LEARN #2 (expected SKIP) ----------
        print("\n[STEP] LEARN #2 (delta-only ON, expected SKIP)")
        code2, data2 = call_bulk_learn(learn_ep, [symbol], [interval], lookback_bars=700)
        print(f"[HTTP] {learn_ep} -> {code2}, resp keys={list((data2 or {}).keys())}")
        if code2 >= 400:
            print("[FAIL] learn/bulk #2 HTTP error:", data2)
            sys.exit(1)

        feat_end_2 = get_feature_max_end(db, symbol, interval)
        fd_map2 = {(d.get("symbol"), d.get("interval")): d for d in (data2.get("feature_details") or [])}
        fd2 = fd_map2.get((symbol, interval)) or {}
        api_feat_before_2 = fd2.get("feature_last_before")
        api_feat_after_2 = fd2.get("feature_last_after")
        print(f"[INFO] FeatureCache DB after LEARN#2: {feat_end_2} | API before/after: {api_feat_before_2} -> {api_feat_after_2}")

        learn_pass = False
        if feat_end_1 and feat_end_2:
            learn_pass = (feat_end_2 == feat_end_1)
        else:
            learn_pass = (api_feat_after_1 is not None and api_feat_after_2 == api_feat_after_1)
        print(f"[RESULT] learn/bulk incremental: {'PASS' if learn_pass else 'CHECK'}")

        # ---------- REGIME rebuild #1 & #2 (incremental) ----------
        print("\n[STEP] Regime rebuild #1 & #2 (incremental check)")
        regime_pass = False
        regime_info = discover_regime_model()
        if not regime_ep:
            print("[WARN] Regime rebuild endpoint tidak ditemukan dari OpenAPI, SKIP regime test.")
        elif not regime_info:
            print("[WARN] Tidak dapat menemukan model regime di backend.db.models, SKIP regime test.")
        else:
            reg_count_0 = count_regimes_for_pair(db, symbol, interval)
            reg_last_0 = get_last_regime_end(db, symbol, interval)
            print(f"[INFO] Regime DB before rebuild: count={reg_count_0} last_end={reg_last_0}")

            code_r1, data_r1 = call_regime_rebuild(regime_ep, symbol, interval, end)
            print(f"[HTTP] Regime rebuild #1 {regime_ep} -> {code_r1}, resp keys={list((data_r1 or {}).keys())}")
            if code_r1 >= 400:
                print("[WARN] Regime rebuild #1 HTTP error, SKIP incremental check:", data_r1)
            else:
                reg_count_1 = count_regimes_for_pair(db, symbol, interval)
                reg_last_1 = get_last_regime_end(db, symbol, interval)
                print(f"[INFO] Regime DB after rebuild#1: count={reg_count_1} last_end={reg_last_1}")

                code_r2, data_r2 = call_regime_rebuild(regime_ep, symbol, interval, end)
                print(f"[HTTP] Regime rebuild #2 {regime_ep} -> {code_r2}, resp keys={list((data_r2 or {}).keys())}")
                if code_r2 >= 400:
                    print("[WARN] Regime rebuild #2 HTTP error:", data_r2)
                else:
                    reg_count_2 = count_regimes_for_pair(db, symbol, interval)
                    reg_last_2 = get_last_regime_end(db, symbol, interval)
                    print(f"[INFO] Regime DB after rebuild#2: count={reg_count_2} last_end={reg_last_2}")

                    regime_pass = bool(
                        (reg_count_1 is not None)
                        and (reg_count_1 > 0)
                        and (reg_last_1 is not None)
                        and (reg_count_2 == reg_count_1)
                        and (reg_last_2 == reg_last_1)
                    )
                    print(f"[RESULT] regime incremental: {'PASS' if regime_pass else 'CHECK'}")

        # ---------- WFO #1 ----------
        print("\n[STEP] Start WFO #1 (optimasi & publish preset)")
        ep1, run_id_1, resp1, task_id_1 = start_wfo_with_candidates(
            wfo_start_candidates, [symbol], [interval], mode, preset_name, end=end, reuse_meta=None
        )
        print(f"[HTTP] WFO#1 endpoint={ep1} run_id={run_id_1} task_id={task_id_1} resp_keys={list((resp1 or {}).keys())}")

        # Short-circuit: bila respon start sudah DONE
        st0 = _norm_status(resp1) or _norm_status(resp1.get("result")) if isinstance(resp1, dict) else None
        if st0 == "done":
            res1 = {"status": "done", "via": "start-response", "endpoint": ep1}
        else:
            res1 = wait_wfo_done_smart(db, run_id_1, wfo_status_endpoints, timeout_sec=args.timeout, poll_sec=5)
        print(f"[INFO] WFO#1 status: {res1.get('status')} via {res1.get('via')} endpoint={res1.get('endpoint')}")
        if res1.get("status") != "done":
            print("[FAIL] WFO#1 tidak selesai dengan status 'done'.")
            sys.exit(1)

        n_opt_1 = count_opt_results(db, run_id_1)
        print(f"[INFO] OptResult rows for run#1 = {n_opt_1} (0 masih mungkin jika server tidak simpan ke tabel ini)")

        # ---------- META untuk run#2 ----------
        row1 = read_optrun_row(db, run_id_1)
        meta1: Dict[str, Any] = {}
        if row1 is not None:
            pj = getattr(row1, "params_json", None)
            if isinstance(pj, str):
                try:
                    pj = json.loads(pj)
                except Exception:
                    pj = None
            if isinstance(pj, dict):
                meta1 = dict(pj.get("meta") or {})
        if not meta1:
            same = _default_indicators_by_group()
            meta1 = {
                "catalog_version": "v1",
                "space_hash": sha1_of(same),
                "indicators_hash": sha1_of(same),
            }
        print(f"[INFO] META for reuse: {meta1}")

        st_before = read_pair_state(symbol, interval)
        if st_before:
            print(f"[INFO] PairState before WFO#2: {st_before}")

        # ---------- WFO #2 (expected skip/no new results) ----------
        print("\n[STEP] Start WFO #2 (reuse META -> expected SKIP/NO NEW OptResult)")
        ep2, run_id_2, resp2, task_id_2 = start_wfo_with_candidates(
            wfo_start_candidates, [symbol], [interval], mode, preset_name, end=end, reuse_meta=meta1
        )
        print(f"[HTTP] WFO#2 endpoint={ep2} run_id={run_id_2} task_id={task_id_2} resp_keys={list((resp2 or {}).keys())}")

        st0b = _norm_status(resp2) or _norm_status(resp2.get("result")) if isinstance(resp2, dict) else None
        if st0b == "done":
            res2 = {"status": "done", "via": "start-response", "endpoint": ep2}
        else:
            res2 = wait_wfo_done_smart(db, run_id_2, wfo_status_endpoints, timeout_sec=args.timeout, poll_sec=5)
        print(f"[INFO] WFO#2 status: {res2.get('status')} via {res2.get('via')} endpoint={res2.get('endpoint')}")
        if res2.get("status") != "done":
            print("[FAIL] WFO#2 tidak selesai dengan status 'done'.")
            sys.exit(1)

        n_opt_2 = count_opt_results(db, run_id_2)
        print(f"[INFO] OptResult rows for run#2 = {n_opt_2}")
        wfo_pass = (n_opt_2 == 0)
        print(f"[RESULT] wfo incremental: {'PASS' if wfo_pass else 'CHECK'}")

        st_after = read_pair_state(symbol, interval)
        if st_after:
            print(f"[INFO] PairState after WFO#2: {st_after}")

        # ---------- Verifikasi preset ----------
        print("\n[STEP] Verifikasi preset publish")
        found: Dict[str, Any] = {"found": False}
        try:
            found = find_preset_any(db, preset_name, symbol=symbol, interval=interval)
        except Exception:
            found = {"found": False}

        preset_pass = bool(found.get("found", False))
        if preset_pass:
            print(
                f"[PASS] Preset '{preset_name}' ditemukan di DB "
                f"(model={found.get('where')}, count={found.get('count')})."
            )
        else:
            print(
                f"[WARN] Preset '{preset_name}' belum ditemukan di DB setelah publish.\n"
                f"       - Cek apakah worker publish.ok=True di log.\n"
                f"       - Cek tabel preset/pair seperti indicator_presets_current / Preset / PresetPair."
            )

        print("\n=== SUMMARY ===")
        print(f"learn/bulk delta-only: {'PASS' if learn_pass else 'CHECK'}")
        print(f"regime incremental: {'PASS' if regime_pass else 'CHECK'}")
        print(f"wfo delta-only (run#2 no results): {'PASS' if wfo_pass else 'CHECK'}")
        print(f"preset published: {'PASS' if preset_pass else 'CHECK'}")
        print("\n=== Test Done ===", now_iso())

    finally:
        try:
            db.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
