# screenerApp/frontend/components/api.py
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timedelta, timezone

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    import streamlit as st
except Exception:
    # fallback bila dipakai di luar Streamlit (mis. unit test)
    class _Dummy:
        secrets = {}
        def cache_data(self, **kwargs):
            # no-op decorator
            def _decor(fn):
                return fn
            return _decor
    st = _Dummy()  # type: ignore


# ===================== Errors =====================
class ApiError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(f"[{status_code}] {message}")
        self.status_code = status_code
        self.message = message


# ===================== Config =====================
def _get_api_base() -> str:
    """
    Prioritas:
    1) st.secrets['api_base']
    2) ENV API_BASE
    3) default: http://localhost:8000/api/v1
    """
    try:
        base = st.secrets.get("api_base", None)  # type: ignore[attr-defined]
        if base:
            return str(base).rstrip("/")
    except Exception:
        pass

    base = os.getenv("API_BASE")
    if base:
        return base.rstrip("/")
    return "http://localhost:8000/api/v1"


def _get_api_token() -> Optional[str]:
    # optional bearer token; aman bila tidak diset
    try:
        tok = st.secrets.get("api_token", None)  # type: ignore[attr-defined]
        if tok:
            return str(tok)
    except Exception:
        pass
    tok = os.getenv("API_TOKEN")
    return str(tok) if tok else None


# ===================== HTTP Session & Helpers =====================
_SESSION: Optional[requests.Session] = None

def _build_retry(total: int = 3, backoff: float = 0.5) -> Retry:
    # Retry hanya untuk GET/DELETE (idempotent). POST tidak diretry agar aman.
    return Retry(
        total=total,
        backoff_factor=backoff,
        status_forcelist=(429, 502, 503, 504),
        allowed_methods=frozenset({"GET", "DELETE"}),
        raise_on_status=False,
        respect_retry_after_header=True,
    )

def _session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        s = requests.Session()
        # Pooling & keep-alive
        pool_conns = int(os.getenv("API_POOL_CONNS", "20"))
        pool_max = int(os.getenv("API_POOL_MAXSIZE", "50"))
        adapter = HTTPAdapter(max_retries=_build_retry(), pool_connections=pool_conns, pool_maxsize=pool_max)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
        s.headers.update({
            "Accept": "application/json",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
            "User-Agent": "screenerApp-frontend/1.1",
        })
        _SESSION = s
    # per-request headers (auth) dipasang di _headers()
    return _SESSION

def _headers() -> Dict[str, str]:
    h: Dict[str, str] = {}
    tok = _get_api_token()
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h

def _timeouts(method: str) -> Tuple[float, float]:
    """
    Mengembalikan tuple (connect_timeout, read_timeout) per method.
    Bisa override via ENV:
      - API_CONNECT_TIMEOUT_GET / API_READ_TIMEOUT_GET
      - API_CONNECT_TIMEOUT_POST / API_READ_TIMEOUT_POST
      - API_CONNECT_TIMEOUT_DELETE / API_READ_TIMEOUT_DELETE
    """
    mu = method.upper()
    def _envf(name: str, default: float) -> float:
        try:
            return float(os.getenv(name, str(default)))
        except Exception:
            return default

    if mu == "GET":
        return (_envf("API_CONNECT_TIMEOUT_GET", 5.0), _envf("API_READ_TIMEOUT_GET", 30.0))
    if mu == "POST":
        # POST (opt/wfo, backtest range) butuh read timeout lebih panjang
        return (_envf("API_CONNECT_TIMEOUT_POST", 5.0), _envf("API_READ_TIMEOUT_POST", 180.0))
    if mu == "DELETE":
        return (_envf("API_CONNECT_TIMEOUT_DELETE", 5.0), _envf("API_READ_TIMEOUT_DELETE", 30.0))
    return (5.0, 60.0)

def _handle_response(r: requests.Response) -> Dict[str, Any]:
    if 200 <= r.status_code < 300:
        try:
            return r.json()
        except Exception:
            # backend selalu JSON, tapi jaga-jaga
            return {}
    # error path
    detail = None
    try:
        j = r.json()
        detail = j.get("detail") or j.get("message") or r.text
    except Exception:
        detail = r.text or f"HTTP {r.status_code}"
    raise ApiError(r.status_code, str(detail).strip())


def _get_json(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    url = f"{_get_api_base()}{path}"
    r = _session().get(url, params=params, headers=_headers(), timeout=_timeouts("GET"))
    return _handle_response(r)


def _post_json(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    url = f"{_get_api_base()}{path}"
    r = _session().post(url, json=payload, headers=_headers(), timeout=_timeouts("POST"))
    return _handle_response(r)


def _delete_json(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    url = f"{_get_api_base()}{path}"
    r = _session().delete(url, params=params, headers=_headers(), timeout=_timeouts("DELETE"))
    return _handle_response(r)

def _warmup_connection() -> None:
    """Preflight GET /health untuk menghangatkan koneksi/TLS sebelum POST berat (OPT/WFO)."""
    try:
        _get_json("/health")
    except Exception:
        # warmup gagal tidak fatal
        pass


# ===================== Public API Wrappers =====================
def api_health() -> Dict[str, Any]:
    return _get_json("/health")


def api_symbols(refresh: bool = False, q: Optional[str] = None) -> List[str]:
    params: Dict[str, Any] = {"refresh": refresh}
    if q:
        params["q"] = q
    data = _get_json("/symbols", params=params)
    return data.get("symbols", []) or []


def api_prices_fetch(symbol: str, interval: str, start: Optional[str] = None, end: Optional[str] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"symbol": symbol, "interval": interval}
    if start:
        payload["start"] = start
    if end:
        payload["end"] = end
    return _post_json("/prices/fetch", payload)


def api_prices(symbol: str, interval: str, start: Optional[str] = None, end: Optional[str] = None, limit: int = 1000) -> Dict[str, Any]:
    params: Dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": limit}
    if start:
        params["start"] = start
    if end:
        params["end"] = end
    return _get_json("/prices", params=params)


# ---------- NEW: Bulk endpoints (dipakai 4_Data_Learning.py) ----------
def api_prices_bulk_fetch(
        symbols: List[str],
        intervals: List[str],
        start: Optional[str] = None,
        end: Optional[str] = None,
        max_workers: int = 3,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "symbols": symbols,
        "intervals": intervals,
        "max_workers": int(max_workers),
    }
    if start:
        payload["start"] = start
    if end:
        payload["end"] = end
    return _post_json("/prices/bulk_fetch", payload)


def api_learn_bulk(
        symbols: List[str],
        intervals: List[str],
        indicators: List[str],
        lookback_bars: Optional[int] = None,  # None → all available
        store: bool = True,
        # NEW: publikasi hasil belajar menjadi preset DB-first
        preset_name: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "symbols": symbols,
        "intervals": intervals,
        "indicators": indicators,
        "store": bool(store),
    }
    if lookback_bars is not None:
        payload["lookback_bars"] = int(lookback_bars)
    if preset_name:
        payload["preset_name"] = preset_name
    return _post_json("/learn/bulk", payload)


# ---------- Dynamic indicators catalog (cached) ----------
# TTL cache 5 menit; gunakan st.cache_data jika tersedia, fallback cache manual.
_IND_CACHE: Dict[str, Any] = {"data": None, "ts": None}
_IND_TTL = timedelta(seconds=300)

def _api_indicators_catalog_uncached() -> Dict[str, Any]:
    """
    Raw fetch tanpa cache.
    Ekspektasi respons:
    {
      "version": "...",
      "generated_at": "...",
      "groups": ["trend","momentum",...],
      "items": [
        {"name":"EMA","group":"trend","description":"...","params":{...}},
        ...
      ]
    }
    """
    return _get_json("/indicators")

# Prefer cache Data Streamlit bila ada.
try:
    cache_data = st.cache_data  # type: ignore[attr-defined]
    @cache_data(ttl=300)
    def api_indicators_catalog() -> Dict[str, Any]:
        return _api_indicators_catalog_uncached()
except Exception:
    # Fallback cache manual jika streamlit tidak ada.
    def api_indicators_catalog() -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        if _IND_CACHE["data"] is not None and _IND_CACHE["ts"] is not None:
            if (now - _IND_CACHE["ts"]) < _IND_TTL:
                return _IND_CACHE["data"]
        data = _api_indicators_catalog_uncached()
        _IND_CACHE["data"] = data
        _IND_CACHE["ts"] = now
        return data


def api_indicators_names() -> List[str]:
    """QoL helper: hanya nama indikator."""
    data = api_indicators_catalog()
    items = data.get("items", []) or []
    return [str(x.get("name")) for x in items if isinstance(x, dict) and x.get("name")]


def api_indicators_defaults() -> Dict[str, Dict[str, Any]]:
    """
    QoL helper: mapping nama -> default parameter (jika backend menyertakan info default).
    """
    data = api_indicators_catalog()
    items = data.get("items", []) or []
    out: Dict[str, Dict[str, Any]] = {}
    for it in items:
        name = it.get("name")
        params = it.get("params", {})
        if not name or not isinstance(params, dict):
            continue
        defaults: Dict[str, Any] = {}
        for pkey, pmeta in params.items():
            if isinstance(pmeta, dict) and "default" in pmeta:
                defaults[pkey] = pmeta["default"]
        out[name] = defaults
    return out


def api_indicators_grouped() -> Dict[str, List[Dict[str, Any]]]:
    """
    Helper: kembalikan mapping group -> list of items (tiap item dict berisi name, group, description, params),
    sudah diurutkan by name dalam group.
    """
    data = api_indicators_catalog()
    groups = data.get("groups", []) or []
    items = data.get("items", []) or []
    gmap: Dict[str, List[Dict[str, Any]]] = {g: [] for g in groups}
    for it in items:
        g = it.get("group", "other")
        if g not in gmap:
            gmap[g] = []
        gmap[g].append(it)
    for g in gmap:
        gmap[g] = sorted(gmap[g], key=lambda x: str(x.get("name", "")))
    return gmap


def api_indicators_minimal_fallback() -> Dict[str, List[str]]:
    """
    Fallback minimal untuk UI jika /indicators gagal total.
    """
    return {
        "trend": ["EMA", "HMA", "Supertrend"],
        "momentum": ["RSI", "MACD", "StochRSI", "CMO", "TSI"],
        "strength": ["ADX"],
        "volume": ["OBV_Slope"],
        "channel": ["BB", "KC", "Donchian", "VWAP_Bands"],
        "volatility": ["ATR", "NR7"],
    }


# ---------- Presets ----------
# Cache ringan daftar preset untuk mengurangi beban saat UI sering reload.
try:
    cache_data = st.cache_data  # type: ignore[attr-defined]
    @cache_data(ttl=30)
    def api_presets_list() -> List[Dict[str, Any]]:
        data = _get_json("/presets")
        return data.get("items", []) or []
except Exception:
    def api_presets_list() -> List[Dict[str, Any]]:
        data = _get_json("/presets")
        return data.get("items", []) or []

def api_preset_detail(name: str) -> Dict[str, Any]:
    """
    Detail sebuah preset: profil per (symbol|interval).
    """
    return _get_json(f"/presets/{name}")


def api_preset_create(*, name: str, profiles: Dict[str, Any], notes: str = "") -> Dict[str, Any]:
    """
    Simpan preset baru dari hasil learning/optimizer.
    Payload minimal: {"name": "...", "profiles": {...}}
    """
    payload: Dict[str, Any] = {"name": name, "profiles": profiles}
    if notes:
        payload["notes"] = notes
    return _post_json("/presets", payload)


def api_preset_delete(name: str) -> Dict[str, Any]:
    return _delete_json(f"/presets/{name}")


# ---------- Screening & Backtest ----------
def api_screen_run(
        *,
        mode: str,
        interval: str,
        date: Optional[str],
        indicators: Dict[str, Any],
        tp: Dict[str, Any],
        cl: Dict[str, Any],
        min_rr: float = 1.0,
        use_ml: bool = False,
        symbols: Optional[List[str]] = None,
        # Argumen diterima untuk kompatibilitas UI, tapi tidak dikirim karena backend tidak butuh
        lookback_bars: Optional[int] = None,
        # NEW: gunakan preset di backend (opsional, jika backend mendukung)
        preset_name: Optional[str] = None,
        # NEW: enforce preset → abaikan override manual di backend
        use_preset: Optional[bool] = None,
        # (opsional) override params yang ingin dikirim (hanya jika backend memakainya)
        override_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "mode": mode,
        "interval": interval,
        "date": date,
        "indicators": indicators,
        "tp": tp,
        "cl": cl,
        "min_rr": float(min_rr),
        "use_ml": bool(use_ml),
    }
    if symbols:
        payload["symbols"] = symbols
    if preset_name:
        payload["preset_name"] = preset_name
    if use_preset is not None:
        payload["use_preset"] = bool(use_preset)
    if override_params:
        payload["override_params"] = override_params
    # jangan kirim lookback_bars agar cocok dengan main.py existing

    return _post_json("/screen/run", payload)


def api_screen_backtest(
        *,
        mode: str,
        interval: str,
        start: str,
        end: str,
        indicators: Dict[str, Any],
        tp: Dict[str, Any],
        cl: Dict[str, Any],
        min_rr: float = 1.0,
        use_ml: bool = False,
        symbols: Optional[List[str]] = None,
        date: Optional[str] = None,
        # NEW: preset opsional
        preset_name: Optional[str] = None,
        # NEW: enforce preset
        use_preset: Optional[bool] = None,
        # (opsional) override params
        override_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Backtest endpoint (backend saat ini mengharuskan 'date' di body).
    Kita selalu kirim 'date' = date atau fallback ke 'start' agar lolos validasi.
    """
    payload: Dict[str, Any] = {
        "mode": mode,
        "interval": interval,
        "start": start,
        "end": end,
        "indicators": indicators,
        "tp": tp,
        "cl": cl,
        "min_rr": float(min_rr),
        "use_ml": bool(use_ml),
        # WAJIB: selalu sertakan 'date'
        "date": date or start,
    }
    if symbols:
        payload["symbols"] = symbols
    if preset_name:
        payload["preset_name"] = preset_name
    if use_preset is not None:
        payload["use_preset"] = bool(use_preset)
    if override_params:
        payload["override_params"] = override_params

    return _post_json("/screen/backtest", payload)


# ---------- NEW: Backtest Range (lite) ----------
def api_screen_backtest_range(
        *,
        mode: str,
        interval: str,
        start: str,
        end: str,
        min_rr: float = 1.0,
        use_ml: bool = False,
        symbols: Optional[List[str]] = None,
        eval_topk_per_day: int = 30,
        include_trades: bool = False,
        max_trades: int = 0,
        compress: bool = True,
        # NEW: preset/use_preset ikut dikirim bila backend nanti mendukung (aman diabaikan)
        preset_name: Optional[str] = None,
        use_preset: Optional[bool] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "mode": mode,
        "interval": interval,
        "start": start,
        "end": end,
        "min_rr": float(min_rr),
        "use_ml": bool(use_ml),
        "eval_topk_per_day": int(eval_topk_per_day),
        "include_trades": bool(include_trades),
        "max_trades": int(max_trades or 0),
        "compress": bool(compress),
    }
    if symbols:
        payload["symbols"] = symbols
    if preset_name:
        payload["preset_name"] = preset_name
    if use_preset is not None:
        payload["use_preset"] = bool(use_preset)
    # endpoint bisa mengembalikan gzip; requests handle otomatis
    return _post_json("/screen/backtest_range", payload)


# ---------- NEW: Regimes detect (on-demand) ----------
def api_regimes_detect(
        *,
        symbols: List[str],
        intervals: List[str],
        window: int = 50,
        thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "symbols": symbols,
        "intervals": intervals,
        "window": int(window),
    }
    if thresholds:
        payload["thresholds"] = thresholds
    return _post_json("/regimes/detect", payload)


def api_regimes_defaults() -> Dict[str, Any]:
    """Default thresholds untuk regime bila UI tidak mengisi."""
    return {"atr_q_hi": 0.8, "atr_q_lo": 0.2, "adx_hi": 25.0, "adx_lo": 15.0}


# ---------- NEW: Optimizer / WFO ----------
def api_opt_wfo(
        *,
        symbols: List[str],
        intervals: List[str],
        mode: str,
        search: Dict[str, Any],
        cv: Dict[str, Any],
        objective: Optional[Dict[str, Any]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        publish: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Contoh panggilan minimal:
    api_opt_wfo(
      symbols=["BBCA"], intervals=["1d"], mode="swing",
      cv={"scheme":"rolling","folds":4,"step_days":10},
      search={"type":"grid","n_trials":4,"space":{"EMA.fast":[10,20],"EMA.slow":[40,50]}},
      objective={"weights":{"avg_rr":0.5,"winrate":0.4,"stability":0.1}}
    )
    """
    # Warmup untuk mengurangi ketelatan munculnya log uvicorn & TLS handshake
    _warmup_connection()

    payload: Dict[str, Any] = {
        "symbols": symbols,
        "intervals": intervals,
        "mode": mode,
        "cv": cv,
        "search": search,
    }
    if start:
        payload["start"] = start
    if end:
        payload["end"] = end
    if objective:
        payload["objective"] = objective
    if publish:
        payload["publish"] = publish
    # Pastikan n_trials ada kalau type=random (backend mensyaratkan)
    if payload.get("search", {}).get("type") == "random" and "n_trials" not in payload["search"]:
        payload["search"]["n_trials"] = 50
    # Untuk grid, jika tidak set n_trials, backend akan enumerasi penuh lalu di-truncate oleh n_trials.
    payload["search"].setdefault("n_trials", 100)
    payload["search"].setdefault("seed", 42)
    return _post_json("/opt/wfo", payload)


def api_opt_runs() -> Dict[str, Any]:
    return _get_json("/opt/runs")


def api_opt_run(run_id: str) -> Dict[str, Any]:
    return _get_json(f"/opt/runs/{run_id}")


def api_opt_results(run_id: str, symbol: Optional[str] = None, interval: Optional[str] = None) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    if symbol:
        params["symbol"] = symbol
    if interval:
        params["interval"] = interval
    return _get_json(f"/opt/runs/{run_id}/results", params=params)


# ---------- NEW: Convenience — One-Click Optimize ----------
def api_one_click_optimize(
        *,
        symbols: List[str],
        intervals: List[str],
        # indikator dinamis dari /indicators (atau fallback)
        indicators: Optional[List[str]] = None,
        lookback_bars: Optional[int] = 200,
        preset_name: Optional[str] = None,
        store: bool = True,
        # Auto Regime detect (default ON)
        auto_regimes: bool = True,
        regime_window: int = 50,
        regime_thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Jalankan learning (dan publish preset bila preset_name diberikan),
    lalu (opsional) deteksi regime. Mengembalikan ringkasan gabungan.

    NOTE: helper ini hanya menggabungkan beberapa call API yang sudah ada.
    """
    # 1) siapkan indikator default bila tidak disediakan
    inds = indicators
    if not inds:
        try:
            names = api_indicators_names()
            # gunakan set kecil yang aman bila katalog besar
            preferred = ["EMA", "RSI", "ADX", "ATR", "BB"]
            inds = [x for x in preferred if x in names] or (names[:8] if names else preferred)
        except Exception:
            inds = ["EMA", "RSI", "ADX", "ATR", "BB"]

    # 2) Learning (+ optional publish preset)
    learn_resp = api_learn_bulk(
        symbols=symbols,
        intervals=intervals,
        indicators=inds,              # hanya nama indikator
        lookback_bars=lookback_bars,  # None → all available
        store=store,
        preset_name=preset_name,      # jika diisi, backend akan publish preset
    )

    if learn_resp.get("ok") is not True:
        return {
            "ok": False,
            "step": "learn",
            "detail": learn_resp.get("detail", "learning failed"),
            "learn": learn_resp,
        }

    out: Dict[str, Any] = {
        "ok": True,
        "learn": learn_resp,
    }

    # 3) Auto regimes (optional)
    if auto_regimes:
        th = regime_thresholds or api_regimes_defaults()
        try:
            reg_resp = api_regimes_detect(
                symbols=symbols,
                intervals=intervals,
                window=int(regime_window),
                thresholds=th,
            )
        except ApiError as e:
            reg_resp = {"ok": False, "detail": f"[{e.status_code}] {e.message}"}
        except Exception as e:
            reg_resp = {"ok": False, "detail": str(e)}

        out["regimes"] = reg_resp
        # agregat status
        out["ok"] = out["ok"] and bool(reg_resp.get("ok", False))

    # 4) kembalikan gabungan
    return out
