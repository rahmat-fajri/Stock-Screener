# frontend/pages/4_Data_Learning.py
from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import date, timedelta, datetime, timezone
from typing import Any, Dict, List, Optional, Iterable, Tuple
from zoneinfo import ZoneInfo  # WIB-aware

import json
import time
import requests
import pandas as pd
import streamlit as st

# ====== Absolute path helper ======
ROOT = Path(__file__).resolve().parents[2]  # .../screenerApp
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COMPONENTS_DIR = ROOT / "frontend" / "components"
if str(COMPONENTS_DIR) not in sys.path:
    sys.path.insert(0, str(COMPONENTS_DIR))

# ====== API base URL ======
API_BASE = os.getenv("SCREENER_API_BASE", "http://127.0.0.1:8000/api/v1")

# ====== UI config ======
st.set_page_config(page_title="Data & Learning", page_icon="📚", layout="wide")

# ====== Sidebar Nav ======
from frontend.components.nav import render_sidebar  # type: ignore
render_sidebar(active="Data & Learning")

# ====== HTTP session ======
def _http() -> requests.Session:
    if "_http_session" not in st.session_state:
        sess = requests.Session()
        # Sedikit ramah SSE
        sess.headers.update({"Accept": "application/json, text/event-stream;q=0.9, */*;q=0.8"})
        st.session_state["_http_session"] = sess
    return st.session_state["_http_session"]

# ====== Last-call timing / debug ======
def _record_last_call(method: str, url: str, params_or_json: Any, duration_s: float, status: Optional[int], ok: bool):
    st.session_state["_last_call"] = {
        "method": method,
        "url": url,
        "duration_s": duration_s,
        "status": status,
        "ok": ok,
        "ts_local": datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%Y-%m-%d %H:%M:%S WIB"),
        "payload_preview": (params_or_json if method == "GET" else None),
        "body_preview": (params_or_json if method == "POST" else None),
    }

def _api_url(path: str) -> str:
    base = st.session_state.get("api_base_text") or API_BASE
    return base.rstrip("/") + "/" + path.lstrip("/")

def _post_json(path: str, payload: dict | None = None, timeout: int = 600) -> dict:
    t0 = time.perf_counter(); status_code = None
    url = _api_url(path); payload = payload or {}
    try:
        r = _http().post(url, json=payload, timeout=timeout)
        status_code = r.status_code
    except requests.exceptions.ReadTimeout:
        dur = time.perf_counter() - t0; _record_last_call("POST", url, payload, dur, status_code, False)
        return {"ok": False, "detail": f"Read timeout after {timeout}s"}
    except requests.exceptions.ConnectTimeout:
        dur = time.perf_counter() - t0; _record_last_call("POST", url, payload, dur, status_code, False)
        return {"ok": False, "detail": "Connect timeout"}
    except requests.exceptions.ConnectionError as e:
        dur = time.perf_counter() - t0; _record_last_call("POST", url, payload, dur, status_code, False)
        return {"ok": False, "detail": f"Connection error: {e}"}
    except Exception as e:
        dur = time.perf_counter() - t0; _record_last_call("POST", url, payload, dur, status_code, False)
        return {"ok": False, "detail": f"Request error: {e}"}
    dur = time.perf_counter() - t0
    if r.status_code >= 400:
        try:
            j = r.json()
            _record_last_call("POST", url, payload, dur, r.status_code, False)
            return {"ok": False, "detail": j.get("detail", j)}
        except Exception:
            _record_last_call("POST", url, payload, dur, r.status_code, False)
            return {"ok": False, "detail": f"HTTP {r.status_code}: {r.text[:500]}"}
    try:
        j = r.json()
    except Exception:
        _record_last_call("POST", url, payload, dur, r.status_code, False)
        return {"ok": False, "detail": "Invalid JSON response"}
    _record_last_call("POST", url, payload, dur, r.status_code, True)
    return j

def _get_json(path: str, params: dict | None = None, timeout: int = 30) -> dict:
    t0 = time.perf_counter(); status_code=None
    url = _api_url(path)
    try:
        r = _http().get(url, params=params or {}, timeout=timeout)
        status_code = r.status_code
    except requests.exceptions.ReadTimeout:
        dur = time.perf_counter() - t0; _record_last_call("GET", url, params, dur, status_code, False)
        return {"ok": False, "detail": f"Read timeout after {timeout}s"}
    except requests.exceptions.ConnectTimeout:
        dur = time.perf_counter() - t0; _record_last_call("GET", url, params, dur, status_code, False)
        return {"ok": False, "detail": "Connect timeout"}
    except requests.exceptions.ConnectionError as e:
        dur = time.perf_counter() - t0; _record_last_call("GET", url, params, dur, status_code, False)
        return {"ok": False, "detail": f"Connection error: {e}"}
    except Exception as e:
        dur = time.perf_counter() - t0; _record_last_call("GET", url, params, dur, status_code, False)
        return {"ok": False, "detail": f"Request error: {e}"}
    dur = time.perf_counter() - t0
    if r.status_code >= 400:
        try:
            _record_last_call("GET", url, params, dur, r.status_code, False)
            return {"ok": False, "detail": r.json().get("detail")}
        except Exception:
            _record_last_call("GET", url, params, dur, r.status_code, False)
            return {"ok": False, "detail": f"HTTP {r.status_code}: {r.text[:500]}"}
    try:
        j = r.json()
    except Exception:
        _record_last_call("GET", url, params, dur, r.status_code, False)
        return {"ok": False, "detail": "Invalid JSON response"}
    _record_last_call("GET", url, params, dur, r.status_code, True)
    return j

def _chunks(lst: List[Any], n: int) -> Iterable[List[Any]]:
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

# ====== Timezone util (WIB) ======
_WIB = timezone(timedelta(hours=7))
def _to_wib_str(x: Any) -> Any:
    try:
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return x
        if isinstance(x, (pd.Timestamp, datetime)):
            dt = x
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(_WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        s = str(x)
        dt = pd.to_datetime(s, utc=True, errors="raise")
        return dt.tz_convert("Asia/Jakarta").strftime("%Y-%m-%d %H:%M:%S WIB")
    except Exception:
        return x

def _wib_now_str() -> str:
    return datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%Y-%m-%d %H:%M:%S WIB")

# ====== Mode defaults ======
ALL_INTERVALS = ["1d", "4h", "1h", "15m", "10m", "5m"]
MODE_DEFAULT_INTERVALS: Dict[str, List[str]] = {
    "swing": ["1d", "4h"],
    "intraday": ["1h", "15m"],
    "scalping": ["10m", "5m"],
}
MODE_DEFAULT_MIN_RR: Dict[str, float] = {
    "swing": 1.5,
    "intraday": 1.0,
    "scalping": 0.7,
}

# Rekomendasi indikator default per Mode (akan di-intersect dengan katalog yang tersedia)
MODE_DEFAULT_INDICATORS: Dict[str, Dict[str, List[str]]] = {
    "swing": {
        "trend": ["EMA", "Supertrend"],
        "momentum": ["RSI", "MACD"],
        "strength": ["ADX"],
        "channel": ["BB", "KC", "Donchian"],
        "volatility": ["ATR", "NR7"],
        "volume": ["OBV_Slope"],
    },
    "intraday": {
        "trend": ["EMA", "HMA", "Supertrend"],
        "momentum": ["RSI", "StochRSI", "MACD"],
        "strength": ["ADX"],
        "channel": ["BB", "KC"],
        "volatility": ["ATR", "NR7"],
        "volume": ["OBV_Slope"],
    },
    "scalping": {
        "trend": ["HMA", "Supertrend"],
        "momentum": ["RSI", "StochRSI", "CMO"],
        "strength": ["ADX"],
        "channel": ["KC"],
        "volatility": ["ATR", "NR7"],
        "volume": ["OBV_Slope"],
    },
}

def _norm_mode(m: str | None) -> str:
    m2 = (m or "").strip().lower()
    if m2 in ("scalp", "scalping"): return "scalping"
    if m2 in ("intra", "intraday"): return "intraday"
    return "swing"

# ⬇️ penting: jangan set value widget via session_state sebelum widget dibuat.
# gunakan reset (pop) saat Mode berubah agar default widget dipakai lagi.
def _ensure_opt_defaults() -> List[str]:
    cur = _norm_mode(st.session_state.get("opt_mode", "swing"))
    prev = st.session_state.get("_opt_mode_prev")
    mode_changed = (prev != cur)
    if mode_changed:
        # reset widget yg tergantung Mode (intervals + picker indikator per grup)
        st.session_state.pop("sel_iv_opt", None)
        st.session_state["_opt_mode_prev"] = cur
        st.session_state["_opt_mode_changed"] = True
    else:
        st.session_state["_opt_mode_changed"] = False
    return MODE_DEFAULT_INTERVALS[cur][:]

def _ensure_preview_defaults() -> Tuple[str, float]:
    cur = _norm_mode(st.session_state.get("pv_mode", "intraday"))
    prev = st.session_state.get("_pv_mode_prev")
    if prev != cur:
        st.session_state.pop("pv_interval", None)
        st.session_state.pop("pv_min_rr", None)
        st.session_state["_pv_mode_prev"] = cur
    return MODE_DEFAULT_INTERVALS[cur][0], MODE_DEFAULT_MIN_RR[cur]

# ====== Indicators catalog (dinamis) ======
@st.cache_data(ttl=300, show_spinner=False)
def _fetch_indicator_catalog() -> Dict[str, Any]:
    try:
        data = _get_json("/indicators", timeout=30)
        if not isinstance(data, dict):
            return {"version": None, "generated_at": None, "groups": [], "items": []}
        data.setdefault("items", [])
        data.setdefault("groups", [])
        return data
    except Exception:
        return {"version": None, "generated_at": None, "groups": [], "items": []}

def _mode_indicator_defaults(catalog: Dict[str, Any], mode: str) -> Dict[str, List[str]]:
    """Ambil default picks per grup sesuai Mode, di-intersect dengan item katalog yang ada."""
    mode = _norm_mode(mode)
    want = MODE_DEFAULT_INDICATORS.get(mode, {})
    items = catalog.get("items", []) or []
    by_group_available: Dict[str, List[str]] = {}
    for it in items:
        g = str(it.get("group", "other"))
        by_group_available.setdefault(g, []).append(str(it.get("name")))
    out: Dict[str, List[str]] = {}
    for g, rec in want.items():
        avail = {*(by_group_available.get(g, []) or [])}
        out[g] = [x for x in rec if x in avail]
    return out

# ====== Symbols / Presets (cached) ======
@st.cache_data(ttl=300, show_spinner=False)
def _load_symbols() -> List[str]:
    resp = _get_json("/symbols", params={"refresh": False}, timeout=60)
    syms = resp.get("symbols") if isinstance(resp, dict) else None
    if isinstance(syms, list) and syms:
        return [str(s).upper().strip() for s in syms]
    # Fallback Excel
    excel_paths = [
        os.path.join(ROOT, "data", "Stock List_20250802.xlsx"),
        "/mnt/data/Stock List_20250802.xlsx",
        "data/Stock List_20250802.xlsx",
    ]
    df = None
    for p in excel_paths:
        if os.path.exists(p):
            try:
                df = pd.read_excel(p); break
            except Exception:
                continue
    if df is None or df.empty:
        return []
    df.columns = df.columns.str.lower().str.strip()
    if "code" in df.columns:
        return df["code"].astype(str).str.strip().str.upper().tolist()
    return []

@st.cache_data(ttl=300, show_spinner=False)
def _load_preset_names() -> List[str]:
    try:
        resp = _get_json("/presets", timeout=20)
        items = (resp or {}).get("items", []) if isinstance(resp, dict) else []
        names = [it.get("name") for it in items if isinstance(it, dict) and it.get("name")]
        return sorted({str(n) for n in names if n})
    except Exception:
        return []

# ====== OPT runs (resume helper) ======
@st.cache_data(ttl=30, show_spinner=False)
def _fetch_opt_runs() -> List[Dict[str, Any]]:
    try:
        resp = _get_json("/opt/runs", timeout=20)
        return (resp or {}).get("items", []) if isinstance(resp, dict) else []
    except Exception:
        return []

def _recent_runs_options() -> Tuple[List[str], Dict[str, str]]:
    rows = _fetch_opt_runs()
    opts: List[str] = []; labels: Dict[str, str] = {}
    for r in rows:
        rid = str(r.get("run_id"))
        ct = (r.get("created_at") or "")[:19].replace("T", " ")
        stt = r.get("status") or "?"
        ivs = ",".join(r.get("intervals") or [])
        lbl = f"{ct} | {rid[:8]}… | {stt} | iv:{ivs}"
        opts.append(rid); labels[rid] = lbl
    return opts, labels

# ====== Small helpers ======
def _set_flag(key: str, value: Any = True) -> None:
    st.session_state[key] = value

def _reset_area() -> Tuple[Any, Any]:
    return st.container(), st.container()

def _pos_int(x: Any, default: int) -> int:
    try:
        i = int(x)
        return i if i > 0 else int(default)
    except Exception:
        return int(default)

# ====== Render WFO metrics helper (legacy) ======
def _render_wfo_metrics(metrics_obj: Dict[str, Any]) -> None:
    def _stage_df(m: Dict[str, Any]) -> pd.DataFrame:
        rows = []
        for stat in ["mean", "p50", "p95", "p99"]:
            d = m.get(stat, {}) or {}
            for k, v in d.items():
                rows.append({"stage": k, "stat": stat, "value": v})
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["stage","stat","value"])
    with st.expander("WFO Metrics (detail)", expanded=False):
        dfm = _stage_df(metrics_obj)
        if not dfm.empty:
            piv = dfm.pivot(index="stage", columns="stat", values="value").reset_index()
            st.dataframe(piv, use_container_width=True, hide_index=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("DB writes", int(metrics_obj.get("db_writes", 0)))
        c2.metric("Total time (s)", f"{float(metrics_obj.get('time_total', 0.0)):.1f}")
        tried = ((metrics_obj.get("counts", {}) or {}).get("trials")
                 or (metrics_obj.get("study", {}) or {}).get("n_trials_total")
                 or metrics_obj.get("n_best", 0))
        c3.metric("Params tried", int(tried) if isinstance(tried, (int, float)) else tried)

# ====== Top section ======
st.title("📚 Data & Learning")

with st.sidebar:
    st.markdown("### ⚙️ Server")
    st.text_input("API Base", value=API_BASE, key="api_base_text", help="Ubah via env SCREENER_API_BASE untuk persist")
    st.divider()
    if "_last_call" in st.session_state:
        lc = st.session_state["_last_call"]
        with st.expander("Last Request (Client Timing)"):
            st.write(f"**{lc['method']}** {lc['url']}")
            st.write(f"Status: {lc['status']} | Duration: **{lc['duration_s']*1000:.0f} ms** | At: {lc['ts_local']}")
            if lc.get("payload_preview") is not None:
                st.code(json.dumps(lc["payload_preview"], ensure_ascii=False, indent=2), language="json")
            if lc.get("body_preview") is not None:
                st.code(json.dumps(lc["body_preview"], ensure_ascii=False, indent=2), language="json")

# ====== Controls (global) ======
symbols = _load_symbols()

col1, col2, col3, col4 = st.columns([2, 2, 2, 2], gap="medium")
with col1:
    sel_symbols = st.multiselect("Symbols (kosong = semua dari Excel/API)", options=symbols, default=[])
with col2:
    all_intervals = ALL_INTERVALS
    sel_intervals = st.multiselect("Intervals", options=all_intervals, default=all_intervals)
with col3:
    start_date = st.date_input("Start", value=(date.today() - timedelta(days=180)), format="YYYY-MM-DD")
with col4:
    end_date = st.date_input("End", value=date.today(), format="YYYY-MM-DD")

colb1, colb2 = st.columns([1.2, 1.2])
with colb1:
    batch_size = st.slider("Batch size (client-side)", 1, 100, 50, 1, help="Jumlah simbol per request. Nilai besar → request lebih sedikit.")
with colb2:
    all_in_one = st.checkbox("All-in-One request", value=False, help="Kirim semua simbol dalam 1 request (jika server kuat).")

st.divider()

# ====== Tabs ======
tab_fetch, tab_learn, tab_preview = st.tabs(["⬇️ Bulk Fetch", "🧠 One-Click Optimize", "🧪 Preview Backtest"])

# ---------- TAB: BULK FETCH ----------
with tab_fetch:
    st.subheader("⬇️ Bulk Fetch Data OHLCV")

    a1, a2 = st.columns([1.2, 1])
    with a1:
        if "dl_running_fetch" not in st.session_state:
            st.session_state["dl_running_fetch"] = False
        do_fetch = st.button("Fetch Data", type="primary", key="btn_fetch_data", disabled=st.session_state["dl_running_fetch"])
    with a2:
        stop_fetch = st.button("🛑 Stop Early", key="btn_stop_fetch",
                               on_click=_set_flag, kwargs={"key": "dl_stop_fetch", "value": True},
                               disabled=not st.session_state.get("dl_running_fetch", False))

    result_box, details_box = _reset_area()

    if "_bf_durs" not in st.session_state:
        st.session_state["_bf_durs"] = []

    if do_fetch and not st.session_state["dl_running_fetch"]:
        st.session_state["dl_running_fetch"] = True
        st.session_state["dl_stop_fetch"] = False

        all_symbols = sel_symbols or symbols
        if not all_symbols:
            st.error("Daftar symbols kosong.")
            st.session_state["dl_running_fetch"] = False
        elif not sel_intervals:
            st.error("Daftar intervals kosong.")
            st.session_state["dl_running_fetch"] = False
        else:
            chunks_iter = [all_symbols] if all_in_one else list(_chunks(all_symbols, batch_size))

            agg = {"total_tasks": 0, "inserted": 0, "skipped": 0, "errors": 0}
            all_details: List[Dict[str, Any]] = []
            total_batches = len(chunks_iter)
            total_steps = max(1, total_batches * len(sel_intervals))
            step_i = 0

            with st.status("Menjalankan bulk fetch…", expanded=True) as status:
                prog_outer = st.progress(0.0)
                prog_inner = st.progress(0.0)

                for bi, chunk in enumerate(chunks_iter, start=1):
                    if st.session_state.get("dl_stop_fetch"):
                        status.update(label=f"Dihentikan oleh pengguna di batch {bi}/{total_batches}.", state="error")
                        break

                    for iv_i, iv in enumerate(sel_intervals, start=1):
                        if st.session_state.get("dl_stop_fetch"):
                            status.update(label=f"Dihentikan pada interval {iv} (batch {bi}/{total_batches}).", state="error")
                            break

                        avg_step_s = (sum(st.session_state["_bf_durs"]) / len(st.session_state["_bf_durs"])) if st.session_state["_bf_durs"] else None
                        steps_left = max(0, total_steps - step_i)
                        eta_txt = f" | ETA ~{int(avg_step_s*steps_left)}s" if avg_step_s else ""
                        status.update(label=f"Batch {bi}/{total_batches} • Interval {iv} • 🏷️ {len(chunk)} symbols{eta_txt}")

                        payload = {
                            "symbols": chunk,
                            "interval": iv,
                            "start": start_date.strftime("%Y-%m-%d") if start_date else None,
                            "end": end_date.strftime("%Y-%m-%d") if end_date else None,
                        }
                        resp = _post_json("/bulk/fetch", payload, timeout=900)
                        step_i += 1

                        last_dur = (st.session_state.get("_last_call") or {}).get("duration_s")
                        if isinstance(last_dur, (int, float)):
                            st.session_state["_bf_durs"].append(float(last_dur))
                            if len(st.session_state["_bf_durs"]) > 50:
                                st.session_state["_bf_durs"] = st.session_state["_bf_durs"][-50:]

                        if not resp or not resp.get("ok"):
                            st.warning(f"Batch {bi} {iv} gagal: {resp.get('detail') if resp else 'unknown error'}")
                            prog_inner.progress(iv_i / max(1, len(sel_intervals)))
                            prog_outer.progress(step_i / total_steps)
                            continue

                        sm = resp.get("summary", {}) or {}
                        agg["total_tasks"] += int(sm.get("tasks", 0) or sm.get("total_tasks", 0) or 0)
                        agg["inserted"] += int(sm.get("inserted", 0) or 0)
                        agg["skipped"] += int(sm.get("skipped", 0) or 0)
                        agg["errors"] += int(sm.get("errors", 0) or 0)
                        all_details.extend(resp.get("details", []) or [])

                        prog_inner.progress(iv_i / max(1, len(sel_intervals)))
                        prog_outer.progress(step_i / total_steps)
                    else:
                        continue
                    break
                else:
                    status.update(label="Bulk fetch selesai.", state="complete")

            with result_box:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Tasks", agg["total_tasks"])
                c2.metric("Inserted", agg["inserted"])
                c3.metric("Skipped", agg["skipped"])
                c4.metric("Errors", agg["errors"])
                st.caption("Waktu ditampilkan dalam **WIB** bila tersedia pada kolom waktu.")

            with details_box:
                if all_details:
                    df = pd.DataFrame(all_details)
                    preferred_order = [
                        "symbol","interval","inserted","skipped","fetched_rows","note",
                        "yf_window","started_at","ended_at","error"
                    ]
                    cols = [c for c in df.columns if c in preferred_order] + [c for c in df.columns if c not in preferred_order]
                    df = df[cols]
                    for col in ["yf_window", "started_at", "ended_at"]:
                        if col in df.columns:
                            df[col] = df[col].apply(_to_wib_str)

                    def _row_status(r: pd.Series) -> str:
                        try:
                            if (r.get("error") not in (None, "", 0)) and str(r.get("error")).strip():
                                return "🔴 Error"
                            ins = int(r.get("inserted") or 0)
                            if ins > 0:
                                return "🟢 Inserted"
                            return "⚪ Skipped"
                        except Exception:
                            return "⚪ Skipped"

                    df.insert(0, "status", df.apply(_row_status, axis=1))
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("Tidak ada detail hasil untuk ditampilkan.")

        st.session_state["dl_running_fetch"] = False
        st.session_state["dl_stop_fetch"] = False

# ---------- TAB: ONE-CLICK OPTIMIZE ----------
with tab_learn:
    st.subheader("🧠 One-Click Optimize (Learning ➜ Regime ➜ WFO ➜ Preset)")
    st.caption("ℹ️ Intervals WFO akan auto-reset mengikuti Mode. Live Events (SSE) ada di tab ini.")

    # === Run setup (di luar Advanced) ===
    default_iv_opt = _ensure_opt_defaults()

    lc0, lc1, lc2, lc3 = st.columns([1.2,1.2,1,1.6])
    with lc0:
        st.selectbox("Mode", options=["swing","intraday","scalping"],
                     index=["swing","intraday","scalping"].index(st.session_state.get("opt_mode","swing")),
                     key="opt_mode", help="Mengubah Mode akan me-reset default intervals & picker indikator.")
        default_iv_opt = _ensure_opt_defaults()
    with lc1:
        sel_iv_opt = st.multiselect(
            "Intervals (WFO)",
            options=ALL_INTERVALS,
            default=st.session_state.get("sel_iv_opt", default_iv_opt),
            key="sel_iv_opt",
            help="Default mengikuti Mode (auto). Anda bisa menyesuaikan manual."
        )
    with lc2:
        ensure_fetch = st.checkbox("Ensure Fetch before WFO", value=True, help="Ambil dari DB lebih dulu, kurangnya diprefetch.")
    with lc3:
        publish_per_regime = st.checkbox("Publish per-Regime", value=True, help="Preset dipublish per label regime (Base@REG-…).")

    speed_mode = st.radio(
        "Budget Mode",
        options=["Fast", "Normal", "Deep"],
        index=1,
        horizontal=True,
        help="Fast → strategy=fast; Normal → strategy=hybrid; Deep → strategy=deep."
    )

    preset_name = st.text_input("Nama Preset (wajib untuk publish)", value="OneClick-Preset")

    # === Indicators: grouped multi-pick (dinamis + default mengikuti Mode) ===
    catalog = _fetch_indicator_catalog()
    items = catalog.get("items") or []
    groups = catalog.get("groups") or []
    if not groups:
        groups = sorted({(it.get("group") or "Others") for it in items})

    # Reset nilai widget picker indikator saat Mode berubah (agar default baru dipakai)
    if st.session_state.get("_opt_mode_changed"):
        for g in groups:
            st.session_state.pop(f"ind_grp_{g}", None)

    # Default picks per grup sesuai Mode (di-intersect dengan katalog)
    group_defaults_by_mode = _mode_indicator_defaults(catalog, st.session_state.get("opt_mode","swing"))

    st.markdown("**Indicators (auto search-space)** — pilih per grup")

    cg1, cg2 = st.columns(2)
    half = (len(groups) + 1) // 2
    cols = [cg1, cg2]
    inds_by_group: Dict[str, List[str]] = {}
    for cidx, grp in enumerate([groups[:half], groups[half:]]):
        with cols[cidx]:
            for g in grp:
                g_items = [it.get("name") for it in items if (it.get("group") or "Others") == g and it.get("name")]
                # default mengikuti mode; fallback ke semua item bila rekomendasi kosong
                g_default = group_defaults_by_mode.get(g, []) or g_items
                sel = st.multiselect(f"{g}", options=g_items, default=g_default, key=f"ind_grp_{g}")
                inds_by_group[g] = sel

    sel_inds = sorted({x for lst in inds_by_group.values() for x in lst})
    if not sel_inds:
        st.warning("Pilih minimal 1 indikator.")

    with st.expander("Advanced (opsional)"):
        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            st.text("Search type: Adaptive (TPE/ASHA)")
        with ac2:
            n_trials = st.number_input("n_trials (tambahan saat resume)", 1, 1000, 60, 1)
        with ac3:
            seed = st.number_input("Seed", 0, 999999, 42, 1)

        cv1, cv2, cv3, cv4 = st.columns(4)
        with cv1:
            cv_scheme = st.selectbox("CV scheme", options=["rolling","expanding"], index=0)
        with cv2:
            cv_folds = st.number_input("Folds", 2, 20, 4, 1)
        with cv3:
            cv_step = st.number_input("Step (days)", 1, 120, 10, 1)
        with cv4:
            cv_window = st.number_input("Window (days, rolling)", 0, 500, 0, 10, help="0 = auto")

        st.divider()

        trc1, trc2, trc3 = st.columns([1.4, 1, 1.2])
        with trc1:
            trig_mode = st.radio("Triggering", options=["Max 1 per group", "Allow 2 triggers"],
                                 index=0, horizontal=True)
        with trc2:
            trigger_logic = st.selectbox("Trigger logic", options=["AND", "OR"], index=0) if trig_mode == "Allow 2 triggers" else None
        with trc3:
            tp_mode_ui = st.selectbox("Take-profit mode (tp_mode)", options=["atr", "percent", "bars"], index=0)

        st.divider()

        rt1, rt2, rt3 = st.columns(3)
        with rt1:
            compute_subset_flag = st.checkbox("Compute subset (faster)", value=True)
        with rt2:
            feature_cache_dir = st.text_input("Feature cache dir", ".cache/feature_cache")
        with rt3:
            lookback_bars_ui = st.number_input("Runtime lookback_bars", 100, 5000, 600, 50)
            # NEW: max_workers dari UI
            max_workers_default = int(st.session_state.get("rt_max_workers", 4))
            max_workers_ui = st.number_input(
                "Max parallel workers",
                min_value=1,
                max_value=32,
                value=max_workers_default,
                step=1,
                help="Jumlah maksimum worker paralel untuk WFO di backend. Sesuaikan dengan jumlah CPU/worker Celery."
            )
            st.session_state["rt_max_workers"] = int(max_workers_ui)

        # ✅ NEW: Only-Delta flag – force backend to reject full rebuild
        only_delta_flag = st.checkbox(
            "Only-Delta (reject full rebuild)",
            value=False,
            help="Jika dicentang, backend HARUS menolak full rebuild dan hanya memproses delta dari cache yang ada."
        )

    st.markdown("### ⚙️ Run Controls")
    rc1, rc2, rc3 = st.columns([1.4, 1.2, 1.6])
    with rc1:
        if "dl_running_oneclick" not in st.session_state:
            st.session_state["dl_running_oneclick"] = False
        do_oneclick = st.button("🚀 One-Click Optimize (NEW RUN)", type="primary",
                                key="btn_oneclick", disabled=st.session_state["dl_running_oneclick"])
    with rc2:
        runs_opts, runs_labels = _recent_runs_options()
        resume_pick = st.selectbox("Recent runs", options=[""] + runs_opts,
                                   format_func=lambda rid: "— pilih —" if rid == "" else runs_labels.get(rid, rid), index=0)
        do_resume = st.button("♻️ Resume WFO (lanjutkan)", type="secondary",
                              key="btn_resume_oneclick",
                              disabled=st.session_state["dl_running_oneclick"] or not resume_pick)
    with rc3:
        # SSE auto-start options
        auto_start_live = st.checkbox("Start Live Feed otomatis setelah enqueue", value=True)
        default_listen_secs = st.number_input("Durasi Live Feed awal (detik)", 10, 7200, int(st.session_state.get("sse_default_secs", 300)), 10)
        st.session_state["sse_default_secs"] = int(default_listen_secs)

    # Cancel run (separate control)
    stop_oneclick = st.button("🛑 Cancel Run (Backend)", key="btn_stop_oneclick",
                              disabled=not (st.session_state.get("last_wfo_run_id")))
    if stop_oneclick and st.session_state.get("last_wfo_run_id"):
        rid = st.session_state["last_wfo_run_id"]
        cresp = _post_json(f"/opt/runs/{rid}/cancel", {})
        if isinstance(cresp, dict) and cresp.get("status"):
            st.info(f"Cancel requested for run_id={rid} (status: {cresp.get('status')}).")

    # === NEW RUN FLOW ===
    if do_oneclick and not st.session_state["dl_running_oneclick"]:
        st.session_state["dl_running_oneclick"] = True
        st.session_state["dl_stop_oneclick"] = False

        all_symbols = sel_symbols or symbols
        if not all_symbols:
            st.error("Daftar symbols kosong.")
            st.session_state["dl_running_oneclick"] = False
        elif not st.session_state.get("sel_iv_opt"):
            st.error("Daftar intervals kosong.")
            st.session_state["dl_running_oneclick"] = False
        elif not preset_name.strip():
            st.error("Nama preset wajib diisi.")
            st.session_state["dl_running_oneclick"] = False
        elif not sel_inds:
            st.error("Pilih minimal 1 indikator untuk auto-space.")
            st.session_state["dl_running_oneclick"] = False
        else:
            # Step 1: Learning profiles (pakai /learn/bulk)
            with st.status("Step 1/3: Learning profiles…", expanded=True) as status:
                l_payload = {
                    "symbols": all_symbols,
                    "intervals": st.session_state["sel_iv_opt"],
                    "lookback_bars": 200,
                    "indicators": sel_inds,  # fallback lama
                    "indicators_by_group": {g: lst for g, lst in inds_by_group.items() if lst},  # NEW
                    "store": True,
                }
                lresp = _post_json("/learn/bulk", l_payload, timeout=3600)
                if not lresp or not lresp.get("ok"):
                    status.update(label=f"Gagal learning: {lresp.get('detail') if lresp else 'unknown error'}", state="error")
                else:
                    nprof = len(lresp.get("profiles", []) or [])
                    status.update(label=f"Learning selesai: {nprof} profiles.", state="complete")

            # Step 2: Regime detect (DIDAHULUKAN sebelum WFO)
            with st.status("Step 2/3: Auto Regime detect (ADX/ATR)…", expanded=True) as status:
                r_body = {
                    "symbols": all_symbols,
                    "intervals": st.session_state["sel_iv_opt"],
                    "window": 50,
                    "thresholds": {"atr_q_hi": 0.8, "atr_q_lo": 0.2, "adx_hi": 25.0, "adx_lo": 15.0}
                }
                rresp = _post_json("/regimes/detect", r_body, timeout=900)
                if not rresp or not rresp.get("ok"):
                    status.update(label=f"Regime gagal: {rresp.get('detail') if rresp else 'unknown error'}", state="error")
                else:
                    updated = rresp.get("updated", {}) or {}
                    inserts = int(updated.get("inserts", 0) or 0)
                    extends = int(updated.get("extends", 0) or 0)
                    by_label = rresp.get("global_by_label_count", rresp.get("by_label", {})) or {}
                    status.update(label=f"Regime OK. Segmen ditambahkan: {inserts} (extend: {extends}).", state="complete")

                    rows = [{"label": k, "count": int(v or 0)} for k, v in by_label.items()] if isinstance(by_label, dict) else []
                    if rows:
                        df_reg = pd.DataFrame(rows).sort_values("count", ascending=False)
                        st.dataframe(df_reg, use_container_width=True, hide_index=True)
                    else:
                        st.info("Belum ada segmen regime yang terdeteksi / data kosong.")

            # Step 3: Enqueue WFO + publish + (opsional) auto-start SSE
            with st.status("Step 3/3: Enqueue WFO (async) & publish preset…", expanded=True) as status:
                cv_cfg: Dict[str, Any] = {"scheme": cv_scheme, "folds": int(cv_folds), "step_days": int(cv_step)}
                if int(cv_window) > 0:
                    cv_cfg["window_days"] = int(cv_window)

                n_trials_safe = _pos_int(n_trials, 60)
                seed_safe = int(seed)

                trigger_count = 2 if trig_mode == "Allow 2 triggers" else 1

                search_cfg: Dict[str, Any] = {
                    "type": "adaptive",
                    "n_trials": n_trials_safe,
                    "seed": seed_safe,
                    "strategy": "hybrid",
                    "stage_a_trials": 60,
                    "top_k_combos": 3,
                    "stage_b_trials": 160,
                    "eps_choice": 0.12,
                    "bootstrap_from_history": True,
                    "trigger_count": trigger_count,
                    "tp_mode": str(tp_mode_ui),
                }
                if trig_mode == "Allow 2 triggers" and trigger_logic:
                    search_cfg["trigger_logic"] = str(trigger_logic)

                # Budget mode mapping
                if speed_mode == "Fast":
                    search_cfg.update({
                        "strategy": "fast",
                        "n_trials": max(20, min(60, int(n_trials))),
                        "eps_choice": 0.15,
                        "bootstrap_from_history": False
                    })
                    cv_cfg["folds"] = max(2, min(3, int(cv_folds)))
                elif speed_mode == "Deep":
                    search_cfg.update({
                        "strategy": "deep",
                        "n_trials": max(400, int(n_trials)),
                        "eps_choice": 0.05,
                        "bootstrap_from_history": True
                    })
                    cv_cfg["folds"] = max(6, int(cv_folds))
                else:
                    search_cfg.update({
                        "strategy": "hybrid",
                        "stage_a_trials": 60,
                        "top_k_combos": 3,
                        "stage_b_trials": 160,
                        "eps_choice": 0.12,
                        "bootstrap_from_history": True
                    })

                runtime_cfg = {
                    "ensure_fetch_before_wfo": bool(ensure_fetch),
                    "compute_subset": bool(compute_subset_flag),
                    "feature_cache_dir": feature_cache_dir,
                    "max_workers": int(max_workers_ui),  # ⬅️ dari UI
                    "lookback_bars": int(lookback_bars_ui),
                    "log_every_pct": 10 if speed_mode == "Fast" else 5,
                }

                # 🔸 Incremental block + Only-Delta flag
                incremental_cfg: Dict[str, Any] = {
                    "enabled": True,
                    "allow_backfill_days": 90,
                    "hard_rebuild_if_catalog_major_changed": True,
                }
                if only_delta_flag:
                    # kirim 2 kunci untuk kompatibilitas
                    incremental_cfg["only_delta"] = True
                    incremental_cfg["reject_full_rebuild"] = True

                body: Dict[str, Any] = {
                    "symbols": all_symbols,
                    "intervals": st.session_state["sel_iv_opt"],
                    "mode": st.session_state.get("opt_mode","swing"),
                    "start": start_date.strftime("%Y-%m-%d") if start_date else None,
                    "end": end_date.strftime("%Y-%m-%d") if end_date else None,
                    "cv": cv_cfg,
                    "search": search_cfg,
                    "objective": {"weights": {"avg_rr": 0.5, "winrate": 0.4, "stability": 0.1}},
                    "publish": {"preset_name": preset_name.strip(), "per_regime": bool(publish_per_regime)},
                    "runtime": runtime_cfg,
                    "incremental": incremental_cfg,
                    # indikator: kirim per-grup + flat (fallback)
                    "indicators_by_group": {g: lst for g, lst in inds_by_group.items() if lst},
                    "indicators": sel_inds,
                }

                oresp = _post_json("/opt/wfo/start", body, timeout=60)
                if not oresp or not oresp.get("run_id"):
                    status.update(label=f"Gagal enqueue WFO: {oresp.get('detail') if oresp else 'unknown error'}", state="error")
                else:
                    rid = oresp.get("run_id")
                    st.session_state["last_wfo_run_id"] = rid
                    status.update(label=f"WFO **queued** (run_id={rid}). Backend akan publish SSE events selama proses.", state="complete")
                    sse_url = _api_url(f"/opt/runs/{rid}/events")
                    st.info(f"SSE events: `{sse_url}`\n\nPantau juga di Flower (port 5555).")

                    # Auto-start Live Feed segera (pakai section SSE di bawah)
                    if auto_start_live:
                        st.session_state["sse_autostart"] = True
                        st.session_state["sse_autostart_secs"] = int(st.session_state.get("sse_default_secs", 300))

        st.success("✅ One-Click Optimize: enqueue selesai (urutan Learn ➜ Regime ➜ WFO).")
        st.session_state["dl_running_oneclick"] = False
        st.session_state["dl_stop_oneclick"] = False

    # === RESUME FLOW ===
    if do_resume and not st.session_state["dl_running_oneclick"]:
        with st.status(f"Re-queue WFO (resume) run_id={resume_pick}…", expanded=True) as status:
            oresp = _post_json(f"/opt/runs/{resume_pick}/resume", {}, timeout=60)
            if not oresp or oresp.get("status") not in {"queued", "re-queued"}:
                status.update(label=f"Resume gagal: {oresp.get('detail') if oresp else 'unknown error'}", state="error")
            else:
                rid = resume_pick
                st.session_state["last_wfo_run_id"] = rid
                status.update(label=f"Resume OK. WFO **queued** (run_id={rid}).", state="complete")
                sse_url = _api_url(f"/opt/runs/{rid}/events")
                st.info(f"SSE events: `{sse_url}`")
                st.session_state["sse_autostart"] = True
                st.session_state["sse_autostart_secs"] = int(st.session_state.get("sse_default_secs", 300))

    # ===== Live SSE feed (di tab ini saja) =====
    if "_sse_events" not in st.session_state:
        st.session_state["_sse_events"] = []
    if "sse_running" not in st.session_state:
        st.session_state["sse_running"] = False
    if "sse_stop_flag" not in st.session_state:
        st.session_state["sse_stop_flag"] = False

    with st.expander("🔴 Live Events (SSE)", expanded=False):
        rid_default = st.session_state.get("last_wfo_run_id", "")
        rid_live = st.text_input("run_id untuk dipantau", value=rid_default, key="sse_run_id")

        col_sse_a, col_sse_b, col_sse_c, col_sse_d, col_sse_e = st.columns([1.2, 1, 1, 1.2, 1.2])
        with col_sse_a:
            start_live = st.button("▶️ Start Live Feed", key="btn_sse_start",
                                   disabled=st.session_state["sse_running"] or not rid_live)
        with col_sse_b:
            stop_feed = st.button("⏹️ Stop Feed", key="btn_sse_stop_feed",
                                  disabled=not st.session_state["sse_running"])
        with col_sse_c:
            cancel_run = st.button("🛑 Cancel Run", key="btn_sse_cancel_run",
                                   disabled=not rid_live)
        with col_sse_d:
            max_secs = st.number_input("Durasi listen (detik)", 10, 7200, int(st.session_state.get("sse_default_secs", 300)), 10)
        with col_sse_e:
            max_rows_live = st.number_input("Max log rows", 50, 5000, 500, 50)

        opt1, opt2, opt3 = st.columns([1,1,1])
        with opt1:
            auto_reconnect = st.checkbox("Auto-reconnect", value=True,
                                         help="Jika koneksi SSE putus, coba reconnect sampai durasi listen habis.")
        with opt2:
            auto_scroll = st.checkbox("Auto-scroll", value=True, help="Scroll otomatis ke baris terbaru.")
        with opt3:
            show_raw = st.checkbox("Show raw JSON", value=False)

        box_info = st.empty()
        box_events = st.empty()
        box_raw = st.empty()

        if st.button("🧹 Clear Log", key="btn_sse_clear"):
            st.session_state["_sse_events"] = []

        # Cancel run via SSE area
        if cancel_run and rid_live:
            cresp = _post_json(f"/opt/runs/{rid_live}/cancel", {})
            if isinstance(cresp, dict) and cresp.get("status"):
                box_info.warning(f"Cancel requested (status backend: {cresp.get('status')}).")
            else:
                box_info.warning("Cancel requested (response tidak jelas).")

        def _append_event(ev: dict):
            t = str(ev.get("type") or "?")
            pair = ev.get("pair") or {}
            sym = pair.get("symbol")
            iv = pair.get("interval")

            # trial number tolerant
            trial_field = ev.get("trial")
            trial_no = trial_field.get("number") if isinstance(trial_field, dict) else trial_field

            # generic score field mapping
            score = None
            if t == "trial_update":
                score = ev.get("value")
            elif t == "fold_progress":
                score = ev.get("value_partial")
            elif t == "best_update":
                score = (ev.get("best") or {}).get("score")
            elif t in ("stage_best", "pair_done"):
                best = ev.get("best") or {}
                score = best.get("score")

            row = {
                "time": _wib_now_str(),
                "type": t, "symbol": sym, "interval": iv,
                "stage": ev.get("stage"),
                "status": ev.get("status"),
                "note": ev.get("reason") or ev.get("msg") or ev.get("error"),
                "trial": trial_no,
                "fold": ev.get("fold_idx"),
                "pct": ev.get("pct"),
                "score": score,
                # prefetch extras
                "have_bars": ev.get("have_bars"),
                "need_bars": ev.get("need_bars"),
                "lookback_bars": ev.get("lookback_bars"),
                "window_start": _to_wib_str(ev.get("window_start")) if ev.get("window_start") else None,
                "window_end": _to_wib_str(ev.get("window_end")) if ev.get("window_end") else None,
                # hybrid meta
                "rank": ev.get("rank"),
                "of": ev.get("of"),
            }
            st.session_state["_sse_events"].append(row)
            if len(st.session_state["_sse_events"]) > int(max_rows_live):
                st.session_state["_sse_events"] = st.session_state["_sse_events"][-int(max_rows_live):]

        def _render_events_table():
            if not st.session_state["_sse_events"]:
                box_events.info("Belum ada event.")
                if show_raw: box_raw.empty()
                return
            df = pd.DataFrame(st.session_state["_sse_events"])
            # nicer order
            pref = ["time","type","symbol","interval","stage","trial","fold","pct","score",
                    "have_bars","need_bars","lookback_bars","window_start","window_end","status","note","rank","of"]
            cols = [c for c in pref if c in df.columns] + [c for c in df.columns if c not in pref]
            df = df[cols]
            box_events.dataframe(df.tail(200), use_container_width=True, hide_index=True)
            if show_raw:
                try:
                    box_raw.code(json.dumps(st.session_state["_sse_events"][-1], ensure_ascii=False, indent=2), language="json")
                except Exception:
                    box_raw.code("{}", language="json")
            if auto_scroll:
                st.write("")  # tiny rerender to keep scrolled

        def _listen_sse_once(run_id: str, read_timeout: int = 65) -> bool:
            """Listen sekali sampai server tutup stream / timeout; return True kalau sukses at least 1 frame."""
            url = _api_url(f"/opt/runs/{run_id}/events")
            box_info.info(f"Listening SSE: {url}")
            got_any = False
            try:
                # Tambah header SSE friendly
                headers = {"Accept": "text/event-stream"}
                with _http().get(url, stream=True, timeout=(5, read_timeout), headers=headers) as r:
                    r.raise_for_status()
                    for raw in r.iter_lines(decode_unicode=True):
                        if st.session_state.get("sse_stop_flag"):
                            box_info.warning("Live feed dihentikan."); break
                        if not raw:
                            continue
                        if raw.startswith("data: "):
                            payload_str = raw[6:].strip()
                            if not payload_str:
                                continue
                            try:
                                ev = json.loads(payload_str)
                            except Exception:
                                continue
                            got_any = True
                            _append_event(ev)
                            _render_events_table()
                            if ev.get("type") == "status" and ev.get("status") in {"done", "failed", "aborted"}:
                                box_info.success(f"Run {run_id} selesai dengan status: {ev.get('status')}")
                                st.session_state["sse_stop_flag"] = True
                                break
                return got_any
            except requests.exceptions.ReadTimeout:
                box_info.info("SSE idle (read timeout). Reconnecting…" if auto_reconnect else "SSE idle.")
                return got_any
            except Exception as e:
                box_info.error(f"SSE error: {e}")
                return got_any

        def _listen_sse(run_id: str, max_seconds: int = 120, reconnect: bool = True):
            start_ts = time.time()
            st.session_state["sse_running"] = True
            st.session_state["sse_stop_flag"] = False
            _render_events_table()
            while not st.session_state.get("sse_stop_flag", False):
                elapsed = time.time() - start_ts
                if elapsed > max_seconds:
                    box_info.warning(f"Live feed berhenti (batas {max_seconds}s).")
                    break
                got = _listen_sse_once(run_id, read_timeout=65)
                if st.session_state.get("sse_stop_flag", False):
                    break
                if not reconnect:
                    break
                # throttle kecil agar tidak spam reconnect
                time.sleep(0.75)
            st.session_state["sse_running"] = False
            _render_events_table()

        # start/stop actions
        if start_live and rid_live:
            st.session_state["_sse_events"] = []
            _listen_sse(rid_live, max_seconds=int(max_secs), reconnect=bool(auto_reconnect))

        if stop_feed and st.session_state["sse_running"]:
            st.session_state["sse_stop_flag"] = True
            box_info.warning("Stop feed requested.")

        # 🔁 Auto-start segera setelah enqueue/resume
        if st.session_state.get("sse_autostart") and rid_live and not st.session_state.get("sse_running"):
            st.session_state["sse_autostart"] = False
            st.session_state["_sse_events"] = []
            _listen_sse(rid_live, max_seconds=int(st.session_state.get("sse_autostart_secs", max_secs)), reconnect=True)

        # Download CSV
        if st.session_state["_sse_events"]:
            df_dl = pd.DataFrame(st.session_state["_sse_events"])
            csv_bytes = df_dl.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download log (CSV)", data=csv_bytes, file_name=f"sse_log_{rid_live or 'run'}.csv", mime="text/csv")

# ---------- TAB: PREVIEW BACKTEST ----------
with tab_preview:
    st.subheader("🧪 Preview Backtest (Per Hari, Multi-call)")
    st.caption("ℹ️ Interval & Min RR akan auto-reset mengikuti Mode.")

    # init & sync preview defaults (tanpa set value langsung; reset-by-pop)
    default_pv_interval, default_pv_min_rr = _ensure_preview_defaults()

    pc1, pc2, pc3 = st.columns([1.2, 1.2, 1])
    with pc1:
        st.selectbox("Mode", options=["swing","intraday","scalping"],
                     index=["swing","intraday","scalping"].index(st.session_state.get("pv_mode","intraday")),
                     key="pv_mode", help="Mengubah Mode akan me-reset default Interval & Min RR.")
        default_pv_interval, default_pv_min_rr = _ensure_preview_defaults()
    with pc2:
        st.selectbox("Interval", options=ALL_INTERVALS,
                     index=ALL_INTERVALS.index(st.session_state.get("pv_interval", default_pv_interval)),
                     key="pv_interval")
    with pc3:
        st.slider("Min RR", 0.5, 3.0, float(st.session_state.get("pv_min_rr", default_pv_min_rr)), 0.1, key="pv_min_rr")

    preset_opts = ["(Tanpa preset)"] + _load_preset_names()
    pb_preset = st.selectbox("Preset Screening", options=preset_opts, index=0,
                             help="Jika dipilih, /screen/backtest akan memakai preset ini.")
    if pb_preset and pb_preset != "(Tanpa preset)":
        st.caption(f"Preset aktif: **{pb_preset}**")
    else:
        st.caption("Preset aktif: —")

    with st.expander("Override Indicators (opsional)", expanded=False):
        cat = _fetch_indicator_catalog()
        its = cat.get("items", []) or []
        grps = cat.get("groups", []) or []
        group_map: Dict[str, List[Dict[str, Any]]] = {}
        for it in its:
            g = it.get("group", "other")
            group_map.setdefault(g, []).append(it)
        for g in group_map:
            group_map[g] = sorted(group_map[g], key=lambda x: str(x.get("name")))

        if "pb_override_selected" not in st.session_state or not isinstance(st.session_state["pb_override_selected"], dict):
            st.session_state["pb_override_selected"] = {}

        def _defaults_for(name: str) -> Dict[str, Any]:
            for it in its:
                if str(it.get("name")) == str(name):
                    params = it.get("params", {}) or {}
                    out = {}
                    for p, meta in params.items():
                        if isinstance(meta, dict) and "default" in meta:
                            out[p] = meta["default"]
                    return out
            return {}

        col_g1, col_g2 = st.columns(2)
        half = (len(grps) + 1)//2
        col_pairs = [(col_g1, grps[:half]), (col_g2, grps[half:])]

        for colc, grp_list in col_pairs:
            with colc:
                for g in grp_list:
                    opts = ["None"] + [str(it.get("name")) for it in group_map.get(g, [])]
                    cur = st.session_state["pb_override_selected"].get(g, {"name": "None", "params": {}})
                    cur_name = cur.get("name", "None")
                    sel_name = st.selectbox(g.capitalize(), options=opts,
                                            index=(opts.index(cur_name) if cur_name in opts else 0),
                                            key=f"pb_sel_{g}")

                    st.session_state["pb_override_selected"][g] = st.session_state["pb_override_selected"].get(g, {"name": "None", "params": {}})
                    st.session_state["pb_override_selected"][g]["name"] = sel_name

                    if sel_name != "None":
                        schema = {}
                        for it in group_map.get(g, []):
                            if it.get("name") == sel_name:
                                schema = it.get("params", {}) or {}
                                break
                        if not st.session_state["pb_override_selected"][g].get("params"):
                            st.session_state["pb_override_selected"][g]["params"] = _defaults_for(sel_name)

                        with st.expander(f"Parameter {sel_name}", expanded=False):
                            newp = dict(st.session_state["pb_override_selected"][g]["params"])
                            for p, meta in (schema.items() if isinstance(schema, dict) else []):
                                ptype = str(meta.get("type","")).lower()
                                pdef = meta.get("default")
                                pmin = meta.get("min")
                                pmax = meta.get("max")
                                choices = meta.get("choices")

                                if choices and isinstance(choices, list):
                                    val = newp.get(p, pdef)
                                    val = st.selectbox(p, options=choices,
                                                       index=(choices.index(val) if val in choices else 0),
                                                       key=f"pb_param_{g}_{p}")
                                    newp[p] = val
                                elif ptype == "int":
                                    val = int(newp.get(p, pdef if pdef is not None else 0))
                                    newp[p] = int(st.number_input(p, value=val,
                                                                  min_value=int(pmin) if pmin is not None else None,
                                                                  max_value=int(pmax) if pmax is not None else None,
                                                                  step=1, key=f"pb_param_{g}_{p}"))
                                elif ptype == "float":
                                    val = float(newp.get(p, pdef if pdef is not None else 0.0))
                                    newp[p] = float(st.number_input(p, value=val,
                                                                    min_value=float(pmin) if pmin is not None else None,
                                                                    max_value=float(pmax) if pmax is not None else None,
                                                                    step=0.1, key=f"pb_param_{g}_{p}"))
                                elif ptype == "bool":
                                    val = bool(newp.get(p, bool(pdef)))
                                    newp[p] = bool(st.checkbox(p, value=val, key=f"pb_param_{g}_{p}"))
                                else:
                                    val = str(newp.get(p, pdef if pdef is not None else ""))
                                    newp[p] = st.text_input(p, value=val, key=f"pb_param_{g}_{p}")
                            st.session_state["pb_override_selected"][g]["params"] = newp
                    else:
                        st.session_state["pb_override_selected"][g]["params"] = {}

        if st.button("↩️ Reset ke Default Mode (hapus override)", key="btn_reset_override"):
            st.session_state["pb_override_selected"] = {}
            st.rerun()

    lc1, lc2, lc3 = st.columns([1.2, 1, 1])
    with lc1:
        topn = st.number_input("Top-N (per hari)", 1, 50, 3, 1, help="Top-N sinyal per hari untuk paket 'topN'.")
    with lc2:
        show_trades = st.checkbox("Tampilkan sebagian trades", value=False, help="Menampilkan cuplikan trades kecil.")
    with lc3:
        timeout_sec = st.number_input("Timeout (detik) per hari)", 30, 1200, 300, 30)

    pv_a, pv_b = st.columns([1.2, 1])
    with pv_a:
        if "dl_running_preview" not in st.session_state:
            st.session_state["dl_running_preview"] = False
        do_preview = st.button("Run Preview Backtest", type="primary",
                               key="btn_preview", disabled=st.session_state["dl_running_preview"])
    with pv_b:
        stop_preview = st.button("🛑 Stop Early", key="btn_stop_preview",
                                 on_click=_set_flag, kwargs={"key": "dl_stop_preview", "value": True},
                                 disabled=not st.session_state.get("dl_running_preview", False))

    if do_preview and not st.session_state["dl_running_preview"]:
        st.session_state["dl_running_preview"] = True
        st.session_state["dl_stop_preview"] = False

        all_symbols = sel_symbols or symbols
        if not all_symbols:
            st.error("Daftar symbols kosong."); st.session_state["dl_running_preview"] = False
        else:
            start_dt = datetime.strptime(start_date.strftime("%Y-%m-%d"), "%Y-%m-%d").date()
            end_dt_v = datetime.strptime(end_date.strftime("%Y-%m-%d"), "%Y-%m-%d").date()
            if end_dt_v < start_dt:
                st.error("'End' harus >= 'Start'"); st.session_state["dl_running_preview"] = False
            else:
                total_days = (end_dt_v - start_dt).days + 1
                per_day_rows: List[Dict[str, Any]] = []
                trades_samples: List[Dict[str, Any]] = []

                tp1_cnt = tp2_cnt = cl_cnt = timeout_cnt = 0
                total_trades = 0
                rr_vals: List[float] = []
                med_rr_vals: List[float] = []
                avg_hold_vals: List[float] = []

                override_payload: Optional[Dict[str, Any]] = None
                if not pb_preset or pb_preset == "(Tanpa preset)":
                    by_group = {}
                    flat_names = []
                    for g, cfg in (st.session_state.get("pb_override_selected") or {}).items():
                        nm = (cfg or {}).get("name", "None")
                        if not nm or nm == "None":
                            continue
                        prm = dict((cfg or {}).get("params") or {})
                        by_group[g] = {"name": nm, "params": prm}
                        flat_names.append(nm)
                    if by_group:
                        override_payload = {"indicators_by_group": by_group, "indicators": sorted(set(flat_names))}

                with st.status(f"Menjalankan preview backtest untuk {total_days} hari…", expanded=True) as status:
                    prog = st.progress(0.0)
                    for i in range(total_days):
                        if st.session_state.get("dl_stop_preview"):
                            status.update(label=f"Dihentikan oleh pengguna di hari ke-{i+1}/{total_days}.", state="error"); break

                        cur_day = start_dt + timedelta(days=i)
                        day_str = cur_day.strftime("%Y-%m-%d")
                        status.update(label=f"[{i+1}/{total_days}] Evaluasi {day_str}…")

                        payload = {
                            "mode": st.session_state.get("pv_mode","intraday"),
                            "interval": st.session_state.get("pv_interval","1h"),
                            "date": day_str,
                            "min_rr": float(st.session_state.get("pv_min_rr", default_pv_min_rr)),
                            "symbols": all_symbols,
                            "topn": int(topn),
                        }
                        if pb_preset and pb_preset != "(Tanpa preset)":
                            payload["preset_name"] = pb_preset
                        else:
                            if override_payload:
                                payload["override"] = override_payload

                        resp = _post_json("/screen/backtest", payload, timeout=int(timeout_sec))
                        if not resp or not resp.get("ok", False):
                            st.warning(f"{day_str}: gagal → {resp.get('detail') if resp else 'unknown error'}")
                            prog.progress(min(1.0, (i+1)/total_days))
                            continue

                        summary = resp.get("summary", {}) or {}
                        dist = resp.get("distribution", {}) or {}

                        day_trades = int(summary.get("total_trades", summary.get("n_trades", 0)) or 0)
                        day_avg_rr = summary.get("avg_rr", None)
                        day_median_rr = summary.get("median_rr", None)

                        per_day_rows.append({
                            "date": day_str,
                            "trades": day_trades,
                            "winrate": summary.get("winrate", None),
                            "avg_rr": day_avg_rr,
                            "median_rr": day_median_rr,
                            "TP2": int(dist.get("TP2", 0) or 0),
                            "TP1": int(dist.get("TP1", 0) or 0),
                            "CL": int(dist.get("CL", 0) or 0),
                            "TIMEOUT": int(dist.get("TIMEOUT", 0) or 0),
                        })

                        total_trades += day_trades
                        tp1_cnt += int(dist.get("TP1", 0) or 0)
                        tp2_cnt += int(dist.get("TP2", 0) or 0)
                        cl_cnt += int(dist.get("CL", 0) or 0)
                        timeout_cnt += int(dist.get("TIMEOUT", 0) or 0)
                        if isinstance(day_avg_rr, (int, float)): rr_vals.append(float(day_avg_rr))
                        if isinstance(day_median_rr, (int, float)): med_rr_vals.append(float(day_median_rr))
                        if isinstance(summary.get("avg_hold_bars"), (int, float)): avg_hold_vals.append(float(summary.get("avg_hold_bars")))
                        if show_trades:
                            trs = resp.get("trades", []) or []
                            if trs:
                                for t in trs[:3]:
                                    for time_col in ["entry_time", "exit_time", "signal_date"]:
                                        if time_col in t: t[time_col] = _to_wib_str(t.get(time_col))
                                trades_samples.extend(trs[:3])

                        prog.progress(min(1.0, (i+1)/total_days))
                    else:
                        status.update(label="Preview selesai.", state="complete")

                wins = tp1_cnt + tp2_cnt
                winrate = (wins / total_trades) if total_trades > 0 else 0.0
                avg_rr = float(sum(rr_vals) / len(rr_vals)) if rr_vals else 0.0
                median_rr = float(pd.Series(med_rr_vals).median()) if med_rr_vals else 0.0
                avg_hold_bars = float(sum(avg_hold_vals)/len(avg_hold_vals)) if avg_hold_vals else 0.0

                if pb_preset and pb_preset != "(Tanpa preset)":
                    st.caption(f"Preset digunakan untuk screening harian: **{pb_preset}**")
                else:
                    by_group = st.session_state.get("pb_override_selected") or {}
                    picked_txt = ", ".join(sorted({cfg["name"] for cfg in by_group.values() if cfg.get("name") and cfg["name"]!="None"})) or "—"
                    st.caption(f"Override indicators: {picked_txt}")

                sc1, sc2, sc3, sc4 = st.columns(4)
                sc1.metric("Total Trades", total_trades)
                sc2.metric("Win Rate", f"{winrate*100:.0f}%")
                sc3.metric("Avg RR (avg-of-days)", f"{avg_rr:.2f}")
                sc4.metric("Median RR (median-of-days)", f"{median_rr:.2f}")

                st.markdown("#### Ringkasan Harian")
                if per_day_rows:
                    df_daily = pd.DataFrame(per_day_rows).rename(columns={
                        "date":"Date","trades":"Trades","winrate":"WinRate","avg_rr":"AvgRR",
                        "median_rr":"MedianRR","TP1":"TP1","TP2":"TP2","CL":"CL","TIMEOUT":"TIMEOUT"
                    })
                    if "WinRate" in df_daily.columns:
                        def _fmt_wr(x):
                            try: return f"{float(x)*100:.0f}%"
                            except Exception: return x
                        df_daily["WinRate"] = df_daily["WinRate"].apply(_fmt_wr)
                    st.dataframe(df_daily, use_container_width=True, hide_index=True)
                else:
                    st.info("Tidak ada ringkasan harian yang dapat ditampilkan.")

                if show_trades and trades_samples:
                    st.markdown("#### Contoh Trades (Cuplikan Kecil)")
                    df_tr = pd.DataFrame(trades_samples)
                    pref_cols = ["symbol","rank","signal_date","outcome","rr_real","entry","tp1","tp2","cl","entry_time","exit_time"]
                    df_tr = df_tr[[c for c in pref_cols if c in df_tr.columns] + [c for c in df_tr.columns if c not in pref_cols]]
                    st.dataframe(df_tr, use_container_width=True, hide_index=True)

        st.session_state["dl_running_preview"] = False
        st.session_state["dl_stop_preview"] = False
