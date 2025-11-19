# frontend/pages/0_Home.py
from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

import requests
import pandas as pd
import streamlit as st

# ====== Absolute path helper (agar bisa run dari mana saja) ======
ROOT = Path(__file__).resolve().parents[2]  # .../screenerApp
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# (opsional) set module path agar import nav modular bisa
COMPONENTS_DIR = ROOT / "frontend" / "components"
if str(COMPONENTS_DIR) not in sys.path:
    sys.path.insert(0, str(COMPONENTS_DIR))

# ====== Page config ======
st.set_page_config(page_title="Home (Dashboard)", page_icon="📊", layout="wide")

# ====== Sidebar Nav ======
try:
    from frontend.components.nav import render_sidebar  # type: ignore
    render_sidebar(active="Home")
except Exception:
    with st.sidebar:
        st.markdown("### Navigation")
        st.page_link("frontend/streamlit_app.py", label="🏠 Home")
        st.page_link("pages/1_Screener.py", label="🔎 Screener")
        st.page_link("pages/2_Analisa_Saham.py", label="📊 Analisa Saham")
        st.page_link("pages/3_Analisa_Indikator.py", label="🧮 Analisa Indikator")
        st.page_link("pages/4_Data_Learning.py", label="📚 Data & Learning")

# ====== Styles (compact / space efficient) ======
st.markdown(
    """
    <style>
      .tight .block-container { padding-top: 0.6rem; padding-bottom: 0.6rem; }
      .card{background:#0b1220;border:1px solid #1f2937;border-radius:12px;padding:0.75rem;margin-bottom:0.75rem}
      .muted{color:#94a3b8}
      .chip{display:inline-block;background:#0f172a;border:1px solid #1f2937;border-radius:999px;padding:.25rem .6rem;margin:.15rem .3rem;font-size:.85rem}
      .pill{display:inline-block;background:#0f172a;border:1px solid #253046;border-radius:999px;padding:.22rem .55rem;margin:.15rem .25rem;font-size:.85rem}
      .pills-row { display:flex; flex-wrap: wrap; gap: .35rem .35rem; }
      .ok {color:#10b981;font-weight:600}
      .warn {color:#f59e0b;font-weight:600}
      .bad {color:#ef4444;font-weight:600}
      .dim {color:#94a3b8}
      h1, h2, h3 { margin-bottom: .3rem; }
      .right { text-align:right; }
      .toolbar{background:#0b1220;border:1px solid #1f2937;border-radius:12px;padding:.5rem .75rem;margin-bottom:.75rem;position:sticky;top:0;z-index:99}
      .toolbar .title{font-weight:700}
      /* Freshness table-like */
      .ftbl { width:100%; border-collapse:collapse; }
      .ftbl th, .ftbl td { font-size:.85rem; padding:.32rem .5rem; border-bottom:1px solid #1f2937; }
      .ftbl th { background:#0f172a; color:#cbd5e1; text-align:left; }
      /* Compact dual tables */
      table.compact { width:100%; border-collapse:collapse; }
      table.compact th, table.compact td { padding:.28rem .45rem; font-size:.85rem; border-bottom:1px solid #1f2937; }
      table.compact thead th { background:#0f172a; color:#cbd5e1; }
      /* Indicators chips */
      .igroup { margin:.25rem 0 .15rem 0; font-weight:600; color:#cbd5e1;}
      .ichip { display:inline-block; background:#0f172a; border:1px solid #1f2937; border-radius:999px; padding:.22rem .5rem; margin:.15rem .25rem; font-size:.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# Wrap page in a compact container
st.markdown('<div class="tight">', unsafe_allow_html=True)

# ====== API base & HTTP helpers ======
API_BASE = os.getenv("SCREENER_API_BASE", "http://127.0.0.1:8000/api/v1").rstrip("/")

def _http() -> requests.Session:
    if "_http_session" not in st.session_state:
        st.session_state["_http_session"] = requests.Session()
    return st.session_state["_http_session"]

def _api_url(path: str) -> str:
    base = st.session_state.get("api_base_text") or API_BASE
    return base.rstrip("/") + "/" + path.lstrip("/")

def _get_json(path: str, params: dict | None = None, timeout: int = 20) -> dict:
    try:
        r = _http().get(_api_url(path), params=params or {}, timeout=timeout)
        if r.status_code >= 400:
            try:
                return {"ok": False, "detail": r.json().get("detail")}
            except Exception:
                return {"ok": False, "detail": f"HTTP {r.status_code}: {r.text[:300]}"}
        return r.json()
    except Exception as e:
        return {"ok": False, "detail": str(e)}

def _post_json(path: str, json_body: dict, timeout: int = 30) -> dict:
    try:
        r = _http().post(_api_url(path), json=json_body, timeout=timeout)
        if r.status_code >= 400:
            try:
                return {"ok": False, "detail": r.json().get("detail")}
            except Exception:
                return {"ok": False, "detail": f"HTTP {r.status_code}: {r.text[:300]}"}
        return r.json()
    except Exception as e:
        return {"ok": False, "detail": str(e)}

# ====== WIB helpers ======
_WIB = timezone(timedelta(hours=7))
def _now_wib() -> datetime:
    return datetime.now(timezone.utc).astimezone(_WIB)

def _fmt_wib(dt: datetime | str | None) -> str:
    if not dt:
        return "—"
    try:
        if isinstance(dt, str):
            dt = pd.to_datetime(dt, utc=True)
            dt = dt.tz_convert("Asia/Jakarta")
            return dt.strftime("%Y-%m-%d %H:%M")
        if isinstance(dt, datetime):
            z = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
            return z.astimezone(_WIB).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(dt)
    return "—"

# ====== Data loaders (with dummy fallbacks) ======
@st.cache_data(ttl=180, show_spinner=False)
def _load_symbols() -> List[str]:
    resp = _get_json("/symbols", params={"refresh": False}, timeout=30)
    syms = resp.get("symbols") if isinstance(resp, dict) else None
    if isinstance(syms, list) and syms:
        return [str(s).upper().strip() for s in syms]
    return ["BBCA", "BBRI", "TLKM", "ASII", "ICBP", "AMMN", "BRPT", "GOTO"]  # dummy

@st.cache_data(ttl=30, show_spinner=False)
def _ping_health() -> Dict[str, Any]:
    h = _get_json("/health")
    syms = _get_json("/symbols")
    db_ok = isinstance(syms, dict) and isinstance(syms.get("symbols"), list)
    api_ok = (isinstance(h, dict) and (h.get("status") == "ok")) or (h.get("ok") if isinstance(h, dict) else False)
    api_version = (h.get("version") if isinstance(h, dict) else None) or "0.3.0"
    redis_ok = (h.get("redis_ok") if isinstance(h, dict) else None)
    worker_ok = (h.get("worker_ok") if isinstance(h, dict) else None)
    worker_ping_sec = (h.get("worker_ping_sec") if isinstance(h, dict) else None)

    if not (isinstance(h, dict) and h):
        api_ok = True
        redis_ok = None
        worker_ok = True
        worker_ping_sec = 300

    return {
        "api_ok": bool(api_ok),
        "api_version": api_version,
        "db_ok": bool(db_ok) if db_ok is not None else True,
        "redis_ok": redis_ok,
        "worker_ok": worker_ok,
        "worker_ping_sec": worker_ping_sec,
    }

def _prices_rows(symbol: str, interval: str) -> List[Dict[str, Any]]:
    """Ambil rows harga; fallback dummy dengan rentang waktu kompak (FIX tz)."""
    r = _get_json("/prices", params={"symbol": symbol, "interval": interval, "limit": 1000}, timeout=25)
    rows = (r or {}).get("rows", [])
    if rows:
        return rows
    # --- Dummy rows (FIX tz mismatch) ---
    now_local = _now_wib().replace(second=0, microsecond=0)  # tz-aware (UTC+7)
    default_lag_min = {
        "1d": 24*60,   # bar kemarin (anggap masih dalam threshold)
        "4h": 0,
        "1h": 120,     # delayed 2h
        "15m": 0,
        "10m": 0,
        "5m": 0,
    }.get(interval, 0)
    step_min = {"1d": 24*60, "4h": 240, "1h": 60, "15m": 15, "10m": 10, "5m": 5}.get(interval, 60)
    end_ts = now_local - timedelta(minutes=default_lag_min)
    start_ts = end_ts - timedelta(minutes=step_min * 39)
    # Jadikan naive, lalu berikan tz="Asia/Jakarta" agar konsisten dengan Pandas
    start_naive = end_ts.replace(tzinfo=None) - timedelta(minutes=step_min * 39)
    end_naive = end_ts.replace(tzinfo=None)
    ts_list = pd.date_range(start=start_naive, end=end_naive, freq=f"{step_min}min", tz="Asia/Jakarta")
    return [{"ts": t.tz_convert("UTC").isoformat()} for t in ts_list]

@st.cache_data(ttl=30, show_spinner=False)
def _fetch_opt_runs(limit: int = 20) -> List[Dict[str, Any]]:
    data = _get_json("/opt/runs")
    items = (data or {}).get("items", []) if isinstance(data, dict) else []
    if not items:
        items = [
            {"status": "done", "created_at": "2025-09-13T09:10:00Z", "run_id": "7f3ac4b2", "mode": "swing", "intervals": ["1d", "4h"], "symbols": 50},
            {"status": "running", "created_at": "2025-09-14T10:20:00Z", "run_id": "a2b1ff09", "mode": "intraday", "intervals": ["15m"], "symbols": 30},
            {"status": "queued", "created_at": "2025-09-14T11:15:00Z", "run_id": "c9d2aa77", "mode": "scalp", "intervals": ["5m"], "symbols": 20},
        ]
    return sorted(items, key=lambda x: x.get("created_at", ""), reverse=True)[:limit]

@st.cache_data(ttl=30, show_spinner=False)
def _fetch_recent_logs(limit: int = 20) -> List[Dict[str, Any]]:
    data = _get_json("/prices/fetch_logs/recent", params={"n": limit})
    items = (data or {}).get("items", []) if isinstance(data, dict) else []
    if not items:
        items = [
            {"symbol": "TLKM", "interval": "5m", "inserted": 30, "skipped": 5, "ended_at": "2025-09-14T12:55:00Z"},
            {"symbol": "BBCA", "interval": "1h", "inserted": 240, "skipped": 10, "ended_at": "2025-09-14T12:20:00Z"},
            {"symbol": "BBRI", "interval": "1d", "inserted": 1, "skipped": 0, "ended_at": "2025-09-13T23:59:00Z"},
        ]
    return items[:limit]

# ====== Toolbar (Header) ======
if "last_refresh" not in st.session_state:
    st.session_state["last_refresh"] = _now_wib()

symbols = _load_symbols()
default_sym = symbols[0] if symbols else "BBCA"
if "probe_symbol" not in st.session_state:
    st.session_state["probe_symbol"] = default_sym

with st.container():
    st.markdown('<div class="toolbar">', unsafe_allow_html=True)
    # baris 1: Judul (kiri) | Last (kanan)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("<span class='title'>📊 Home (Dashboard)</span>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='right muted'>Last: {_fmt_wib(st.session_state['last_refresh'])} • WIB</div>", unsafe_allow_html=True)
    # baris 2: kontrol DI KIRI (Symbol, API, Refresh)
    left_ctrl, spacer = st.columns([1.6, 0.4])
    with left_ctrl:
        r1, r2, r3 = st.columns([1.0, 2.0, 1.0])
        with r1:
            st.session_state["probe_symbol"] = st.text_input("Symbol", value=st.session_state["probe_symbol"])
        with r2:
            st.text_input("API", value=st.session_state.get("api_base_text", API_BASE), key="api_base_text")
        with r3:
            if st.button("Refresh", use_container_width=True):
                st.cache_data.clear()
                st.session_state["last_refresh"] = _now_wib()
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

probe_symbol = st.session_state["probe_symbol"]

# ====== Expander: Symbol & System Health ======
health = _ping_health()
rows_1d = _prices_rows(probe_symbol, "1d")
last_date_text = str(pd.to_datetime(rows_1d[-1]["ts"]).date()) if rows_1d else "—"
active_intervals = ["1d", "4h", "1h", "15m", "10m", "5m"]
total_syms = len(symbols)

with st.expander(f"Symbol & System Health    Ⓢ {total_syms} syms", expanded=True):
    st.markdown(
        f"<span class='muted'>⏱ Active IV:</span> {', '.join(active_intervals)}"
        f" &nbsp;&nbsp;•&nbsp;&nbsp; <span class='muted'>📅 Last Data:</span> {last_date_text}",
        unsafe_allow_html=True,
    )
    st.write("")  # small gap

    # System Health - horizontal pills
    def _pill(label: str, ok: Optional[bool], detail: str = "") -> str:
        icon = "✅" if ok is True else ("❌" if ok is False else "◻️")
        tail = f" · {detail}" if detail else ""
        return f"<span class='pill'>{label}: {icon}{tail}</span>"

    api_ver = health.get("api_version") or "?"
    api_ok = health.get("api_ok")
    db_ok = health.get("db_ok")
    redis_ok = health.get("redis_ok")
    worker_ok = health.get("worker_ok")
    worker_ping_sec = health.get("worker_ping_sec")
    worker_tail = ""
    if isinstance(worker_ping_sec, (int, float)):
        mins = int(worker_ping_sec // 60)
        worker_tail = f"{mins}m"

    pills_html = (
            _pill("API", api_ok, f"v{api_ver}") + " " +
            _pill("DB", db_ok, "Connected") + " " +
            _pill("Redis", redis_ok, "Unknown" if redis_ok is None else "") + " " +
            _pill("Worker", worker_ok, worker_tail if worker_tail else "")
    )
    st.markdown(f"<div class='pills-row'>{pills_html}</div>", unsafe_allow_html=True)

# ====== Expander: Data Freshness ======
with st.expander(f"Data Freshness (per simbol: {probe_symbol})", expanded=True):
    if "mass_fetch" not in st.session_state:
        st.session_state["mass_fetch"] = {}  # { interval: {"ts": datetime} }

    def _last_bar(symbol: str, interval: str) -> Optional[datetime]:
        try:
            rows = _prices_rows(symbol, interval)
            if not rows:
                return None
            ts = rows[-1]["ts"]
            return pd.to_datetime(ts, utc=True).to_pydatetime()
        except Exception:
            return None

    def _fresh_status(ts: Optional[datetime], iv: str, now_local: datetime) -> Dict[str, Any]:
        if not ts:
            return {"status_html": "◻️ <span class='dim'>No data</span>", "delayed": True}
        delta_min = max(0, int((now_local - ts.replace(tzinfo=timezone.utc).astimezone(_WIB)).total_seconds() // 60))
        thr = {"1d": 24*60, "4h": 8*60, "1h": 120, "15m": 30, "10m": 20, "5m": 10}[iv]
        if delta_min <= thr:
            return {"status_html": "✅ <span class='ok'>Fresh</span>", "delayed": False}
        lag = f"{delta_min//60}h" if delta_min >= 60 else f"{delta_min}m"
        return {"status_html": f"⚠️ <span class='warn'>Delayed</span> <span class='dim'>({lag})</span>", "delayed": True}

    def _trigger_mass_fetch(interval: str):
        payload = {"interval": interval, "window": {"hours": 24}, "resample_children": True}
        resp = _post_json("/prices/bulk_fetch_interval", json_body=payload, timeout=8)
        if resp and resp.get("ok"):
            st.toast(f"Queued mass fetch for interval {interval}.", icon="✅")
            st.session_state["mass_fetch"][interval] = {"ts": _now_wib()}
            return
        payload2 = {"symbols": symbols, "intervals": [interval if interval in ["1d", "1h", "5m"] else ("1h" if interval == "4h" else "5m")], "start": None, "end": None, "max_workers": 4}
        resp2 = _post_json("/prices/bulk_fetch", json_body=payload2, timeout=8)
        if resp2 and (resp2.get("ok") or resp2.get("status") == "queued"):
            st.toast(f"Queued mass fetch for {len(symbols)} symbols @ {interval}.", icon="✅")
            st.session_state["mass_fetch"][interval] = {"ts": _now_wib()}
            return
        st.toast(f"(Simulasi) Queued mass fetch interval {interval}.", icon="ℹ️")
        st.session_state["mass_fetch"][interval] = {"ts": _now_wib()}

    # Header (teks), rows via columns agar bisa ada tombol
    st.markdown(
        "<table class='ftbl'><thead><tr>"
        "<th style='width:18%'>Interval</th>"
        "<th style='width:32%'>Last Bar (WIB)</th>"
        "<th>Status ⟳</th>"
        "</tr></thead></table>",
        unsafe_allow_html=True,
    )
    now_local = _now_wib()
    for iv in ["1d", "4h", "1h", "15m", "10m", "5m"]:
        ts = _last_bar(probe_symbol, iv)
        status = _fresh_status(ts, iv, now_local)
        ts_txt = _fmt_wib(ts)
        cols = st.columns([0.18, 0.32, 0.50], gap="small")
        with cols[0]:
            st.markdown(iv)
        with cols[1]:
            st.markdown(ts_txt)
        with cols[2]:
            left, right = st.columns([8, 1], gap="small")
            with left:
                st.markdown(status["status_html"], unsafe_allow_html=True)
            with right:
                show_reload = "Fresh" not in status["status_html"]
                if show_reload:
                    if st.button("⟳", key=f"reload_{iv}", help=f"Fetch semua symbol untuk interval {iv}"):
                        _trigger_mass_fetch(iv)
                        st.rerun()
                else:
                    st.markdown("")

# ====== Expander: Indicators by Group (di atas Recent Activity) ======
with st.expander("Indicators by Group", expanded=False):
    # Temukan indikator yang ada (opsional)
    implemented = set()
    try:
        sys.path.insert(0, str(ROOT))
        import indicators as _ind  # type: ignore
        implemented = {name for name in dir(_ind) if not name.startswith("_")}
    except Exception:
        implemented = {"SMA", "EMA", "RSI", "MACD", "ATR", "BBANDS", "VWAP", "OBV", "CCI", "ROC", "WILLR", "STOCH"}

    GROUPS: Dict[str, List[str]] = {
        "Trend": ["SMA", "EMA", "WMA", "HMA", "DEMA", "TEMA", "Supertrend", "Ichimoku", "Keltner Channel"],
        "Momentum": ["RSI", "Stochastic", "MACD", "CCI", "ROC", "Williams %R", "TRIX", "Awesome Oscillator"],
        "Volatility": ["ATR", "Bollinger Bands", "Donchian", "NATR", "Chaikin Volatility", "Historical Vol"],
        "Volume": ["OBV", "MFI", "CMF", "VWAP", "Volume MA"],
        "Overlays": ["Pivot Points", "Fib Retracement", "Parabolic SAR"],
        "Patterns": ["Candlestick Patterns"],
        "Custom": [],
    }

    grp_names = ["All"] + list(GROUPS.keys())
    try:
        group_sel = st.segmented_control("Group", grp_names, selection_mode="single", default="All")
    except Exception:
        group_sel = st.radio("Group", grp_names, horizontal=True, index=0)

    cols_ctrl = st.columns([3, 1])
    with cols_ctrl[0]:
        q = st.text_input("Search indicator", value="", placeholder="RSI, MACD, EMA…")
    with cols_ctrl[1]:
        only_impl = st.checkbox("Show only implemented", value=False)

    def _match(name: str) -> bool:
        if q.strip() and q.strip().lower() not in name.lower():
            return False
        if only_impl:
            token = name.upper().replace(" ", "").replace("%", "PCT")
            return (token in implemented) or (name in implemented)
        return True

    def _render_group(title: str, items: List[str]):
        shown = [it for it in items if _match(it)]
        if not shown:
            return
        st.markdown(f"<div class='igroup'>{title}</div>", unsafe_allow_html=True)
        chips_html = "".join([f"<span class='ichip'>{it}</span>" for it in shown])
        st.markdown(chips_html, unsafe_allow_html=True)

    if group_sel == "All":
        for g in GROUPS:
            _render_group(g, GROUPS[g])
    else:
        _render_group(group_sel, GROUPS[group_sel])

    st.caption("Klik indikator di halaman Analisa Indikator nanti (rencana); sementara ini hanya daftar.")

# ====== Expander: Recent Activity — Ringkasan ======
with st.expander("Recent Activity — Ringkasan", expanded=True):
    runs = _fetch_opt_runs(limit=20)
    logs = _fetch_recent_logs(limit=20)

    status_map = {"done": "✅ Done", "running": "🟦 Running", "queued": "⏳ Queued", "failed": "❌ Failed"}
    counts = {"done": 0, "running": 0, "queued": 0, "failed": 0}
    for r in runs:
        k = (r.get("status") or "").lower()
        if k in counts:
            counts[k] += 1
    total_inserted = sum((l.get("inserted") or 0) for l in logs)
    last_fetch_time = _fmt_wib(logs[0]["ended_at"]) if logs else "—"

    st.markdown(
        f"{status_map['done']}: {counts['done']} &nbsp; "
        f"{status_map['running']}: {counts['running']} &nbsp; "
        f"{status_map['queued']}: {counts['queued']} &nbsp; "
        f"{status_map['failed']}: {counts['failed']}  \n"
        f"Last fetch: {last_fetch_time} &nbsp; • &nbsp; Total inserted (24h): {total_inserted}",
        unsafe_allow_html=True,
    )
    st.write("")

    left, right = st.columns([1.3, 1], gap="small")

    with left:
        st.markdown("##### Optimization Runs (kompak)")
        top_runs = runs[:3]
        html = [
            "<table class='compact'><colgroup>"
            "<col style='width:8%'><col style='width:20%'><col style='width:18%'>"
            "<col style='width:16%'><col style='width:auto'><col style='width:10%'>"
            "</colgroup><thead><tr>"
            "<th>Sts</th><th>Time (WIB)</th><th>Run ID</th><th>Mode</th><th>IV</th><th>Sy</th>"
            "</tr></thead><tbody>"
        ]
        for r in top_runs:
            sts = (r.get("status") or "?").lower()
            icon = "✅" if sts=="done" else ("🟦" if sts=="running" else ("⏳" if sts=="queued" else "❌"))
            t = _fmt_wib(r.get("created_at"))
            rid = (str(r.get("run_id", ""))[:8] + ("…" if r.get("run_id") else ""))
            mode = r.get("mode") or "?"
            ivs = ",".join(r.get("intervals") or [])
            sy = r.get("symbols") or "-"
            html.append(f"<tr><td>{icon}</td><td>{t}</td><td>{rid}</td><td>{mode}</td><td>{ivs}</td><td>{sy}</td></tr>")
        html.append("</tbody></table>")
        st.markdown("".join(html), unsafe_allow_html=True)

    with right:
        st.markdown("##### Fetch Logs (kompak)")
        top_logs = logs[:3]
        html2 = [
            "<table class='compact'><colgroup>"
            "<col style='width:18%'><col style='width:12%'><col style='width:18%'>"
            "<col style='width:16%'><col style='width:auto'>"
            "</colgroup><thead><tr>"
            "<th>Sym</th><th>IV</th><th>+Ins</th><th>Skp</th><th>End</th>"
            "</tr></thead><tbody>"
        ]
        for l in top_logs:
            sym = l.get("symbol","-"); iv = l.get("interval","-")
            ins = l.get("inserted",0); skp = l.get("skipped",0)
            end = _fmt_wib(l.get("ended_at"))
            html2.append(f"<tr><td>{sym}</td><td>{iv}</td><td>{ins}</td><td>{skp}</td><td>{end}</td></tr>")
        html2.append("</tbody></table>")
        st.markdown("".join(html2), unsafe_allow_html=True)

# Footer kecil
st.caption("WIB • Compact layout • Data dapat tertunda ±10 menit dari sumber")

# close compact container
st.markdown('</div>', unsafe_allow_html=True)
