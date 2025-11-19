# frontend/pages/1_Screener.py
from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone, date
from itertools import islice
from typing import List, Dict, Any, Optional

import math
import pandas as pd
import streamlit as st

# --- Path hack agar bisa absolute import saat run dari mana saja ---
_THIS = os.path.abspath(__file__)
_FRONTEND_DIR = os.path.dirname(os.path.dirname(_THIS))          # .../frontend
_APP_ROOT = os.path.dirname(_FRONTEND_DIR)                       # .../screenerApp
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

# --- Import komponen UI & API ---
from frontend.components.nav import render_sidebar

try:
    from frontend.components.api import (
        api_screen_run,
        api_screen_backtest,
        api_symbols,
        api_presets_list,
        api_indicators_catalog,
    )
except Exception as e:
    st.error(f"Gagal import API components: {e}")
    st.stop()

# ================== Cache & Helpers ==================
@st.cache_data(ttl=300, show_spinner=False)
def _fetch_symbols(q: Optional[str] = None) -> List[str]:
    try:
        return api_symbols(refresh=False, q=q)
    except Exception:
        return []

@st.cache_data(ttl=120, show_spinner=False)
def _fetch_preset_names() -> List[str]:
    """Ambil daftar preset dari backend → kembalikan list nama (dengan sentinel '(Tanpa preset)')."""
    try:
        items = api_presets_list()
        names = [it.get("name", "") for it in items if isinstance(it, dict) and it.get("name")]
        return ["(Tanpa preset)"] + names
    except Exception:
        return ["(Tanpa preset)"]

@st.cache_data(ttl=300, show_spinner=False)
def _fetch_indicator_catalog() -> Dict[str, Any]:
    """
    Ambil katalog indikator dinamis dari backend agar UI tidak hardcode.
    Bentuk minimal: {"items":[{"name":"KC","params":{...},"group":"channel"}, ...], "version":"...","groups":[...]}
    """
    try:
        data = api_indicators_catalog()
        if not isinstance(data, dict):
            return {"items": [], "version": None, "groups": []}
        data.setdefault("items", [])
        data.setdefault("groups", [])
        return data
    except Exception:
        return {"items": [], "version": None, "groups": []}

def _chunks(lst, size):
    it = iter(lst)
    while True:
        chunk = list(islice(it, size))
        if not chunk:
            break
        yield chunk

def _today_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")

def _catalog_defaults_for(name: str, catalog: Dict[str, Any]) -> Dict[str, Any]:
    """Ambil default params utk indikator 'name' dari respons katalog dinamis."""
    if not name or not isinstance(catalog, dict):
        return {}
    items = catalog.get("items", []) or []
    for it in items:
        if str(it.get("name")) == str(name):
            params = it.get("params", {}) or {}
            out = {}
            for p, meta in params.items():
                if isinstance(meta, dict) and "default" in meta:
                    out[p] = meta["default"]
            return out
    return {}

# Preset indikator & interval per mode (masih dipakai untuk seed UI umum/TP/CL)
DEFAULT_PRESETS = {
    "swing": {
        "interval": "1d",
        "tp_method": "ATR",
        "cl_method": "ATR 1.2",
        "min_rr": 1.2,
    },
    "intraday": {
        "interval": "1h",
        "tp_method": "Next Resistance",
        "cl_method": "Percent",
        "min_rr": 1.0,
    },
    "scalping": {
        "interval": "5m",
        "tp_method": "Min %",
        "cl_method": "Percent",
        "min_rr": 0.7,
    },
}

DEFAULT_LOOKBACK = {"1d": 350, "4h": 600, "1h": 700, "15m": 900, "10m": 1000, "5m": 1200}
MODE_ADJUST = {"swing": 1.0, "intraday": 0.9, "scalping": 0.8}

# === Default indikator per mode (harus cocok dengan nama di CATALOG) ===
MODE_DEFAULTS = {
    "swing": {
        "trend":   {"name": "EMA"},
        "momentum":{"name": "RSI"},
        "strength":{"name": "ADX"},
        "volume":  {"name": "OBV_Slope"},
        "channel": {"name": "BB"},
    },
    "intraday": {
        "trend":   {"name": "EMA"},
        "momentum":{"name": "StochRSI"},
        "strength":{"name": "ADX"},
        "volume":  {"name": "OBV_Slope"},
        "channel": {"name": "KC"},
    },
    "scalping": {
        "trend":   {"name": "EMA"},
        "momentum":{"name": "StochRSI"},
        "strength":{"name": "ADX"},
        "volume":  {"name": "OBV_Slope"},
        "channel": {"name": "None"},  # scalping bisa tanpa channel
    },
}

# ========== Fallback bila katalog gagal ==========
FALLBACK_GROUPS = ["trend","momentum","strength","volume","channel"]
FALLBACK_ITEMS = [
    {"name":"EMA","group":"trend","params":{"fast":{"type":"int","default":20},"slow":{"type":"int","default":50}}},
    {"name":"RSI","group":"momentum","params":{"length":{"type":"int","default":14}}},
    {"name":"ADX","group":"strength","params":{"length":{"type":"int","default":14}}},
    {"name":"ATR","group":"volatility","params":{"length":{"type":"int","default":14}}},
    {"name":"BB","group":"channel","params":{"length":{"type":"int","default":20},"std":{"type":"float","default":2.0}}},
]

# ================== Session Helpers (Step 3) ==================
RUN_STATE_KEYS = [
    "last_screening", "last_screening_run_id",
    "last_backtest", "last_backtest_run_id",
    "bt_meta", "screening_run_started",
    "screening_run_finished",
]

def _new_run_id() -> str:
    u = uuid.uuid4().hex[:8]
    return f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{u}"

def _reset_for_new_run():
    for k in RUN_STATE_KEYS:
        if k in st.session_state:
            del st.session_state[k]
    st.session_state["run_id"] = _new_run_id()
    st.session_state["pending_run"] = True  # akan dieksekusi setelah rerender

# ================== Seed Session State ==================
def _apply_preset_values(mode: str):
    mode_safe = (mode or "intraday").strip().lower()
    if mode_safe not in DEFAULT_PRESETS:
        mode_safe = "intraday"
    seed = DEFAULT_PRESETS[mode_safe]
    st.session_state["interval"] = seed["interval"]
    st.session_state["tp_method"] = seed["tp_method"]
    st.session_state["cl_method"] = seed["cl_method"]
    st.session_state["min_rr"] = seed["min_rr"]

def _apply_mode_indicator_defaults(mode: str, catalog: Dict[str, Any]):
    """
    Set default indikator per group sesuai MODE_DEFAULTS[mode].
    Mengisi st.session_state["indicators_selected"] : group -> {"name": "...", "params": {...}}
    Hanya diterapkan jika preset = (Tanpa preset).
    """
    mode_key = (mode or "intraday").strip().lower()
    if mode_key not in MODE_DEFAULTS:
        mode_key = "intraday"

    # Jangan override bila user memilih preset
    if st.session_state.get("selected_preset_name") not in (None, "", "(Tanpa preset)"):
        return

    base = MODE_DEFAULTS[mode_key]
    updated = {}
    # pakai groups dari katalog bila ada
    groups = catalog.get("groups") or FALLBACK_GROUPS
    for g in groups:
        spec = base.get(g, {"name": "None"})
        name = spec.get("name", "None")
        if name == "None":
            updated[g] = {"name": "None", "params": {}}
        else:
            defaults = _catalog_defaults_for(name, catalog)
            updated[g] = {"name": name, "params": defaults}
    st.session_state["indicators_selected"] = updated

def _preset_active() -> bool:
    return (st.session_state.get("selected_preset_name") not in (None, "", "(Tanpa preset)")) and bool(
        st.session_state.get("use_preset_override", True)
    )

def _seed_state_once():
    if st.session_state.get("seeded"):
        return
    st.session_state["seeded"] = True
    st.session_state["mode"] = "intraday"
    st.session_state["_last_mode"] = "intraday"
    _apply_preset_values("intraday")
    st.session_state["enable_backdate"] = False
    st.session_state["tanggal"] = date.fromisoformat(_today_utc_str())
    st.session_state["tp_percent"] = 2.0
    st.session_state["cl_percent"] = 1.0
    st.session_state["use_ml"] = True
    st.session_state["filter_symbols"] = []
    st.session_state["pending_preset"] = False
    st.session_state["pending_run"] = False
    st.session_state["run_id"] = _new_run_id()
    st.session_state["selected_preset_name"] = "(Tanpa preset)"
    st.session_state["use_preset_override"] = True  # default: jika preset dipilih, override indikator manual

    # seed default indikator sesuai mode aktif (intraday) dari katalog
    try:
        cat0 = _fetch_indicator_catalog()
        if not cat0.get("items"):
            # fallback
            cat0 = {"items": FALLBACK_ITEMS, "groups": FALLBACK_GROUPS, "version": None}
        _apply_mode_indicator_defaults("intraday", cat0)
    except Exception:
        pass

_seed_state_once()

# preset mode lokal
if st.session_state.get("pending_preset"):
    _apply_preset_values(st.session_state.get("mode", "intraday"))
    st.session_state["pending_preset"] = False

# deteksi perubahan mode
if st.session_state.get("_last_mode") != st.session_state.get("mode"):
    mode_now = st.session_state.get("mode", "intraday")
    _apply_preset_values(mode_now)
    try:
        cat_now = _fetch_indicator_catalog()
        if not cat_now.get("items"):
            cat_now = {"items": FALLBACK_ITEMS, "groups": FALLBACK_GROUPS, "version": None}
        _apply_mode_indicator_defaults(mode_now, cat_now)
    except Exception:
        pass
    st.session_state["_last_mode"] = mode_now

# ================== UI ==================
st.set_page_config(page_title="Screener", layout="wide")
render_sidebar(active="Screener")

# Styling card
st.markdown("""
<style>
.card { border:1px solid rgba(250,250,250,0.15); border-radius:10px; padding:18px; margin:10px 0; background:rgba(255,255,255,0.02); }
.h-title { font-size:1.5rem; font-weight:700; margin-bottom:6px; }
.h-sub { font-size:1.05rem; opacity:.9; margin-bottom:12px; }
.kpi { font-size:.9rem; opacity:.8; margin-bottom:4px; }
.kpi-val { font-size:1.4rem; font-weight:700; }
.sep { height:1px; background: rgba(250,250,250,0.08); margin: 12px 0 6px 0; }
.runid { font-size:.8rem; opacity:.7; }
.paramcap { font-size:.85rem; opacity:.8; margin-bottom:4px; }
</style>
""", unsafe_allow_html=True)

st.markdown("## 🔎 Screener")

# --- Row 1: Mode | Interval | Backdate + Tanggal ---
c1, c2, c3a, c3b = st.columns([1.2, 1.0, 0.7, 1.1], gap="small")

with c1:
    st.segmented_control("Mode", options=["swing", "intraday", "scalping"], selection_mode="single", key="mode")

with c2:
    _interval_opts = ["1d", "4h", "1h", "15m", "10m", "5m"]
    st.selectbox("Interval", options=_interval_opts, key="interval")

with c3a:
    prev_bd = bool(st.session_state.get("enable_backdate"))
    st.checkbox("Backdate", key="enable_backdate")
    if not prev_bd and st.session_state.get("enable_backdate", False):
        st.session_state["bt_after"] = True

with c3b:
    if st.session_state.get("enable_backdate"):
        st.date_input("Tanggal", key="tanggal", format="YYYY-MM-DD")
    else:
        _today = date.fromisoformat(_today_utc_str())
        st.date_input("Tanggal (hari ini, non-editable)", value=_today, format="YYYY-MM-DD", disabled=True, key="tanggal_disabled")

st.divider()

# --- Preset Screening (NEW) ---
preset_names = _fetch_preset_names()
preset_col1, preset_col2 = st.columns([1.5, 4.5])
with preset_col1:
    st.selectbox(
        "Preset",
        options=preset_names,
        key="selected_preset_name",
        help="Jika dipilih, screening akan memakai indikator adaptif dari preset. Jika '(Tanpa preset)', pakai default & pilihan manual."
    )
with preset_col2:
    # Toggle pakai preset untuk override indikator manual (default True saat preset ≠ '(Tanpa preset)')
    default_use = st.session_state.get("use_preset_override", True)
    if st.session_state.get("selected_preset_name") == "(Tanpa preset)":
        default_use = False
    st.toggle("Gunakan preset (override indikator manual)", value=default_use, key="use_preset_override")
    st.caption("Preset diambil dari **/presets**. Buat dari tab *Data & Learning* » *Simpan sebagai preset*.")

# --- Tombol preset mode lokal (old behavior) ---
preset_col_btn, _ = st.columns([1, 5])
with preset_col_btn:
    if st.button("Gunakan Preset Mode", type="secondary"):
        st.session_state["pending_preset"] = True
        st.rerun()

# ================== Dynamic Indicators (by group) ==================
catalog = _fetch_indicator_catalog()
if not catalog.get("items"):
    st.warning("Gagal memuat katalog indikator; menampilkan opsi default minimal.")
    catalog = {"items": FALLBACK_ITEMS, "version": None, "groups": FALLBACK_GROUPS}

items = catalog.get("items", []) or []
groups = catalog.get("groups", []) or FALLBACK_GROUPS

# Build mapping: group -> sorted list of indicator names
group_map: Dict[str, List[str]] = {}
for it in items:
    g = it.get("group", "other")
    nm = it.get("name")
    if not nm:
        continue
    group_map.setdefault(g, []).append(str(nm))
for g in group_map:
    group_map[g] = sorted(group_map[g])

st.markdown("### ⚙️ Jenis Indikator")
# render 5 kolom utama untuk 5 grup umum; grup lain (jika ada) ditampilkan menyusul
first_five = ["trend","momentum","strength","volume","channel"]
main_groups = [g for g in first_five if g in groups]
other_groups = [g for g in groups if g not in main_groups]

# state penampung pilihan indikator & param
if "indicators_selected" not in st.session_state or not isinstance(st.session_state["indicators_selected"], dict):
    st.session_state["indicators_selected"] = {}

def _render_group_selector(group: str, disabled: bool = False):
    # ambil pilihan saat ini
    sel_map = st.session_state.get("indicators_selected", {}) or {}
    cur = sel_map.get(group, {"name":"None","params":{}})
    cur_name = cur.get("name", "None")

    # opsi: "None" + semua indikator dalam grup tsb
    opts = ["None"] + group_map.get(group, [])
    sel_name = st.selectbox(
        group.capitalize(),
        options=opts,
        index=(opts.index(cur_name) if cur_name in opts else 0),
        key=f"sel_{group}",
        disabled=disabled
    )

    # simpan name
    if group not in st.session_state["indicators_selected"]:
        st.session_state["indicators_selected"][group] = {"name": sel_name, "params": {}}
    else:
        st.session_state["indicators_selected"][group]["name"] = sel_name

    # render param jika ada
    if sel_name != "None":
        # cari schema param utk indikator ini
        schema = {}
        for it in items:
            if it.get("name") == sel_name:
                schema = it.get("params", {}) or {}
                break

        # init default bila kosong
        if not st.session_state["indicators_selected"][group].get("params"):
            defaults = _catalog_defaults_for(sel_name, catalog)
            st.session_state["indicators_selected"][group]["params"] = dict(defaults)

        with st.expander(f"Parameter {sel_name}", expanded=False):
            new_params = dict(st.session_state["indicators_selected"][group]["params"])
            for p, meta in schema.items():
                ptype = str(meta.get("type","")).lower()
                pdef = meta.get("default")
                pmin = meta.get("min")
                pmax = meta.get("max")
                choices = meta.get("choices")

                label = f"{p}"
                if choices and isinstance(choices, list):
                    val = new_params.get(p, pdef)
                    val = st.selectbox(label, options=choices, index=(choices.index(val) if val in choices else 0),
                                       key=f"param_{group}_{p}", disabled=disabled)
                    new_params[p] = val
                elif ptype == "int":
                    val = new_params.get(p, pdef if pdef is not None else 0)
                    step = 1
                    new_params[p] = int(st.number_input(label, value=int(val), step=step,
                                                        min_value=int(pmin) if pmin is not None else None,
                                                        max_value=int(pmax) if pmax is not None else None,
                                                        key=f"param_{group}_{p}", disabled=disabled))
                elif ptype == "float":
                    val = float(new_params.get(p, pdef if pdef is not None else 0.0))
                    step = 0.1
                    new_params[p] = float(st.number_input(label, value=float(val), step=step,
                                                          min_value=float(pmin) if pmin is not None else None,
                                                          max_value=float(pmax) if pmax is not None else None,
                                                          key=f"param_{group}_{p}", disabled=disabled))
                elif ptype == "bool":
                    val = bool(new_params.get(p, bool(pdef)))
                    new_params[p] = bool(st.checkbox(label, value=val, key=f"param_{group}_{p}", disabled=disabled))
                else:
                    val = str(new_params.get(p, pdef if pdef is not None else ""))
                    new_params[p] = st.text_input(label, value=val, key=f"param_{group}_{p}", disabled=disabled)

            # simpan param
            st.session_state["indicators_selected"][group]["params"] = new_params
    else:
        st.session_state["indicators_selected"][group]["params"] = {}

# render 5 utama
controls_disabled = _preset_active()
cols = st.columns(len(main_groups) if main_groups else 1, gap="small")
for i, g in enumerate(main_groups):
    with cols[i]:
        _render_group_selector(g, disabled=controls_disabled)

# render grup lainnya (jika ada)
if other_groups:
    st.markdown("#### Indikator Sekunder")
    sec_cols = st.columns(len(other_groups), gap="small")
    for i, g in enumerate(other_groups):
        with sec_cols[i]:
            _render_group_selector(g, disabled=controls_disabled)

if controls_disabled:
    st.info("Preset aktif — indikator manual dinonaktifkan dan akan diabaikan saat screening/backtest.")

# Tombol reset default mode
reset_col, _ = st.columns([1,4])
with reset_col:
    if st.button("↩️ Reset ke default mode ini", disabled=controls_disabled):
        try:
            _apply_mode_indicator_defaults(st.session_state.get("mode","intraday"), catalog)
            st.success("Indikator dikembalikan ke default mode ini.")
        except Exception:
            st.warning("Gagal mengembalikan default indikator.")

# --- Dynamic Indicators Catalog (informational) ---
with st.expander("📚 Daftar indikator (dinamis dari backend)", expanded=False):
    ver = catalog.get("version") or "-"
    its = catalog.get("items", []) or []
    st.caption(f"Versi katalog: **{ver}** — total {len(its)} indikator.")
    if its:
        st.dataframe(
            pd.DataFrame([{"name": it.get("name",""), "group": it.get("group",""), "params": it.get("params", {})} for it in its]),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.caption("Tidak ada katalog indikator dari backend saat ini.")

st.divider()

# --- Row 3: TP / CL settings ---
TP_OPTIONS = ["ATR", "Fibonacci", "Next Resistance", "Min %"]
CL_OPTIONS = ["ATR 1.0", "ATR 1.2", "ATR 1.5", "Percent"]

st.markdown("### 🎯 TP / CL Settings")
tpc1, tpc2, tpc3, tpc4 = st.columns(4, gap="small")
disabled_tc = _preset_active()  # tetap tampil tapi bisa dimatikan jika mau strict
with tpc1: st.selectbox("TP Method", TP_OPTIONS, key="tp_method", disabled=False)
with tpc2: st.selectbox("CL Method", CL_OPTIONS, key="cl_method", disabled=False)
with tpc3: st.number_input("TP % (bila Min % / Fibonacci/Next diabaikan)", min_value=0.1, max_value=50.0, key="tp_percent", disabled=False)
with tpc4: st.number_input("CL % (bila Percent)", min_value=0.1, max_value=50.0, key="cl_percent", disabled=False)

# --- Filter simbol opsional ---
st.markdown("### 🧭 Filter Simbol (opsional)")
sym_col1, sym_col2 = st.columns([3, 1], gap="small")
with sym_col1:
    all_syms = _fetch_symbols()
    st.multiselect("Pilih 1 atau lebih simbol (opsional)", options=all_syms, key="filter_symbols")
with sym_col2:
    st.slider("Min RR", min_value=0.5, max_value=3.0, step=0.1, key="min_rr")

use_ml = st.toggle("Use ML (opsional)", key="use_ml")

st.divider()

# ================== Actions ==================
run_col1, run_col2, run_col3 = st.columns([1.2, 1, 2])
with run_col1:
    run_btn = st.button("▶️ Run Screening", type="primary", use_container_width=True)
with run_col2:
    if st.session_state.get("enable_backdate", False):
        st.checkbox("Backtest setelah Screening", key="bt_after", value=st.session_state.get("bt_after", True))

results_container = st.container()
backtest_container = st.container()
bt_view_container = st.container()

# ================== Helpers ==================
def _build_indicators_payload() -> Dict[str, Any]:
    """
    Payload baru (kompatibel backend): per group -> {"name": "...", "params": {...}}
    - Jika preset aktif & override: kembalikan {} (biar benar-benar pakai preset).
    - Jika user pilih "None", group tsb tidak dikirim.
    """
    if _preset_active():
        return {}
    out: Dict[str, Any] = {}
    sel = st.session_state.get("indicators_selected", {}) or {}
    for g, cfg in sel.items():
        name = cfg.get("name", "None")
        if not name or name == "None":
            continue
        params = dict(cfg.get("params", {}) or {})
        out[g] = {"name": name, "params": params}
    return out

def _build_tp_payload() -> Dict[str, Any]:
    return {"method": st.session_state["tp_method"], "percent": st.session_state["tp_percent"]}

def _build_cl_payload() -> Dict[str, Any]:
    return {"method": st.session_state["cl_method"], "percent": st.session_state["cl_percent"]}

def _current_date_str() -> str:
    if st.session_state.get("enable_backdate"):
        tgl = st.session_state.get("tanggal")
        if isinstance(tgl, date):
            return tgl.strftime("%Y-%m-%d")
        return _today_utc_str()
    return _today_utc_str()

def _compute_lookback(mode: str, interval: str) -> int:
    base = DEFAULT_LOOKBACK.get(interval, 350)
    adj = MODE_ADJUST.get(mode, 1.0)
    return int(base * adj)

# ========= FRONTEND re-rank (global) =========
def _to_float(x, default=float("-inf")):
    try:
        if x is None:
            return default
        v = float(x)
        if math.isnan(v):
            return default
        return v
    except Exception:
        return default

def _bool_first_true(x) -> int:
    return -1 if bool(x) else 0  # True duluan (sort ASC)

def _trend_long_first(trend_val: Optional[str]) -> int:
    s = (trend_val or "").strip().upper()
    return -1 if s in ("UP", "BULL", "LONG") else 0

def _finalize_sort_and_rank_frontend(signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Satukan semua hasil batch → sort deterministik → beri rank 1..N unik.
    Urutan:
      1) score (desc)
      2) rr_ratio (desc)
      3) volume_valid (True dulu)
      4) trend (UP/BULL/LONG dulu)
      5) symbol (asc)
    """
    if not signals:
        return signals

    def key_fn(s: Dict[str, Any]):
        score = _to_float(s.get("score"))
        rr = _to_float(s.get("rr_ratio") or s.get("rr"))
        vol_k = _bool_first_true(s.get("volume_valid"))
        tr_k = _trend_long_first(s.get("trend"))
        sym = str(s.get("symbol") or "")
        return (-score, -rr, vol_k, tr_k, sym)

    signals.sort(key=key_fn)
    for i, s in enumerate(signals, start=1):
        s["rank"] = i
    # top_pick opsional (3 teratas)
    for i, s in enumerate(signals):
        s["top_pick"] = (i < 3)
    return signals

# ===== Backtest rendering helpers =====
def _safe_get(d: Dict, key: str, default=None):
    return d[key] if isinstance(d, dict) and key in d else default

def _fmt_float(x, ndigits=2):
    try:
        if pd.isna(x):
            return ""
        return f"{float(x):.{ndigits}f}"
    except Exception:
        return x

def _normalize_distribution(dist: Any) -> pd.DataFrame:
    if dist is None:
        return pd.DataFrame()
    if isinstance(dist, list):
        df = pd.DataFrame(dist)
        if df.empty: return df
        if "outcome" not in df.columns:
            for c in df.columns:
                try:
                    if isinstance(df[c].iloc[0], str):
                        df = df.rename(columns={c: "outcome"})
                        break
                except Exception:
                    continue
        if "count" not in df.columns: df["count"] = 1
        if "rate" not in df.columns:
            total = df["count"].sum() if "count" in df.columns else len(df)
            df["rate"] = df["count"] / total if total else 0.0
        cols = [c for c in ["outcome", "count", "rate"] if c in df.columns]
        return df[cols]
    if isinstance(dist, dict):
        rows = [{"outcome": k, "count": v} for k, v in dist.items()]
        df = pd.DataFrame(rows)
        total = df["count"].sum() if not df.empty else 0
        df["rate"] = df["count"] / total if total else 0.0
        return df[["outcome", "count", "rate"]]
    return pd.DataFrame()

def _first_nonnull(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default

def _normalize_trades(trades: Any) -> pd.DataFrame:
    if trades is None:
        return pd.DataFrame()
    df = pd.DataFrame(trades)
    if df.empty:
        return df

    alias_map = [
        (["entry_time", "entry_dt", "entry_date"], "entry_time"),
        (["exit_time", "exit_dt", "exit_date"], "exit_time"),
        (["entry", "entry_price", "entry_px"], "entry"),
        (["exit", "exit_price", "exit_px"], "exit"),
        (["rr", "rr_ratio", "rr_real"], "rr"),
        (["hold_bars", "bars_held", "holdbar", "holding_bars"], "hold_bars"),
        (["rank"], "rank"),
        (["symbol", "code"], "symbol"),
        (["outcome"], "outcome"),
    ]
    for srcs, dst in alias_map:
        if dst not in df.columns:
            for s in srcs:
                if s in df.columns:
                    df[dst] = df[s]
                    break

    # Format angka
    for c in ("entry", "exit", "rr"):
        if c in df.columns:
            df[c] = df[c].apply(lambda v: _fmt_float(v, 2))

    # Format tanggal
    def _to_datestr(x):
        try:
            if pd.isna(x): return ""
            s = str(x)
            if "T" in s: return s.split("T")[0]
            if " " in s: return s.split(" ")[0]
            return s[:10]
        except Exception:
            return str(x)

    for c in ("entry_time", "exit_time"):
        if c in df.columns:
            df[c] = df[c].apply(_to_datestr)

    # Susun kolom
    display = pd.DataFrame()
    display["Rank"] = df["rank"] if "rank" in df.columns else "-"
    display["Symbol"] = df["symbol"] if "symbol" in df.columns else ""
    display["Entry Date"] = df["entry_time"] if "entry_time" in df.columns else ""
    display["Exit Date"] = df["exit_time"] if "exit_time" in df.columns else ""
    display["Entry"] = df["entry"] if "entry" in df.columns else ""
    display["Exit"] = df["exit"] if "exit" in df.columns else ""
    display["RR"] = df["rr"] if "rr" in df.columns else ""
    display["Outcome"] = df["outcome"] if "outcome" in df.columns else ""
    display["HoldBar"] = df["hold_bars"] if "hold_bars" in df.columns else ""

    return display

def _compute_summary_fallback(trades: Any, distribution: Any) -> Dict[str, Any]:
    df_t = pd.DataFrame(trades) if trades is not None else pd.DataFrame()
    df_d = _normalize_distribution(distribution)

    total_trades = int(len(df_t)) if not df_t.empty else (int(df_d["count"].sum()) if not df_d.empty else 0)
    counts = {"TP1": 0, "TP2": 0, "TIMEOUT": 0, "CL": 0}
    if not df_d.empty and {"outcome", "count"}.issubset(df_d.columns):
        for k in counts.keys():
            try:
                counts[k] = int(df_d.loc[df_d["outcome"].str.upper() == k, "count"].sum())
            except Exception:
                pass
    elif not df_t.empty and "outcome" in df_t.columns:
        for k in counts.keys():
            counts[k] = int((df_t["outcome"].astype(str).str.upper() == k).sum())

    wins = counts["TP1"] + counts["TP2"]
    winrate = (wins / total_trades) if total_trades > 0 else None

    rr_series = None
    for col in ("rr", "rr_ratio", "rr_real"):
        if col in df_t.columns:
            rr_series = pd.to_numeric(df_t[col], errors="coerce")
            break
    avg_rr = float(rr_series.mean()) if rr_series is not None and rr_series.notna().any() else None
    median_rr = float(rr_series.median()) if rr_series is not None and rr_series.notna().any() else None

    hold_series = None
    for col in ("hold_bars", "bars_held", "holdbar", "holding_bars"):
        if col in df_t.columns:
            hold_series = pd.to_numeric(df_t[col], errors="coerce")
            break
    avg_hold = float(hold_series.mean()) if hold_series is not None and hold_series.notna().any() else None

    return {
        "total_trades": total_trades,
        "winrate": winrate,
        "avg_rr": avg_rr,
        "median_rr": median_rr,
        "avg_hold_bars": avg_hold,
        "TP1": counts["TP1"],
        "TP2": counts["TP2"],
        "TIMEOUT": counts["TIMEOUT"],
        "CL": counts["CL"],
    }

def _render_kpi(col, title: str, value: Any):
    with col:
        st.markdown(f'<div class="kpi">{title}</div>', unsafe_allow_html=True)
        if isinstance(value, (int, float)) and title.lower().startswith("win"):
            st.markdown(f'<div class="kpi-val">{value*100:.0f}%</div>', unsafe_allow_html=True)
        elif value is None or value == "":
            st.markdown(f'<div class="kpi-val">-</div>', unsafe_allow_html=True)
        elif isinstance(value, (int, float)):
            st.markdown(f'<div class="kpi-val">{_fmt_float(value, 2)}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="kpi-val">{value}</div>', unsafe_allow_html=True)

def _render_backtest_summary(payload: Dict[str, Any], meta: Optional[Dict[str, Any]]) -> None:
    summary = _safe_get(payload, "summary", {}) or {}
    distribution = _safe_get(payload, "distribution", None)

    meta_payload = _safe_get(payload, "meta", {}) or {}
    version = meta_payload.get("version", None)
    ver_badge = f' <span class="runid">(resp {version})</span>' if version else ""

    mode = _first_nonnull(meta or {}, ["mode"], "-")
    interval = _first_nonnull(meta or {}, ["interval"], "-")
    periode = _first_nonnull(meta or {}, ["periode"], "-")
    symbols = _first_nonnull(meta or {}, ["symbols"], "-")

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f'<div class="h-title">Backtest Result<span class="runid"> — run_id: {st.session_state.get("run_id","-")}</span>{ver_badge}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="h-sub">Backtest Summary — mode: {mode} | interval: {interval} | periode: {periode} | Symbols: {symbols}</div>', unsafe_allow_html=True)

    trades_for_fb = _safe_get(payload, "trades", None) or _safe_get(payload, "items", None)
    fb = _compute_summary_fallback(trades_for_fb, distribution)
    merged = dict(fb)
    merged.update({k: v for k, v in summary.items() if v not in (None, "", [])})

    c1, c2, c3, c4, c5 = st.columns(5)
    _render_kpi(c1, "Total Trades", merged.get("total_trades"))
    _render_kpi(c2, "Win Rate", merged.get("winrate"))
    _render_kpi(c3, "Avg RR", merged.get("avg_rr"))
    _render_kpi(c4, "Median RR", merged.get("median_rr"))
    _render_kpi(c5, "Avg Hold (bars)", merged.get("avg_hold_bars"))

    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
    c6, c7, c8, c9 = st.columns(4)
    _render_kpi(c6, "TP1", merged.get("TP1"))
    _render_kpi(c7, "TP2", merged.get("TP2"))
    _render_kpi(c8, "TIMEOUT", merged.get("TIMEOUT"))
    _render_kpi(c9, "CL", merged.get("CL"))
    st.markdown('</div>', unsafe_allow_html=True)

def _render_trades_card(payload: Dict[str, Any]) -> None:
    trades = _safe_get(payload, "trades", None) or _safe_get(payload, "items", None)
    df = _normalize_trades(trades)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="h-title">Trade Details</div>', unsafe_allow_html=True)
    if df.empty:
        st.info("Tidak ada data trade.")
        st.markdown('</div>', unsafe_allow_html=True)
        return
    st.dataframe(df, use_container_width=True, hide_index=True, key=f"bt_{st.session_state.get('run_id','_')}")
    st.markdown('</div>', unsafe_allow_html=True)

def _extract_bt_payload(resp: Any) -> Dict[str, Any]:
    if not isinstance(resp, dict):
        return {}
    if any(k in resp for k in ("summary", "distribution", "trades", "items", "meta")):
        return resp
    d1 = resp.get("data")
    if isinstance(d1, dict):
        if any(k in d1 for k in ("summary", "distribution", "trades", "items", "meta")):
            return d1
        d2 = d1.get("data")
        if isinstance(d2, dict) and any(k in d2 for k in ("summary", "distribution", "trades", "items", "meta")):
            return d2
    if "backtest" in resp:
        return {"trades": resp.get("backtest", [])}
    return resp

# ================== Trigger Run Logic ==================
def _do_screening():
    indicators_payload = _build_indicators_payload()
    tp_payload = _build_tp_payload()
    cl_payload = _build_cl_payload()
    date_str = _current_date_str()

    mode = st.session_state.get("mode", "intraday")
    interval = st.session_state.get("interval", "1h")
    lookback_bars = _compute_lookback(mode, interval)

    symbols = st.session_state.get("filter_symbols") or _fetch_symbols()
    selected_preset = st.session_state.get("selected_preset_name") or "(Tanpa preset)"
    preset_arg = None if selected_preset == "(Tanpa preset)" else selected_preset
    use_preset_flag = _preset_active()

    with st.spinner("Menjalankan screening..."):
        results = {"signals": []}
        if symbols:
            # batch size bisa di-tuning via ENV
            batch_size = int(os.getenv("SCREEN_BATCH_SIZE", "30"))
            total = len(symbols)
            prog = st.progress(0.0, text=f"Screening 0/{total} simbol...")
            done = 0
            all_signals: List[Dict[str, Any]] = []
            for chunk in _chunks(symbols, batch_size):
                try:
                    resp = api_screen_run(
                        mode=mode,
                        interval=interval,
                        date=date_str,
                        indicators=indicators_payload,
                        tp=tp_payload,
                        cl=cl_payload,
                        min_rr=st.session_state.get("min_rr", 1.0),
                        use_ml=st.session_state.get("use_ml", True),
                        symbols=chunk,
                        lookback_bars=lookback_bars,   # tidak dikirim ke backend oleh wrapper
                        preset_name=preset_arg,        # preset opsional
                        use_preset=use_preset_flag,    # <- enforce preset override
                    )
                    all_signals.extend(resp.get("signals", []))
                except Exception as e:
                    st.warning(f"Gagal screening batch {chunk[:2]}... ({e})")
                done += len(chunk)
                # Update progress tidak terlalu sering agar ringan
                prog.progress(min(1.0, done / total), text=f"Screening {done}/{total} simbol...")
            prog.empty()

            # Re-rank global setelah semua batch selesai
            results["signals"] = _finalize_sort_and_rank_frontend(all_signals)
        else:
            try:
                resp = api_screen_run(
                    mode=mode,
                    interval=interval,
                    date=date_str,
                    indicators=indicators_payload,
                    tp=tp_payload,
                    cl=cl_payload,
                    min_rr=st.session_state.get("min_rr", 1.0),
                    use_ml=st.session_state.get("use_ml", True),
                    symbols=None,
                    lookback_bars=lookback_bars,
                    preset_name=preset_arg,
                    use_preset=use_preset_flag,
                )
                results["signals"] = _finalize_sort_and_rank_frontend(resp.get("signals", []))
            except Exception as e:
                st.error(f"Gagal screening: {e}")
                results = {"signals": []}

        st.session_state["last_screening"] = results
        st.session_state["last_screening_run_id"] = st.session_state.get("run_id")
        st.session_state["screening_run_finished"] = True

# Tombol Run → kosongkan UI, reset state, set run_id baru, rerun
if run_btn:
    results_container.empty()
    backtest_container.empty()
    bt_view_container.empty()
    _reset_for_new_run()
    st.rerun()

# Jika sedang pending_run (post-rerun), jalankan screening sekarang
if st.session_state.get("pending_run"):
    st.session_state["screening_run_started"] = True
    st.session_state["pending_run"] = False
    _do_screening()

# ================== Render Hasil ==================
with results_container:
    data = st.session_state.get("last_screening")
    valid_run = st.session_state.get("last_screening_run_id") == st.session_state.get("run_id")
    if data and data.get("signals") and valid_run:
        chosen = st.session_state.get("selected_preset_name", "(Tanpa preset)")
        use_preset_flag = "ON" if _preset_active() else "OFF"
        st.caption(f"Active run: {st.session_state.get('run_id','-')} • Preset: **{chosen}** • Override: **{use_preset_flag}**")
        df = pd.DataFrame(data["signals"])
        if "rank" in df.columns:
            df = df.sort_values("rank")

        def _rank_icon(x):
            try:
                r = int(x)
                return "🥇" if r == 1 else ("🥈" if r == 2 else ("🥉" if r == 3 else str(r)))
            except Exception:
                return str(x)
        if "rank" in df.columns:
            df["rank"] = df["rank"].apply(_rank_icon)

        st.markdown("#### 📋 Hasil Screening")
        cols = ["rank","symbol","mode","interval","signal_date","entry","tp1","tp2","cl","rr_ratio","score","trend","volume_valid","using_preset","reason"]
        cols = [c for c in cols if c in df.columns]
        st.dataframe(df[cols], use_container_width=True, hide_index=True, key=f"signals_{st.session_state.get('run_id','_')}")
    elif st.session_state.get("screening_run_started") and not st.session_state.get("screening_run_finished"):
        st.info("Menunggu hasil screening...")
    elif st.session_state.get("screening_run_finished") and (not st.session_state.get("last_screening") or not st.session_state["last_screening"].get("signals") or not valid_run):
        st.warning("Tidak ada sinyal yang lolos filter pada run ini.")

# ================== Backtest setelah screening ==================
with backtest_container:
    data = st.session_state.get("last_screening")
    valid_run = st.session_state.get("last_screening_run_id") == st.session_state.get("run_id")
    if data and data.get("signals") and valid_run and st.session_state.get("enable_backdate") and st.session_state.get("bt_after", True):
        st.markdown("### 🧪 Backtest")
        bt_btn = st.button("▶️ Jalankan Backtest untuk Hasil Screening Ini", type="primary")
        if bt_btn:
            date_str = _current_date_str()
            try:
                df_sig = pd.DataFrame(data["signals"]).sort_values("rank")
                syms_bt = df_sig["symbol"].dropna().astype(str).unique().tolist()

                st.session_state["bt_meta"] = {
                    "mode": st.session_state.get("mode", "intraday"),
                    "interval": st.session_state.get("interval", "1h"),
                    "periode": f"{date_str} s/d {date_str}",
                    "symbols": len(syms_bt),
                }

                with st.spinner(f"Menjalankan backtest untuk {len(syms_bt)} simbol..."):
                    resp = api_screen_backtest(
                        mode=st.session_state.get("mode", "intraday"),
                        interval=st.session_state.get("interval", "1h"),
                        start=date_str,
                        end=date_str,
                        indicators=_build_indicators_payload(),
                        tp=_build_tp_payload(),
                        cl=_build_cl_payload(),
                        min_rr=st.session_state.get("min_rr", 1.0),
                        use_ml=st.session_state.get("use_ml", True),
                        symbols=syms_bt or None,
                        # preset juga diteruskan agar konsisten hasilnya
                        preset_name=(None if (st.session_state.get("selected_preset_name") == "(Tanpa preset)")
                                     else st.session_state.get("selected_preset_name")),
                        use_preset=_preset_active(),
                    )

                st.session_state["last_backtest"] = resp
                st.session_state["last_backtest_run_id"] = st.session_state.get("run_id")
                st.success("Backtest selesai.")
            except Exception as e:
                st.error(f"Gagal panggil API backtest: {e}")

# ================== Tampilan Backtest ==================
with bt_view_container:
    bt_raw = st.session_state.get("last_backtest")
    valid_bt = st.session_state.get("last_backtest_run_id") == st.session_state.get("run_id")
    if bt_raw and valid_bt:
        payload = _extract_bt_payload(bt_raw)
        meta = st.session_state.get("bt_meta") or {}
        _render_backtest_summary(payload, meta)
        _render_trades_card(payload)
