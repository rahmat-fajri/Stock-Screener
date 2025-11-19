# ============================================================
# Analisa Saham
# ============================================================
import os
import pandas as pd
import streamlit as st
from datetime import date

import sys, os
from pathlib import Path

HERE = Path(__file__).resolve()
FRONTEND = HERE.parents[1]          # .../frontend
if str(FRONTEND) not in sys.path:
    sys.path.append(str(FRONTEND))
from components.nav import render_sidebar
render_sidebar(active="Analisa Saham")

st.set_page_config(page_title="Analisa Saham", page_icon="🧭", layout="wide")
st.title("🧭 Analisa Saham")

# Row 1: Mode (mode-first, interval diturunkan otomatis)
try:
    mode = st.segmented_control("Mode", ["swing", "intraday", "scalping"], default="swing")
except Exception:
    mode = st.radio("Mode", ["swing", "intraday", "scalping"], horizontal=True, index=0)

MODE_DEFAULT_INTERVAL = {"swing": "1d", "intraday": "1h", "scalping": "5m"}
interval = MODE_DEFAULT_INTERVAL.get(mode, "1d")

# Loader symbols dari Excel
@st.cache_data(show_spinner=False)
def load_symbols() -> pd.DataFrame:
    paths = [
        "/mnt/data/Stock List_20250802.xlsx",
        os.path.join("data", "Stock List_20250802.xlsx"),
        os.path.join("..", "data", "Stock List_20250802.xlsx"),
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                df = pd.read_excel(p)
                col = None
                for c in df.columns:
                    if str(c).strip().lower() in ("code", "symbol", "ticker"):
                        col = c; break
                if col is None: col = df.columns[0]
                df = df.rename(columns={col: "symbol"})
                df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
                return df[["symbol"]].dropna().drop_duplicates().reset_index(drop=True)
            except Exception as e:
                st.warning(f"Gagal membaca Excel di {p}: {e}")
    return pd.DataFrame({"symbol": []})

# Row 2: Pilih Saham
sym_df = load_symbols()
symbol = st.selectbox("Pilih Saham", sym_df["symbol"].tolist() if not sym_df.empty else [])

# Row 3: Display chart settings
cs1, cs2, cs3 = st.columns([1,1,1])
with cs1: show_bb = st.checkbox("Bollinger Bands", value=True)
with cs2: show_reg = st.checkbox("Regression Channel (+R²)", value=True)
with cs3: show_avwap = st.checkbox("Anchored VWAP", value=True)

cs4, cs5 = st.columns([1,1])
with cs4:
    anchor_mode = st.selectbox("Anchor", ["month_start", "swing_low", "manual"], index=0)
with cs5:
    if anchor_mode == "manual":
        anchor_date = st.date_input("Tanggal Anchor", value=date(date.today().year, date.today().month, 1))
    else:
        anchor_date = None

st.markdown("---")

# Row 4: Analisis Result (cards)
colA, colB, colC, colD = st.columns(4)
with colA: st.metric("Trend", "Uptrend")
with colB: st.metric("ADX", "Valid")
with colC: st.metric("Volume Valid", "Ya")
with colD: st.metric("R² Channel", "0.78")

st.markdown("---")

# Row 5: Chart (placeholder)
st.subheader("📉 Chart")
st.info("Chart placeholder – akan digambar candlestick + overlay sesuai pilihan (BB / RegChannel / AVWAP).")
