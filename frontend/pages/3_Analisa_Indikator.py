# ============================================================
# Analisa Indikator (rekonstruksi setup pihak lain)
# ============================================================
import streamlit as st
import pandas as pd

import sys, os
from pathlib import Path

HERE = Path(__file__).resolve()
FRONTEND = HERE.parents[1]          # .../frontend
if str(FRONTEND) not in sys.path:
    sys.path.append(str(FRONTEND))
from components.nav import render_sidebar
render_sidebar(active="Analisa Indikator")

st.set_page_config(page_title="Analisa Indikator", page_icon="🧪", layout="wide")

st.title("🧪 Analisa Indikator (Rekonstruksi)")

st.markdown(
    """
    **Tujuan:** membantu merekonstruksi kombinasi indikator yang dipakai pihak lain.
    Tidak ada pemilihan indikator manual di sini — fokus pada *catatan, asumsi, dan eksperimen preset* per **mode**.
    """
)

# === Load Stock List (selalu dari Excel) ===
@st.cache_data(show_spinner=False)
def load_stock_list():
    excel_paths = [
        "/mnt/data/Stock List_20250802.xlsx",
        os.path.join("data", "Stock List_20250802.xlsx"),
        os.path.join("..", "data", "Stock List_20250802.xlsx"),
    ]
    df = None
    for path in excel_paths:
        if os.path.exists(path):
            try:
                df = pd.read_excel(path)
                break
            except Exception:
                continue
    if df is None:
        return pd.DataFrame({"symbol": []})
    # normalisasi kolom
    col = None
    for c in df.columns:
        if str(c).strip().lower() in ("code", "symbol", "ticker"):
            col = c; break
    if col is None: col = df.columns[0]
    df = df.rename(columns={col: "symbol"})
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    return df[["symbol"]].dropna().drop_duplicates().reset_index(drop=True)

symbols_df = load_stock_list()

# Mode & (opsional) saham
try:
    mode = st.segmented_control("Mode", ["swing", "intraday", "scalping"], default="swing")
except Exception:
    mode = st.radio("Mode", ["swing", "intraday", "scalping"], horizontal=True, index=0)

saham = st.selectbox("Pilih Saham (opsional)", options=symbols_df["symbol"].tolist() if not symbols_df.empty else [])

st.markdown("---")

# Preset & catatan
c1, c2 = st.columns([1,1])
with c1:
    preset_name = st.text_input("Nama Preset/Asumsi", value=f"rebuild_{mode}")
    source_hint = st.text_input("Sumber Insight (link/catatan)")
with c2:
    hypothesis = st.text_area(
        "Hipotesis Kombinasi Indikator",
        value="Trend: EMA20>EMA50; Strength: ADX>20; Momentum: MACD up; Volume: Spike>1.5×MA; Channel: Reg mid breakout",
        height=88
    )

st.markdown("### Eksperimen & Hasil Uji (ringkas)")
ca, cb, cc = st.columns([1,1,1])
with ca:
    st.write("• Win-rate (estimasi): **—**")
    st.write("• Avg RR: **—**")
with cb:
    st.write("• Avg Time to TP: **—**")
    st.write("• Fail Cases: **—**")
with cc:
    st.write("• Catatan tambahan:")
    st.text_area("Notes", value="—", height=88)

st.divider()
st.markdown("**Aksi Cepat**")
cx, cy = st.columns([1,1])
with cx:
    st.button("Simpan Preset (UI)")
with cy:
    st.button("Gunakan Preset di Screener")

st.caption("Preset akan disambungkan ke backend/DB agar bisa dipakai ulang di Screener.")
