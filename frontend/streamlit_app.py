# frontend/streamlit_app.py
import os
import sys
import streamlit as st
from pathlib import Path

# ====== Optional: Absolute path helper (konsisten) ======
FRONTEND_DIR = Path(__file__).resolve().parent          # .../screenerApp/frontend
PROJECT_ROOT = FRONTEND_DIR.parent                      # .../screenerApp
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ====== Page config ======
st.set_page_config(
    page_title="Stock Screener – Streamlit",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===== Custom Styles (ringan) =====
st.markdown(
    """
    <style>
    .card{background:#0b1220;border:1px solid #1f2937;border-radius:12px;padding:1rem}
    .muted{color:#94a3b8}
    </style>
    """,
    unsafe_allow_html=True,
)

# ===== Sidebar (native menu, auto-highlight) =====
try:
    from frontend.components.nav import render_sidebar  # type: ignore
    render_sidebar(active="Home")
except Exception:
    with st.sidebar:
        st.markdown("### Navigation")
        st.page_link("frontend/streamlit_app.py", label="🏠 Home")
        st.page_link("pages/0_Home.py", label="📊 Dashboard (Home)")
        st.page_link("pages/1_Screener.py", label="🔎 Screener")
        st.page_link("pages/2_Analisa_Saham.py", label="📊 Analisa Saham")
        st.page_link("pages/3_Analisa_Indikator.py", label="🧮 Analisa Indikator")
        st.page_link("pages/4_Data_Learning.py", label="📚 Data & Learning")

# ===== Redirect ke 0_Home.py (prefer) =====
HOME_PAGE_PATH = "pages/0_Home.py"
home_abs = FRONTEND_DIR / "pages" / "0_Home.py"

def _try_switch_to_home() -> bool:
    # Pastikan file memang ada supaya tidak melempar PageNotFound
    if not home_abs.exists():
        return False
    try:
        # Streamlit >= 1.32
        st.switch_page(HOME_PAGE_PATH)
        return True
    except Exception:
        return False

if _try_switch_to_home():
    st.stop()

# ===== Fallback (jika switch_page tidak tersedia/bermasalah) =====
st.title("📈 Stock Screener – Streamlit UI")

if not home_abs.exists():
    st.error(
        "File **pages/0_Home.py** tidak ditemukan.\n\n"
        "Pastikan file berada di: `frontend/pages/0_Home.py` dan nama filenya tepat."
    )
else:
    st.info(
        "Auto-redirect ke **Dashboard (0_Home.py)** tidak tersedia di versi Streamlit ini. "
        "Klik tombol di bawah untuk membuka halaman Dashboard."
    )
    col1, col2 = st.columns([1, 3])
    with col1:
        st.page_link(HOME_PAGE_PATH, label="➡️ Buka Dashboard (0_Home.py)")
    with col2:
        st.caption(
            "Tip: Jalankan dari root project:\n"
            "`streamlit run frontend/streamlit_app.py`"
        )

st.markdown("---")
st.success("Frontend siap. Gunakan menu di sidebar untuk navigasi.")
