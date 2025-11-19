# frontend/components/nav.py
import streamlit as st
def render_sidebar(active: str = ""):
    """Reusable sidebar menu (panggil di setiap page)."""
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/combo-chart.png", width=48)
        st.markdown("<h3 style='margin:0 0 .5rem 0'>📊 Stock Screener</h3>", unsafe_allow_html=True)
        # gunakan st.page_link agar auto-highlight
        st.page_link("pages/0_Home.py", label="📊 Dashboard (Home)")
        st.page_link("pages/1_Screener.py", label="Screener", icon="🔎")
        st.page_link("pages/2_Analisa_Saham.py", label="Analisa Saham", icon="🧭")
        st.page_link("pages/3_Analisa_Indikator.py", label="Analisa Indikator", icon="🧪")
        st.page_link("pages/4_Data_Learning.py", label="📚 Data & Learning")
        st.divider()
        st.caption("Tip: aktifkan Backdate untuk backtest & self-learning.")

