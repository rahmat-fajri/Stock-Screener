# ============================================================
# File: frontend/charts/plot_helpers.py
# ============================================================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# NOTE: Semua fungsi disiapkan untuk menerima df_price standar (date, open, high, low, close, volume)

def _ensure_df(df: pd.DataFrame | None):
    if df is None or (hasattr(df, 'empty') and df.empty):
        st.info("Data harga belum tersedia. Nantinya akan ditarik dari DB.")
        return None
    needed = {"date", "open", "high", "low", "close"}
    cols = set([c.lower() for c in df.columns]) if isinstance(df, pd.DataFrame) else set()
    if not needed.issubset(cols):
        st.warning("Kolom harga minimal (date, open, high, low, close) belum lengkap.")
        return None
    return df


def price_chart_with_layers(symbol: str, df_price: pd.DataFrame | None, show_bb: bool, show_reg: bool, show_avwap: bool):
    df = _ensure_df(df_price)
    fig = go.Figure()
    if df is not None:
        fig.add_trace(go.Candlestick(
            x=df["date"], open=df["open"], high=df["high"], low=df["low"], close=df["close"],
            name=symbol
        ))
        if show_bb:
            m = df["close"].rolling(20).mean()
            s = df["close"].rolling(20).std(ddof=0)
            fig.add_trace(go.Scatter(x=df["date"], y=m, name="BB mid", mode="lines"))
            fig.add_trace(go.Scatter(x=df["date"], y=m + 2*s, name="BB upper", mode="lines"))
            fig.add_trace(go.Scatter(x=df["date"], y=m - 2*s, name="BB lower", mode="lines"))
        if show_reg:
            N = min(100, len(df))
            if N >= 20:
                idx = np.arange(N)
                y = df["close"].tail(N).values
                a, b = np.polyfit(idx, y, 1)
                y_hat = a*idx + b
                resid = y - y_hat
                std = resid.std(ddof=0)
                x = df["date"].tail(N)
                fig.add_trace(go.Scatter(x=x, y=y_hat, name="Reg mid", mode="lines"))
                fig.add_trace(go.Scatter(x=x, y=y_hat + 2*std, name="Reg upper", mode="lines"))
                fig.add_trace(go.Scatter(x=x, y=y_hat - 2*std, name="Reg lower", mode="lines"))
        if show_avwap and "volume" in [c.lower() for c in df.columns]:
            typical = (df["high"] + df["low"] + df["close"]) / 3
            vol = df["volume"].replace(0, np.nan).astype(float)
            mask = vol.notna()
            if mask.any():
                cum_pv = (typical[mask] * vol[mask]).cumsum()
                cum_v = vol[mask].cumsum()
                avwap = pd.Series(index=df.index, dtype=float)
                avwap.loc[mask] = (cum_pv / cum_v).values
                fig.add_trace(go.Scatter(x=df["date"], y=avwap, name="Anchored VWAP (simple)", mode="lines"))
    else:
        fig.update_layout(annotations=[dict(text=f"{symbol}: menunggu data harga", x=0.5, y=0.5, showarrow=False)])

    fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)


def make_full_analysis_chart(symbol: str, df_price: pd.DataFrame | None, interval: str,
                             show_bb: bool, show_reg: bool, show_avwap: bool,
                             anchor_mode: str, anchor_date=None):
    # Saat backend siap, anchor_mode & anchor_date akan mempengaruhi AVWAP yang sebenarnya.
    price_chart_with_layers(symbol, df_price, show_bb, show_reg, show_avwap)