# backend/fetcher/resample.py
from __future__ import annotations

import pandas as pd

# Mapping interval turunan → rule resample (pakai huruf kecil: 'h' & 'min')
_INTERVAL_RULE = {
    "4h": "4h",      # dari sumber 1h
    "10m": "10min",  # dari sumber 5m
}

def is_derived_interval(interval: str) -> bool:
    return interval in _INTERVAL_RULE

def derive_source_interval(target_interval: str) -> str:
    """
    Tentukan interval sumber untuk resample.
    4h ← 1h, 10m ← 5m
    """
    if target_interval == "4h":
        return "1h"
    if target_interval == "10m":
        return "5m"
    raise ValueError(f"Unsupported derived interval: {target_interval}")

def _ohlcv_agg() -> dict[str, str]:
    return {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }

def resample_ohlcv_to(df: pd.DataFrame, target_interval: str) -> pd.DataFrame:
    """
    Resample OHLCV dari interval sumber ke interval target turunan.
    - Pastikan index DatetimeIndex, terurut
    - label/closed = "right" agar bar mewakili penutupan jendela
    - Drop bar kosong total (OHLC NaN semua)
    """
    if df is None or df.empty:
        out = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        out.index.name = "ts"
        return out

    rule = _INTERVAL_RULE.get(target_interval)
    if not rule:
        raise ValueError(f"Unsupported derived interval: {target_interval}")

    x = df.copy()
    if not isinstance(x.index, pd.DatetimeIndex):
        x.index = pd.to_datetime(x.index, errors="coerce")
    x = x[~x.index.isna()].sort_index()

    r = x.resample(rule, label="right", closed="right").agg(_ohlcv_agg())
    r = r.dropna(subset=["open","high","low","close"], how="all")
    r.index.name = "ts"
    return r
