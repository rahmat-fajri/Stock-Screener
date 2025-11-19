# backend/screener/analyzer.py
from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

# Konsistenkan sumber data & SoT indikator
import backend.screener.engine as ENG
from backend.screener.indicators import build_features, DEFAULT_CFG

# ======================================================================================
# Utils kecil
# ======================================================================================

def _nanmean(x: pd.Series | np.ndarray) -> float:
    try:
        arr = np.asarray(x, dtype=float)
        if arr.size == 0:
            return float("nan")
        return float(np.nanmean(arr))
    except Exception:
        return float("nan")

def _safe_percentile(x: pd.Series | np.ndarray, q: float, default: float = float("nan")) -> float:
    try:
        arr = np.asarray(x, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            return default
        q = max(0.0, min(1.0, float(q)))
        return float(np.quantile(arr, q))
    except Exception:
        return default

def _slope(x: pd.Series, lookback: int) -> float:
    if x is None or lookback <= 1 or len(x) < lookback:
        return 0.0
    y = x.iloc[-lookback:].to_numpy(dtype=float)
    X = np.arange(y.size, dtype=float)
    X = np.c_[np.ones_like(X), X]  # [1, t]
    try:
        beta, _ = np.linalg.lstsq(X, y, rcond=None)[:2]
        return float(beta[1])
    except Exception:
        return 0.0

def _corr(a: pd.Series, b: pd.Series, min_samples: int = 20) -> float:
    if a is None or b is None:
        return float("nan")
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    m = min(a.dropna().size, b.dropna().size)
    if m < max(5, int(min_samples)):
        return float("nan")
    try:
        return float(np.corrcoef(a[-m:], b[-m:])[0, 1])
    except Exception:
        return float("nan")

# ======================================================================================
# Mode defaults (preset indikator per gaya trading)
# ======================================================================================

def mode_defaults(mode: str) -> List[str]:
    """
    Kembalikan daftar indikator default per mode.
    Catatan: nama indikator mengikuti spesifikasi yang diminta.
    """
    m = str(mode or "").strip().lower()
    if m == "intraday":
        return ["EMA", "StochRSI", "ADX", "VWAP"]
    if m in ("scalp", "scalping"):
        return ["EMA", "StochRSI", "KC", "VolumeSpike"]
    # default: swing
    return ["EMA", "RSI", "ADX", "ATR"]

# ======================================================================================
# Lightweight primitives (untuk suggestion priors)
# ======================================================================================

def _ema_np(x: np.ndarray, length: int) -> np.ndarray:
    length = max(1, int(length))
    alpha = 2.0 / (length + 1.0)
    out = np.empty_like(x, dtype=np.float64)
    if x.size == 0:
        return np.array([], dtype=np.float64)
    out[0] = x[0]
    for i in range(1, x.size):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out

def _rsi_wilder_np(close: np.ndarray, length: int = 14) -> np.ndarray:
    length = max(1, int(length))
    if len(close) == 0:
        return np.array([], dtype=np.float64)
    delta = np.diff(close, prepend=close[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = np.empty_like(close, dtype=np.float64)
    avg_loss = np.empty_like(close, dtype=np.float64)
    avg_gain[0] = gain[0]
    avg_loss[0] = loss[0]
    for i in range(1, len(close)):
        avg_gain[i] = (avg_gain[i - 1] * (length - 1) + gain[i]) / length
        avg_loss[i] = (avg_loss[i - 1] * (length - 1) + loss[i]) / length
    rs = np.where(avg_loss == 0, np.inf, avg_gain / avg_loss)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return np.nan_to_num(rsi, nan=50.0, posinf=100.0, neginf=0.0)

def _true_range_np(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    a = h - l
    b = np.abs(h - prev_c)
    c2 = np.abs(l - prev_c)
    return np.maximum(np.maximum(a, b), c2)

def _atr_wilder_np(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int = 14) -> np.ndarray:
    tr = _true_range_np(h, l, c)
    out = np.empty_like(tr, dtype=np.float64)
    out[0] = tr[0]
    length = max(1, int(length))
    for i in range(1, tr.size):
        out[i] = (out[i - 1] * (length - 1) + tr[i]) / length
    return out

def _adx_np(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int = 14) -> np.ndarray:
    length = max(1, int(length))
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = _true_range_np(h, l, c)
    atr = _atr_wilder_np(h, l, c, length)
    plus_di = 100.0 * _ema_np(plus_dm, length) / np.where(atr == 0, np.nan, atr)
    minus_di = 100.0 * _ema_np(minus_dm, length) / np.where(atr == 0, np.nan, atr)
    dx = 100.0 * np.abs(plus_di - minus_di) / np.where((plus_di + minus_di) == 0, np.nan, plus_di + minus_di)
    out = _ema_np(np.nan_to_num(dx, nan=0.0), length)
    return np.nan_to_num(out, nan=0.0)

# ======================================================================================
# Priors (learned) — pickers, tetap dipakai untuk saran parameter
# ======================================================================================

def _pick_ema_fast_slow(close: pd.Series) -> Tuple[int, int]:
    if close is None or close.dropna().size < 40:
        return 20, 50
    fast_grid = [8, 10, 12, 14, 16, 20, 21, 26]
    slow_grid = [34, 40, 50, 55, 89, 100, 144, 200]

    ema_fast_map: Dict[int, pd.Series] = {}
    c = pd.to_numeric(close, errors="coerce")
    for f in fast_grid:
        ema_fast_map[f] = c.ewm(span=f, adjust=False).mean()

    best_f, best_s, best_score = 20, 50, -1e9
    for f in fast_grid:
        ef = ema_fast_map[f]
        corrf = _corr(c, ef, min_samples=20)
        for s in slow_grid:
            if f >= s:
                continue
            ratio = s / max(1, f)
            score = (0.85 * (corrf if not math.isnan(corrf) else 0.0)) + (0.15 * min(3.0, ratio))
            if score > best_score:
                best_f, best_s, best_score = f, s, score
    return int(best_f), int(best_s)

def _pick_rsi_window(close: pd.Series, length: int = 14) -> Tuple[float, float]:
    c = pd.to_numeric(close, errors="coerce")
    if c.dropna().size < 30:
        return 40.0, 70.0
    rsi = pd.Series(_rsi_wilder_np(c.to_numpy(np.float64, copy=False), length))
    lo = _safe_percentile(rsi, 0.4, 40.0)
    hi = _safe_percentile(rsi, 0.6, 70.0)
    if hi - lo < 8:
        mid = (lo + hi) / 2
        lo = max(30.0, mid - 10)
        hi = min(80.0, mid + 10)
    return float(lo), float(hi)

def _pick_adx_threshold(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> Tuple[int, float]:
    h = pd.to_numeric(high, errors="coerce")
    l = pd.to_numeric(low, errors="coerce")
    c = pd.to_numeric(close, errors="coerce")
    if min(h.dropna().size, l.dropna().size, c.dropna().size) < 40:
        return 14, 18.0
    adx = pd.Series(_adx_np(h.to_numpy(np.float64, copy=False), l.to_numpy(np.float64, copy=False),
                            c.to_numpy(np.float64, copy=False), length))
    med = float(np.nanmedian(adx))
    thr = max(12.0, min(35.0, med + 3.0))
    return int(length), float(thr)

def _pick_bb(close: pd.Series) -> Tuple[int, float]:
    return 20, 2.0

def _pick_atr_len(close: pd.Series) -> int:
    return 14

# ======================================================================================
# Profil dari DataFrame (DINAMIS — mengikuti DEFAULT_CFG / payload UI)
# ======================================================================================

def _select_cfg_map(indicators: Optional[List[str]] | Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    - Jika `indicators` berupa dict nama→param → pakai apa adanya.
    - Jika `indicators` berupa list nama → ambil param default dari DEFAULT_CFG untuk nama tsb (yang ada di katalog).
    - Jika None/{} → pakai DEFAULT_CFG penuh (SoT).
    """
    if isinstance(indicators, dict) and indicators:
        # pass-through map dari UI/preset
        return {str(k): (dict(v) if isinstance(v, dict) else {}) for k, v in indicators.items()}
    if isinstance(indicators, list) and indicators:
        out: Dict[str, Dict[str, Any]] = {}
        for n in indicators:
            key = str(n).strip()
            if key in DEFAULT_CFG:
                out[key] = dict(DEFAULT_CFG[key])
        if out:
            return out
    # fallback: SoT
    return dict(DEFAULT_CFG)

def _profile_from_df(symbol: str, interval: str, df: pd.DataFrame,
                     indicators: List[str] | Dict[str, Any] | None,
                     lookback_bars: int = 300) -> Dict[str, Any] | None:
    if df is None or df.empty:
        return None
    if lookback_bars and len(df) > lookback_bars:
        df = df.tail(int(lookback_bars))

    # Build config map secara DINAMIS (sinkron engine)
    cfg_map: Dict[str, Dict[str, Any]] = _select_cfg_map(indicators)

    # Hitung fitur sesuai map aktual
    feat = build_features(df, cfg_map)
    if not isinstance(feat, pd.DataFrame) or feat.empty:
        # fallback aman: tetap kembalikan skeleton + suggested dari priors
        c = pd.to_numeric(df.get("close", pd.Series(dtype=float)), errors="coerce")
        ema_f, ema_s = _pick_ema_fast_slow(c)
        rsi_lo, rsi_hi = _pick_rsi_window(c, length=int(cfg_map.get("RSI", {}).get("length", 14)))
        adx_len, adx_thr = _pick_adx_threshold(df.get("high", c), df.get("low", c), df.get("close", c),
                                               length=int(cfg_map.get("ADX", {}).get("length", 14)))
        atr_len = _pick_atr_len(c)
        bb_len, bb_std = _pick_bb(c)

        suggested: Dict[str, Any] = {}
        # Hanya sarankan untuk indikator yang memang ada di cfg_map/DEFAULT_CFG
        if "EMA" in cfg_map:
            suggested["EMA"] = {"fast": int(ema_f), "slow": int(ema_s)}
        if "RSI" in cfg_map:
            suggested["RSI"] = {
                "length": int(cfg_map.get("RSI", {}).get("length", 14)),
                "window_low": float(rsi_lo),
                "window_high": float(rsi_hi),
            }
        if "ADX" in cfg_map:
            suggested["ADX"] = {"length": int(adx_len), "threshold": float(adx_thr)}
        if "ATR" in cfg_map:
            suggested["ATR"] = {"length": int(atr_len)}
        if "BB" in cfg_map:
            suggested["BB"] = {"length": int(bb_len), "std": float(bb_std)}

        return {
            "symbol": symbol,
            "interval": interval,
            "n": int(len(df)),
            "metrics": {},
            "suggested": suggested,
        }

    # Metrics ringan (hanya untuk kolom yang tersedia)
    metrics: Dict[str, Any] = {}
    c = pd.to_numeric(df["close"], errors="coerce")
    if "ema_fast" in feat.columns:
        metrics["ema_fast_slope"] = _slope(pd.Series(feat["ema_fast"]), 20)
    if "ema_slow" in feat.columns:
        metrics["ema_slow_slope"] = _slope(pd.Series(feat["ema_slow"]), 20)
    if "rsi" in feat.columns:
        rsi = pd.Series(feat["rsi"])
        metrics["rsi_p50"] = _safe_percentile(rsi, 0.5)
        metrics["rsi_iqr"] = _safe_percentile(rsi, 0.75) - _safe_percentile(rsi, 0.25)
    if "adx" in feat.columns:
        adx = pd.Series(feat["adx"])
        metrics["adx_p50"] = _safe_percentile(adx, 0.5)
    if "atr" in feat.columns and "close" in df.columns:
        atr_pct = (pd.Series(feat["atr"]) / pd.Series(df["close"]).abs()) * 100.0
        metrics["atr_pct_p50"] = _nanmean(atr_pct)

    # Suggestions menggunakan priors, tetapi hanya untuk indikator yang ada di cfg_map
    suggested: Dict[str, Any] = {}
    if "EMA" in cfg_map:
        ema_f, ema_s = _pick_ema_fast_slow(c)
        suggested["EMA"] = {"fast": int(ema_f), "slow": int(ema_s)}
    if "RSI" in cfg_map:
        base_len = int(cfg_map.get("RSI", {}).get("length", 14))
        rsi_lo, rsi_hi = _pick_rsi_window(c, length=base_len)
        suggested["RSI"] = {"length": base_len, "window_low": float(rsi_lo), "window_high": float(rsi_hi)}
    if "ADX" in cfg_map:
        base_len = int(cfg_map.get("ADX", {}).get("length", 14))
        adx_len, adx_thr = _pick_adx_threshold(df.get("high", c), df.get("low", c), df.get("close", c), length=base_len)
        suggested["ADX"] = {"length": int(adx_len), "threshold": float(adx_thr)}
    if "ATR" in cfg_map:
        suggested["ATR"] = {"length": int(cfg_map.get("ATR", {}).get("length", 14))}
    if "BB" in cfg_map:
        bb_len, bb_std = _pick_bb(c)
        suggested["BB"] = {"length": int(bb_len), "std": float(bb_std)}

    return {
        "symbol": symbol,
        "interval": interval,
        "n": int(len(df)),
        "metrics": metrics,
        "suggested": suggested,
    }

# ======================================================================================
# PUBLIC: Belajar profil untuk banyak symbol/interval (DINAMIS)
# ======================================================================================

def learn_profiles(
        db,
        symbols: List[str],
        intervals: List[str],
        *,
        lookback_bars: int = 300,
        indicators: Optional[List[str] | Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Kembalikan list "profiles" dengan skema:
      {
        "symbol": "BBCA",
        "interval": "1h",
        "n": 350,
        "metrics": {...},
        "suggested": { ... indikator yang ada di katalog/payload ... }
      }
    """
    out: List[Dict[str, Any]] = []
    valid_intervals = {"1d", "4h", "1h", "15m", "10m", "5m"}
    ivs = [iv for iv in (intervals or []) if iv in valid_intervals]
    if not symbols or not ivs:
        return out

    for iv in ivs:
        lb = int(max(120, lookback_bars))
        for sym in symbols:
            try:
                df = ENG.load_prices_df(db, sym, iv, end_date=None, lookback_bars=lb)
                if df is None or df.empty or len(df) < 40:
                    continue
                prof = _profile_from_df(sym, iv, df, indicators, lb)
                if prof:
                    out.append(prof)
            except Exception:
                continue
    return out

# ======================================================================================
# NEW: Convert learned profiles → WFO search space (priors -> shrink)
#   (Tetap menggunakan indikator inti; tetap sinkron dengan SoT karena
#    kunci-kunci EMA/RSI/ADX/ATR/BB juga berada di CATALOG/DEFAULT_CFG.)
# ======================================================================================

def _grid_around(center: float, step: int | float, k: int, lo: float, hi: float, as_int: bool=True) -> List[Any]:
    vals = [center + i * step for i in range(-k, k + 1)]
    vals = [v for v in vals if lo <= v <= hi]
    if as_int:
        vals = sorted({int(round(v)) for v in vals})
    else:
        vals = sorted({float(v) for v in vals})
    return vals

def _median_of_profiles(profiles: List[Dict[str, Any]], key_path: Tuple[str, ...], fallback: float) -> float:
    vals: List[float] = []
    for p in profiles:
        d = p.get("suggested", {})
        cur = d
        ok = True
        for k in key_path:
            if not isinstance(cur, dict) or (k not in cur):
                ok = False
                break
            cur = cur[k]
        if ok and cur is not None:
            try:
                vals.append(float(cur))
            except Exception:
                pass
    if not vals:
        return float(fallback)
    return float(np.median(np.asarray(vals, dtype=float)))

def space_from_profiles(profiles: List[Dict[str, Any]], *, widen: int = 2) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Return (center_params, search_space) for WFO/opt:
      - Translate RSI window → RSI.buy prior (midpoint)
      - ADX.threshold → ADX.min prior
      - Add small defaults for tp_atr/sl_atr/max_hold
    """
    if not profiles:
        center = {
            "EMA.fast": 20, "EMA.slow": 50,
            "RSI.length": 14, "RSI.buy": 55.0,
            "ADX.length": 14, "ADX.min": 18.0,
            "tp_atr": 1.5, "sl_atr": 1.0, "max_hold": 20,
        }
    else:
        ema_f = _median_of_profiles(profiles, ("EMA", "fast"), 20)
        ema_s = _median_of_profiles(profiles, ("EMA", "slow"), 50)
        rsi_len = _median_of_profiles(profiles, ("RSI", "length"), 14)
        rsi_lo = _median_of_profiles(profiles, ("RSI", "window_low"), 40)
        rsi_hi = _median_of_profiles(profiles, ("RSI", "window_high"), 70)
        rsi_buy = max(48.0, min(70.0, (rsi_lo + rsi_hi) / 2))
        adx_len = _median_of_profiles(profiles, ("ADX", "length"), 14)
        adx_thr = _median_of_profiles(profiles, ("ADX", "threshold"), 18)
        center = {
            "EMA.fast": int(round(ema_f)),
            "EMA.slow": int(round(max(ema_s, ema_f + 5))),
            "RSI.length": int(round(rsi_len)),
            "RSI.buy": float(round(rsi_buy, 1)),
            "ADX.length": int(round(adx_len)),
            "ADX.min": float(round(adx_thr, 1)),
            "tp_atr": 1.5, "sl_atr": 1.0, "max_hold": 20,
        }

    space: Dict[str, Any] = {
        "EMA.fast": _grid_around(center["EMA.fast"], step=2, k=widen, lo=4, hi=60, as_int=True),
        "EMA.slow": _grid_around(center["EMA.slow"], step=5, k=widen, lo=center["EMA.fast"]+2, hi=240, as_int=True),
        "RSI.length": _grid_around(center["RSI.length"], step=3, k=widen, lo=5, hi=50, as_int=True),
        "RSI.buy": _grid_around(center["RSI.buy"], step=1.5, k=widen, lo=45, hi=75, as_int=False),
        "ADX.length": _grid_around(center["ADX.length"], step=2, k=widen, lo=5, hi=50, as_int=True),
        "ADX.min": _grid_around(center["ADX.min"], step=2.0, k=widen, lo=10, hi=40, as_int=False),
        "tp_atr": [1.2, 1.5, 1.8],
        "sl_atr": [0.8, 1.0, 1.2],
        "max_hold": [10, 15, 20],
    }
    return center, space

# ======================================================================================
# NEW: Adaptive heuristic_keep_ratio & n_trials via quick-sampling
# ======================================================================================

def _quick_gate_score(df: pd.DataFrame, params: Dict[str, Any], tail_bars: int = 400) -> float:
    if df is None or df.empty:
        return float("-inf")
    d = df.tail(int(max(60, tail_bars)))
    c = d["close"].to_numpy(np.float64, copy=False)
    h = d.get("high", d["close"]).to_numpy(np.float64, copy=False)
    l = d.get("low", d["close"]).to_numpy(np.float64, copy=False)

    ema_f = _ema_np(c, int(params.get("EMA.fast", 20)))
    ema_s = _ema_np(c, int(params.get("EMA.slow", 50)))
    rsi = _rsi_wilder_np(c, int(params.get("RSI.length", 14)))
    adx = _adx_np(h, l, c, int(params.get("ADX.length", 14)))

    rsi_buy = float(params.get("RSI.buy", 55.0))
    adx_min = float(params.get("ADX.min", 18.0))

    tail = min(300, ema_f.size)
    if tail < 50:
        return -1e9
    cf = np.corrcoef(c[-tail:], ema_f[-tail:])[0, 1]
    cs = np.corrcoef(c[-tail:], ema_s[-tail:])[0, 1]
    sep = (cf - cs)

    frac_rsi = float((rsi[-tail:] >= rsi_buy).mean())
    frac_adx = float((adx[-tail:] >= adx_min).mean())

    return float(1.0 * sep + 0.15 * frac_rsi + 0.15 * frac_adx)

def _latin_sample(space: Dict[str, Any], n: int = 12) -> List[Dict[str, Any]]:
    if not space:
        return []
    keys = sorted(space.keys())
    grids = [list(space[k]) for k in keys]
    out = []
    for i in range(n):
        cand = {}
        for j, g in enumerate(grids):
            cand[keys[j]] = g[i % len(g)]
        out.append(cand)
    return out

def suggest_wfo_plan(
        db,
        symbols: List[str],
        interval: str,
        *,
        profiles: Optional[List[Dict[str, Any]]] = None,
        default_trials: int = 240,
        default_keep_ratio: float = 0.6,
        tail_bars: int = 500,
        widen: int = 2,
        topk: int = 6,
) -> Dict[str, Any]:
    """
    End-to-end:
      - (optional) learn_profiles → priors
      - shrink search space around priors
      - quick-sample & score → adapt heuristic_keep_ratio + n_trials
    """
    if not profiles:
        profiles = learn_profiles(db, symbols, [interval], lookback_bars=max(300, tail_bars))

    center, space = space_from_profiles(profiles, widen=widen)

    # pilih df representatif (symbol pertama yang available)
    rep_df = None
    for sym in symbols:
        try:
            df = ENG.load_prices_df(db, sym, interval, end_date=None, lookback_bars=max(600, tail_bars))
            if df is not None and not df.empty and len(df) > 80:
                rep_df = df
                break
        except Exception:
            continue

    if rep_df is None:
        return {
            "center": center,
            "space": space,
            "n_trials": default_trials,
            "heuristic_keep_ratio": default_keep_ratio,
            "topk_candidates": [],
        }

    # quick sampling
    cands = _latin_sample(space, n=max(8, topk * 2))
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for p in cands:
        try:
            s = _quick_gate_score(rep_df, p, tail_bars=tail_bars)
            scored.append((float(s), p))
        except Exception:
            continue

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:max(3, topk)]
    # adaptif: keep_ratio berdasar penyebaran skor
    if len(scored) >= 6:
        vals = np.asarray([s for s, _ in scored], dtype=float)
        p75 = float(np.percentile(vals, 75))
        p50 = float(np.percentile(vals, 50))
        keep_ratio = 0.5 + 0.5 * (0.0 if math.isclose(p75, p50) else min(0.5, (p75 - p50) / (abs(p50) + 1e-6)))
        n_trials = int(round(default_trials * (0.8 + 0.4 * keep_ratio)))
    else:
        keep_ratio = default_keep_ratio
        n_trials = default_trials

    return {
        "center": center,
        "space": space,
        "n_trials": int(max(60, n_trials)),
        "heuristic_keep_ratio": float(min(0.9, max(0.4, keep_ratio))),
        "topk_candidates": [{"score": float(s), "params": p} for s, p in top],
    }
