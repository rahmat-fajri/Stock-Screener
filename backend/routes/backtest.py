# backend/routes/backtest.py
from __future__ import annotations

from typing import Dict, Any, Tuple, Optional, List
from datetime import datetime, timezone
import os

import numpy as np
import pandas as pd

__all__ = [
    "_eval_trade_vectorized",
    "_eval_trade_vectorized_details",
    "_generate_signals_simple",
    "_eval_trade_generic",
    "wfo_evaluate_pair",
]

# ==== Engine (SoT) ====
try:
    from backend.screener.engine import (
        load_prices_df,
        compute_indicators,
        default_indicator_config,
        _apply_param_overrides,  # type: ignore
    )
    try:
        from backend.screener.engine import apply_indicator_preset as _apply_preset  # type: ignore
        _HAS_PRESET = True
    except Exception:
        _apply_preset = None  # type: ignore
        _HAS_PRESET = False
except Exception:
    load_prices_df = compute_indicators = default_indicator_config = None  # type: ignore
    _apply_param_overrides = None  # type: ignore
    _apply_preset = None  # type: ignore
    _HAS_PRESET = False


# ======================================================================================
# Defaults biaya/friksi (bisa dituning dari env bila mau)
# ======================================================================================

_BASE_SLIPPAGE = float(os.getenv("BT_SLIPPAGE", "0.0005"))  # 5 bps per side
_BASE_FEE = float(os.getenv("BT_FEE", "0.0003"))            # 3 bps per side


# ======================================================================================
# Safe converters
# ======================================================================================

def _to_int(x: Any, default: int) -> int:
    try:
        if x is None:
            return int(default)
        return int(x)
    except Exception:
        return int(default)

def _to_float(x: Any, default: float) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)

def _to_opt_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


# ======================================================================================
# Time helpers
# ======================================================================================

def _to_dt(x: Optional[str | datetime]) -> Optional[datetime]:
    """
    Konversi ke datetime naive UTC (agar konsisten di slicing).
    """
    if not x:
        return None
    if isinstance(x, datetime):
        dt = x
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    s = str(x).strip()
    try:
        if "T" in s:
            s2 = s.replace("Z", "+00:00")
            dt = datetime.fromisoformat(s2)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt
        dt = datetime.strptime(s, "%Y-%m-%d")
        return dt.replace(hour=23, minute=59, second=59, microsecond=999000)
    except Exception:
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt
        except Exception:
            return None


# ======================================================================================
# Array & feature helpers
# ======================================================================================

def _as_float(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)

def _safe_col(arr: Dict[str, np.ndarray], name: str, fallback: Optional[str] = None) -> np.ndarray:
    if name in arr:
        return _as_float(arr[name])
    if fallback is not None and fallback in arr:
        return _as_float(arr[fallback])
    raise KeyError(f"required column '{name}' not found (and no fallback)")

def _broadcast_indices(starts: np.ndarray, horizon: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
    steps = np.arange(horizon, dtype=np.int64)[None, :]
    idx = starts[:, None] + steps
    valid = idx < n
    idx = np.where(valid, idx, n - 1)
    return idx, valid


# === EWMA/ATR helpers ===

def _ewma_nan_safe(x: np.ndarray, n: int, seed: float) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    out[:] = np.nan
    out[0] = seed
    alpha = 1.0 / float(n)
    for i in range(1, x.shape[0]):
        xi = x[i]
        if np.isfinite(xi):
            out[i] = (1 - alpha) * out[i - 1] + alpha * xi
        else:
            out[i] = out[i - 1]
    return out

def _atr_from_close_diff(close: np.ndarray, n: int, med_close: float) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    d = np.abs(np.diff(c))
    seed = float(np.nanmedian(d)) if d.size else np.nan
    if not np.isfinite(seed) or seed <= 0:
        seed = med_close * 1e-3 if np.isfinite(med_close) and med_close > 0 else 1e-3
    tr_like = np.concatenate(([seed], d))
    return _ewma_nan_safe(tr_like, n, seed)

def _normalize_atr_inplace(cols: Dict[str, np.ndarray]) -> None:
    if "close" not in cols:
        return
    close = cols["close"].astype("float64", copy=False)
    med_close = float(np.nanmedian(close)) if close.size else np.nan

    atr_abs: Optional[np.ndarray] = None
    have_atr = "atr" in cols
    have_pct = "atr_pct" in cols

    if have_pct:
        atr_abs = close * cols["atr_pct"].astype("float64", copy=False)
    elif have_atr:
        a = cols["atr"].astype("float64", copy=True)
        med_atr_raw = float(np.nanmedian(a)) if a.size else np.nan
        if np.isfinite(med_close) and np.isfinite(med_atr_raw) and (med_close > 50.0) and (0 < med_atr_raw < 0.5):
            atr_abs = close * a
        else:
            atr_abs = a
    else:
        needed = all(k in cols for k in ("high", "low", "close"))
        if not needed:
            return
        high = cols["high"].astype("float64", copy=False)
        low = cols["low"].astype("float64", copy=False)
        h = np.where(np.isfinite(high) & (high > 0), high, np.nan)
        l = np.where(np.isfinite(low) & (low > 0), low, np.nan)
        c = np.where(np.isfinite(close) & (close > 0), close, np.nan)
        prev_c = np.concatenate(([c[0]], c[:-1]))
        tr1 = h - l
        tr2 = np.abs(h - prev_c)
        tr3 = np.abs(l - prev_c)
        tr = np.nanmax(np.stack([tr1, tr2, tr3], axis=0), axis=0)
        n = 14
        seed = float(np.nanmean(tr[:n]))
        if not np.isfinite(seed) or seed <= 0:
            atr_abs = _atr_from_close_diff(close, n, med_close)
        else:
            atr_abs = _ewma_nan_safe(tr, n, seed)

    if atr_abs is None:
        return

    med_atr = float(np.nanmedian(atr_abs)) if atr_abs.size else np.nan
    ratio = (med_atr / med_close) if (np.isfinite(med_atr) and np.isfinite(med_close) and med_close > 0) else np.nan
    if not np.isfinite(ratio) or ratio > 0.25:
        atr_abs = _atr_from_close_diff(close, 14, med_close)

    min_atr = (med_close * 1e-6) if np.isfinite(med_close) and med_close > 0 else 1e-6
    atr_abs = np.where(~np.isfinite(atr_abs), min_atr, atr_abs)
    atr_abs = np.maximum(atr_abs, min_atr)

    cols["atr"] = atr_abs

def _arr_from_df(df: pd.DataFrame, *, require_atr: bool = False) -> Dict[str, np.ndarray]:
    wanted = [
        "open", "high", "low", "close", "volume", "atr", "atr_pct",
        "ema_fast", "ema_slow", "hma", "supertrend",
        "rsi", "cmo", "macd", "macd_signal", "macd_hist", "stochrsi_k", "stochrsi_d", "tsi",
        "adx",
        "bb_upper", "bb_lower", "bb_mid",
        "kc_upper", "kc_lower", "kc_mid",
        "donch_upper", "donch_lower", "donch_mid",
        "vwap_upper", "vwap_lower", "vwap",
        "nr7",
        "obv_slope",
    ]
    cols: Dict[str, np.ndarray] = {}
    for k in wanted:
        if k in df.columns:
            cols[k] = df[k].to_numpy(dtype=np.float64, copy=False)

    for req in ["open", "high", "low", "close"]:
        if req not in cols:
            raise KeyError(f"required feature '{req}' missing in features DataFrame")

    _normalize_atr_inplace(cols)
    if require_atr and "atr" not in cols:
        raise KeyError("required feature 'atr' missing for tp_mode='atr'")
    return cols


# ======================================================================================
# Signal helpers (per-grup)
# ======================================================================================

def _true_mask(n: int) -> np.ndarray:
    return np.ones(n, dtype=bool)

def _false_mask(n: int) -> np.ndarray:
    return np.zeros(n, dtype=bool)

def _nan_to_false(m: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(m.astype(float)), m.astype(bool), False)

def _gt(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(a) & np.isfinite(b), a > b, False)

def _ge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(a) & np.isfinite(b), a >= b, False)

def _slope(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    prev = np.concatenate(([np.nan], x[:-1]))
    return x - prev

def _logical_reduce(masks: List[np.ndarray], op: str, n: int) -> np.ndarray:
    if not masks:
        return _true_mask(n)
    m0 = masks[0].astype(bool)
    if op.upper() == "OR":
        out = m0.copy()
        for m in masks[1:]:
            out |= m.astype(bool)
        return out
    out = m0.copy()
    for m in masks[1:]:
        out &= m.astype(bool)
    return out


def _signals_from_group_choices(arr: Dict[str, np.ndarray], params: Dict[str, Any]) -> np.ndarray:
    """
    Catatan perbaikan:
    - Default tetap "strict": jika choice meminta indikator tertentu tapi kolomnya tidak ada,
      maka mask = False (ini menjaga konsistensi).
    - Namun evaluator WFO akan punya fallback bila strict menghasilkan 0 trade.
    """
    close = _as_float(arr["close"])
    n = close.size

    # TREND
    trend_choice = str(params.get("trend.choice", "") or "").strip()
    if trend_choice == "" or trend_choice.lower() == "none":
        trend_ok = _true_mask(n); trend_sel = False
    elif trend_choice == "EMA":
        trend_sel = True
        if "ema_fast" in arr and "ema_slow" in arr:
            ema_f = _as_float(arr["ema_fast"]); ema_s = _as_float(arr["ema_slow"])
            trend_ok = _gt(ema_f, ema_s)
        else:
            trend_ok = _false_mask(n)
    elif trend_choice == "HMA":
        trend_sel = True
        if "hma" in arr:
            h = _as_float(arr["hma"]); slope_h = _slope(h)
            thr = _to_float(params.get("HMA.slope_min"), 0.0)
            trend_ok = _ge(slope_h, thr) & _ge(close, h)
        else:
            trend_ok = _false_mask(n)
    elif trend_choice == "Supertrend":
        trend_sel = True
        if "supertrend" in arr:
            st = _as_float(arr["supertrend"])
            trend_ok = _gt(close, st)
        else:
            trend_ok = _false_mask(n)
    else:
        trend_ok = _true_mask(n); trend_sel = False

    # MOMENTUM
    momentum_choice = str(params.get("momentum.choice", "") or "").strip()
    if momentum_choice == "" or momentum_choice.lower() == "none":
        momentum_ok = _true_mask(n); momentum_sel = False
    elif momentum_choice == "RSI":
        momentum_sel = True
        if "rsi" in arr:
            rsi = _as_float(arr["rsi"])
            lo = _to_float(params.get("RSI.low", params.get("RSI_window_low")), 40.0)
            hi = _to_float(params.get("RSI.high", params.get("RSI_window_high")), 70.0)
            momentum_ok = np.where(np.isfinite(rsi), (rsi >= lo) & (rsi <= hi), False)
        else:
            momentum_ok = _false_mask(n)
    elif momentum_choice == "CMO":
        momentum_sel = True
        if "cmo" in arr:
            cmo = _as_float(arr["cmo"])
            cmo_min = _to_float(params.get("CMO.min"), 0.0)
            momentum_ok = _ge(cmo, cmo_min)
        else:
            momentum_ok = _false_mask(n)
    elif momentum_choice == "MACD":
        momentum_sel = True
        if "macd" in arr and "macd_signal" in arr:
            macd = _as_float(arr["macd"]); sig = _as_float(arr["macd_signal"])
            momentum_ok = _gt(macd, sig)
        elif "macd_hist" in arr:
            hist = _as_float(arr["macd_hist"])
            momentum_ok = _gt(hist, np.zeros_like(hist))
        else:
            momentum_ok = _false_mask(n)
    elif momentum_choice == "StochRSI":
        momentum_sel = True
        if "stochrsi_k" in arr and "stochrsi_d" in arr:
            k = _as_float(arr["stochrsi_k"]); d = _as_float(arr["stochrsi_d"])
            k_min = _to_float(params.get("StochRSI.k_min"), 60.0)
            momentum_ok = _gt(k, d) & _ge(k, k_min)
        else:
            momentum_ok = _false_mask(n)
    elif momentum_choice == "TSI":
        momentum_sel = True
        if "tsi" in arr:
            tsi = _as_float(arr["tsi"])
            momentum_ok = _ge(tsi, 0.0)
        else:
            momentum_ok = _false_mask(n)
    else:
        momentum_ok = _true_mask(n); momentum_sel = False

    # CHANNEL
    channel_choice = str(params.get("channel.choice", "") or "").strip()
    if channel_choice == "" or channel_choice.lower() == "none":
        channel_trig_ok = _true_mask(n); channel_sel = False
    elif channel_choice == "BB":
        channel_sel = True
        if "bb_mid" in arr:
            channel_trig_ok = _gt(close, _as_float(arr["bb_mid"]))
        else:
            channel_trig_ok = _false_mask(n)
    elif channel_choice == "Donchian":
        channel_sel = True
        if "donch_mid" in arr:
            channel_trig_ok = _gt(close, _as_float(arr["donch_mid"]))
        else:
            channel_trig_ok = _false_mask(n)
    elif channel_choice == "KC":
        channel_sel = True
        if "kc_mid" in arr:
            channel_trig_ok = _gt(close, _as_float(arr["kc_mid"]))
        else:
            channel_trig_ok = _false_mask(n)
    elif channel_choice == "VWAP_Bands":
        channel_sel = True
        if "vwap" in arr:
            channel_trig_ok = _gt(close, _as_float(arr["vwap"]))
        else:
            channel_trig_ok = _false_mask(n)
    else:
        channel_trig_ok = _true_mask(n); channel_sel = False

    # VOLATILITY
    vol_choice = str(params.get("volatility.choice", "") or "").strip()
    if vol_choice == "" or vol_choice.lower() == "none":
        vol_ok = _true_mask(n); vol_sel = False
    elif vol_choice == "ATR":
        vol_sel = True
        if "atr_pct" in arr:
            ap = _as_float(arr["atr_pct"])
            lo = _to_float(params.get("ATR.pct_min"), 0.0)
            hi = _to_float(params.get("ATR.pct_max"), 1000.0)
            vol_ok = np.where(np.isfinite(ap), (ap >= lo) & (ap <= hi), False)
        else:
            vol_ok = _false_mask(n)
    elif vol_choice == "NR7":
        vol_sel = True
        if "nr7" in arr:
            nr = _as_float(arr["nr7"])
            vol_ok = _ge(nr, 1.0)
        else:
            vol_ok = _false_mask(n)
    else:
        vol_ok = _true_mask(n); vol_sel = False

    # STRENGTH
    strength_choice = str(params.get("strength.choice", "") or "").strip()
    if strength_choice == "" or strength_choice.lower() == "none":
        strength_ok = _true_mask(n); strength_sel = False
    elif strength_choice == "ADX":
        strength_sel = True
        if "adx" in arr:
            adx = _as_float(arr["adx"])
            thr = _to_float(params.get("ADX.threshold"), 18.0)
            strength_ok = np.where(np.isfinite(adx), adx >= thr, False)
        else:
            strength_ok = _false_mask(n)
    else:
        strength_ok = _true_mask(n); strength_sel = False

    # VOLUME
    volu_choice = str(params.get("volume.choice", "") or "").strip()
    if volu_choice == "" or volu_choice.lower() == "none":
        volu_ok = _true_mask(n); volu_sel = False
    elif volu_choice == "OBV_Slope":
        volu_sel = True
        if "obv_slope" in arr:
            osv = _as_float(arr["obv_slope"])
            volu_ok = _gt(osv, np.zeros_like(osv))
        else:
            volu_ok = _false_mask(n)
    else:
        volu_ok = _true_mask(n); volu_sel = False

    min_price = _to_float(params.get("price.min"), 0.0)
    min_price_ok = _ge(close, min_price)

    trig_masks: List[np.ndarray] = []
    if momentum_sel: trig_masks.append(momentum_ok)
    if channel_sel:  trig_masks.append(channel_trig_ok)

    tc = _to_int(params.get("trigger_count", 1), 1)
    tc = 1 if tc <= 0 else min(2, tc)
    tl = str(params.get("trigger_logic", "AND")).upper()
    tl = tl if tl in ("AND", "OR") else "AND"

    trig_masks = trig_masks[: max(1, min(2, tc))]
    triggers_ok = _logical_reduce(trig_masks, tl, n) if trig_masks else _true_mask(n)

    filter_masks: List[np.ndarray] = []
    if "trend.choice" in params and str(params.get("trend.choice", "")).lower() not in ("", "none"):
        filter_masks.append(trend_ok)
    if "volatility.choice" in params and str(params.get("volatility.choice", "")).lower() not in ("", "none"):
        filter_masks.append(vol_ok)
    filters_ok = _logical_reduce(filter_masks, "AND", n)

    confirm_masks: List[np.ndarray] = []
    if "strength.choice" in params and str(params.get("strength.choice", "")).lower() not in ("", "none"):
        confirm_masks.append(strength_ok)
    if "volume.choice" in params and str(params.get("volume.choice", "")).lower() not in ("", "none"):
        confirm_masks.append(volu_ok)
    confirms_ok = _logical_reduce(confirm_masks, "AND", n)

    cond = triggers_ok & filters_ok & confirms_ok & min_price_ok
    return cond.astype(np.int8)


def _generate_signals_simple(arr: Dict[str, np.ndarray], params: Dict[str, Any]) -> np.ndarray:
    close = _safe_col(arr, "close")
    ema_fast = _safe_col(arr, "ema_fast")
    ema_slow = _safe_col(arr, "ema_slow")
    rsi = _safe_col(arr, "rsi")
    adx = _safe_col(arr, "adx")
    rsi_buy = _to_float(params.get("RSI.buy", params.get("RSI_buy")), 55.0)
    adx_min = _to_float(params.get("ADX.min", params.get("ADX_min")), 18.0)
    cond = (close > ema_fast) & (ema_fast > ema_slow) & (rsi >= rsi_buy) & (adx >= adx_min)
    return cond.astype(np.int8)


def _merge_trade_params(params: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["tp_mode"] = str(params.get("tp_mode", "atr")).lower()
    if "tp_atr" in params: out["tp_atr"] = _to_float(params.get("tp_atr"), 1.5)
    if "sl_atr" in params: out["sl_atr"] = _to_float(params.get("sl_atr"), 1.0)
    if "tp_pct" in params: out["tp_pct"] = _to_float(params.get("tp_pct"), 0.03)
    if "sl_pct" in params: out["sl_pct"] = _to_float(params.get("sl_pct"), 0.02)
    if "max_hold" in params: out["max_hold"] = max(1, _to_int(params.get("max_hold"), 20))
    else: out["max_hold"] = 20
    return out


# ======================================================================================
# Evaluator (vectorized) — dengan biaya/slippage
# ======================================================================================

def _apply_costs_rr(rr: np.ndarray, entry: np.ndarray, risk: np.ndarray, *, slippage: float, fee_per_side: float) -> np.ndarray:
    """
    Kurangi RR dengan biaya round-trip:
      cost_frac = 2*(slippage + fee_per_side)
      rr_adj = rr - cost_frac * (entry / risk)
    """
    cost_frac = 2.0 * (float(slippage) + float(fee_per_side))
    risk_safe = np.maximum(risk, 1e-12)
    return rr - (cost_frac * (entry / risk_safe))


def _eval_core(
        arr: Dict[str, np.ndarray],
        sig: np.ndarray,
        *,
        tp_atr: float = 1.5,
        sl_atr: float = 1.0,
        max_hold: int = 20,
        slippage: float = _BASE_SLIPPAGE,
        fee_per_side: float = _BASE_FEE,
) -> Dict[str, Any]:
    open_ = _safe_col(arr, "open")
    high = _safe_col(arr, "high")
    low = _safe_col(arr, "low")
    close = _safe_col(arr, "close")
    atr = _safe_col(arr, "atr")

    n = open_.shape[0]
    if n < 3:
        return {"ntrades": 0, "wins": 0, "losses": 0, "timeouts": 0,
                "avg_rr": 0.0, "win_rate": 0.0, "pf": 0.0, "max_dd": 0.0}

    idx_ent = np.where(sig.astype(bool))[0]
    idx_ent = idx_ent[idx_ent + 1 < n]
    if idx_ent.size == 0:
        return {"ntrades": 0, "wins": 0, "losses": 0, "timeouts": 0,
                "avg_rr": 0.0, "win_rate": 0.0, "pf": 0.0, "max_dd": 0.0}

    entry_idx = idx_ent + 1
    entry = open_[entry_idx]
    stop = entry - float(sl_atr) * atr[idx_ent]
    take = entry + float(tp_atr) * atr[idx_ent]

    horizon = max(1, int(max_hold))
    idx_mat, valid = _broadcast_indices(entry_idx, horizon, n)
    hi_w = high[idx_mat]; lo_w = low[idx_mat]

    hit_tp = (hi_w >= take[:, None]) & valid
    hit_sl = (lo_w <= stop[:, None]) & valid

    has_tp = hit_tp.any(axis=1); has_sl = hit_sl.any(axis=1)
    first_tp = np.where(has_tp, np.argmax(hit_tp, axis=1), horizon)
    first_sl = np.where(has_sl, np.argmax(hit_sl, axis=1), horizon)

    tp_first = first_tp < first_sl
    sl_first = first_sl < first_tp
    neither = (~tp_first) & (~sl_first)

    exit_idx = np.empty_like(entry_idx)
    exit_price = np.empty_like(entry)

    exit_idx[tp_first] = entry_idx[tp_first] + first_tp[tp_first]; exit_price[tp_first] = take[tp_first]
    exit_idx[sl_first] = entry_idx[sl_first] + first_sl[sl_first]; exit_price[sl_first] = stop[sl_first]
    last_valid_idx = entry_idx + (valid.sum(axis=1) - 1)
    exit_idx[neither] = last_valid_idx[neither]; exit_price[neither] = close[exit_idx[neither]]

    risk = np.maximum(entry - stop, 1e-9)
    rr = (exit_price - entry) / risk
    rr = _apply_costs_rr(rr, entry, risk, slippage=slippage, fee_per_side=fee_per_side)

    wins = int(tp_first.sum()); losses = int(sl_first.sum()); timeouts = int(neither.sum())
    ntrades = int(entry_idx.size)
    win_rate = float(wins) / float(ntrades) if ntrades else 0.0
    avg_rr = float(np.mean(rr)) if ntrades else 0.0

    pos = rr[rr > 0]; neg = rr[rr < 0]
    gross_win = float(pos.sum()) if pos.size else 0.0
    gross_loss = float(-neg.sum()) if neg.size else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (gross_win if gross_win > 0 else 0.0)

    eq = np.cumsum(rr); peak = np.maximum.accumulate(eq); dd = peak - eq
    max_dd = float(np.max(dd)) if dd.size else 0.0

    return {
        "ntrades": ntrades, "wins": wins, "losses": losses, "timeouts": timeouts,
        "avg_rr": avg_rr, "win_rate": win_rate, "pf": pf, "max_dd": max_dd,
    }


def _eval_core_percent(
        arr: Dict[str, np.ndarray],
        sig: np.ndarray,
        *,
        tp_pct: float = 0.03,
        sl_pct: float = 0.02,
        max_hold: int = 20,
        slippage: float = _BASE_SLIPPAGE,
        fee_per_side: float = _BASE_FEE,
) -> Dict[str, Any]:
    open_ = _safe_col(arr, "open")
    high = _safe_col(arr, "high")
    low = _safe_col(arr, "low")
    close = _safe_col(arr, "close")
    n = close.size

    idx_ent = np.where(_nan_to_false(sig.astype(bool)))[0]
    if idx_ent.size == 0:
        return {"ntrades":0, "wins":0, "losses":0, "timeouts":0, "avg_rr":0.0, "win_rate":0.0, "pf":0.0, "max_dd":0.0}
    entry_idx = (idx_ent + 1); entry_idx = entry_idx[entry_idx < n]
    if entry_idx.size == 0:
        return {"ntrades":0, "wins":0, "losses":0, "timeouts":0, "avg_rr":0.0, "win_rate":0.0, "pf":0.0, "max_dd":0.0}

    entry = open_[entry_idx]
    tp_abs = entry * (1.0 + float(tp_pct))
    sl_abs = entry * (1.0 - float(sl_pct))

    H = max(1, int(max_hold))
    idx_mat, valid = _broadcast_indices(entry_idx, H, n)
    hi_w = high[idx_mat]; lo_w = low[idx_mat]

    hit_tp = (hi_w >= tp_abs[:, None]) & valid
    hit_sl = (lo_w <= sl_abs[:, None]) & valid

    has_tp = hit_tp.any(axis=1); has_sl = hit_sl.any(axis=1)
    first_tp = np.where(has_tp, np.argmax(hit_tp, axis=1), H)
    first_sl = np.where(has_sl, np.argmax(hit_sl, axis=1), H)
    tp_first = first_tp < first_sl; sl_first = first_sl < first_tp; neither = (~tp_first) & (~sl_first)

    exit_idx = np.empty_like(entry_idx); exit_price = np.empty_like(entry)
    exit_idx[tp_first] = entry_idx[tp_first] + first_tp[tp_first]; exit_price[tp_first] = tp_abs[tp_first]
    exit_idx[sl_first] = entry_idx[sl_first] + first_sl[sl_first]; exit_price[sl_first] = sl_abs[sl_first]
    last_valid_idx = entry_idx + (valid.sum(axis=1) - 1)
    exit_idx[neither] = last_valid_idx[neither]; exit_price[neither] = close[exit_idx[neither]]

    risk = np.maximum(entry * float(sl_pct), 1e-9)
    rr = (exit_price - entry) / risk
    rr = _apply_costs_rr(rr, entry, risk, slippage=slippage, fee_per_side=fee_per_side)

    wins = int(tp_first.sum()); losses = int(sl_first.sum()); timeouts = int(neither.sum())
    ntrades = int(entry_idx.size)
    win_rate = float(wins) / float(ntrades) if ntrades else 0.0
    avg_rr = float(np.mean(rr)) if ntrades else 0.0
    pos = rr[rr > 0]; neg = rr[rr < 0]
    gross_win = float(pos.sum()) if pos.size else 0.0
    gross_loss = float(-neg.sum()) if neg.size else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (gross_win if gross_win > 0 else 0.0)

    eq = np.cumsum(rr); peak = np.maximum.accumulate(eq); dd = peak - eq
    max_dd = float(np.max(dd)) if dd.size else 0.0

    return {"ntrades": ntrades, "wins": wins, "losses": losses, "timeouts": timeouts,
            "avg_rr": avg_rr, "win_rate": win_rate, "pf": pf, "max_dd": max_dd}


def _eval_core_bars(
        arr: Dict[str, np.ndarray],
        sig: np.ndarray,
        *,
        max_hold: int = 20,
        sl_pct: float = 0.02,
        slippage: float = _BASE_SLIPPAGE,
        fee_per_side: float = _BASE_FEE,
) -> Dict[str, Any]:
    """
    Exit berbasis waktu (bars). RR dinormalisasi dgn sl_pct*entry dan dikurangi biaya round-trip.
    """
    open_ = _safe_col(arr, "open")
    close = _safe_col(arr, "close")
    n = close.size

    idx_ent = np.where(_nan_to_false(sig.astype(bool)))[0]
    if idx_ent.size == 0:
        return {"ntrades":0, "wins":0, "losses":0, "timeouts":0, "avg_rr":0.0, "win_rate":0.0, "pf":0.0, "max_dd":0.0}
    entry_idx = (idx_ent + 1); entry_idx = entry_idx[entry_idx < n]
    if entry_idx.size == 0:
        return {"ntrades":0, "wins":0, "losses":0, "timeouts":0, "avg_rr":0.0, "win_rate":0.0, "pf":0.0, "max_dd":0.0}

    entry = open_[entry_idx]
    H = max(1, int(max_hold))
    exit_idx = np.minimum(entry_idx + (H - 1), n - 1)
    exit_price = close[exit_idx]

    risk = np.maximum(entry * float(sl_pct), 1e-9)
    rr = (exit_price - entry) / risk
    rr = _apply_costs_rr(rr, entry, risk, slippage=slippage, fee_per_side=fee_per_side)

    ntrades = int(entry_idx.size)
    wins = int((rr > 0).sum()); losses = int((rr <= 0).sum()); timeouts = ntrades
    win_rate = float(wins) / float(ntrades) if ntrades else 0.0
    avg_rr = float(np.mean(rr)) if ntrades else 0.0
    pos = rr[rr > 0]; neg = rr[rr < 0]
    gross_win = float(pos.sum()) if pos.size else 0.0
    gross_loss = float(-neg.sum()) if neg.size else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (gross_win if gross_win > 0 else 0.0)

    eq = np.cumsum(rr); peak = np.maximum.accumulate(eq); dd = peak - eq
    max_dd = float(np.max(dd)) if dd.size else 0.0

    return {"ntrades": ntrades, "wins": wins, "losses": timeouts - wins, "timeouts": timeouts,
            "avg_rr": avg_rr, "win_rate": win_rate, "pf": pf, "max_dd": max_dd}


def _eval_trade_generic(
        arr: Dict[str, np.ndarray],
        sig: np.ndarray,
        *,
        tp_mode: str = "atr",
        tp_atr: float = 1.5,
        sl_atr: float = 1.0,
        tp_pct: float = 0.03,
        sl_pct: float = 0.02,
        max_hold: int = 20,
        slippage: float = _BASE_SLIPPAGE,
        fee_per_side: float = _BASE_FEE,
) -> Dict[str, Any]:
    """
    Dispatcher evaluator dgn biaya/slippage:
      - 'atr'     → _eval_core
      - 'percent' → _eval_core_percent
      - 'bars'    → _eval_core_bars
    """
    m = (tp_mode or "atr").lower()
    if m == "percent":
        return _eval_core_percent(arr, sig,
                                  tp_pct=float(tp_pct), sl_pct=float(sl_pct), max_hold=int(max_hold),
                                  slippage=float(slippage), fee_per_side=float(fee_per_side))
    if m == "bars":
        return _eval_core_bars(arr, sig,
                               max_hold=int(max_hold), sl_pct=float(sl_pct),
                               slippage=float(slippage), fee_per_side=float(fee_per_side))
    return _eval_core(arr, sig,
                      tp_atr=float(tp_atr), sl_atr=float(sl_atr), max_hold=int(max_hold),
                      slippage=float(slippage), fee_per_side=float(fee_per_side))


def _eval_trade_vectorized(
        arr: Dict[str, np.ndarray],
        sig: np.ndarray,
        *,
        tp_atr: float = 1.5,
        sl_atr: float = 1.0,
        max_hold: int = 20,
) -> Dict[str, Any]:
    return _eval_core(arr, sig, tp_atr=tp_atr, sl_atr=sl_atr, max_hold=max_hold,
                      slippage=_BASE_SLIPPAGE, fee_per_side=_BASE_FEE)


def _eval_trade_vectorized_details(
        arr: Dict[str, np.ndarray],
        sig: np.ndarray,
        *,
        tp_atr: float = 1.5,
        sl_atr: float = 1.0,
        max_hold: int = 20,
) -> Dict[str, Any]:
    return _eval_core(arr, sig, tp_atr=tp_atr, sl_atr=sl_atr, max_hold=max_hold,
                      slippage=_BASE_SLIPPAGE, fee_per_side=_BASE_FEE)


# ======================================================================================
# WFO evaluator (dipanggil dari tasks/core) — adaptif biaya per mode
# ======================================================================================

def _dynamic_lookback(params: Dict[str, Any]) -> int:
    def _iv(name: str, default: int = 0) -> int:
        return _to_int(params.get(name), default)
    ema_slow = _iv("EMA.slow", 50)
    hma_len = _iv("HMA.length", 0)
    bb_len = _iv("BB.length", 0)
    don_len = _iv("Donchian.length", 0)
    vwap_len = _iv("VWAP_Bands.length", 0)
    lookback = max(400, ema_slow * 6, hma_len * 5, bb_len * 5, don_len * 3, vwap_len * 2)
    return int(min(max(lookback, 200), 5000))

def _tzsafe_slice_frame(df_feat: pd.DataFrame, st: Optional[datetime], et: Optional[datetime]) -> pd.DataFrame:
    if not isinstance(df_feat.index, pd.DatetimeIndex):
        return df_feat
    idx = df_feat.index
    if idx.tz is not None:
        st_loc = pd.Timestamp(st, tz="UTC").tz_convert(idx.tz) if st is not None else None
        et_loc = pd.Timestamp(et, tz="UTC").tz_convert(idx.tz) if et is not None else None
    else:
        st_loc, et_loc = st, et
    if st_loc is not None:
        df_feat = df_feat[df_feat.index >= st_loc]
    if et_loc is not None:
        df_feat = df_feat[df_feat.index <= et_loc]
    return df_feat

def _pick_preset_name(params: Dict[str, Any]) -> Optional[str]:
    """
    Ambil preset_name dari beberapa kemungkinan key (agar kompatibel lintas modul).
    """
    for k in ("preset_name", "preset", "presetName", "_preset_name"):
        v = params.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None

def wfo_evaluate_pair(
        db,
        symbol: str,
        interval: str,
        mode: str,
        params: Dict[str, Any],
        start_ts: Optional[str | datetime],
        end_ts: Optional[str | datetime],
) -> Dict[str, float]:
    """
    Evaluator “real”:
      1) Load harga (lookback dinamis)
      2) Hitung fitur (IMPORTANT: default compute_subset=False agar fitur lengkap tersedia)
      3) Slice window
      4) Sinyal per-grup
      5) Evaluasi generic (tp_mode: atr/percent/bars) dgn biaya/slippage adaptif 'mode'.
    """
    if load_prices_df is None or compute_indicators is None or default_indicator_config is None:
        raise RuntimeError("engine not available in runtime")

    # --- Adaptif biaya per mode ---
    m = (mode or "swing").lower()
    if m in ("scalp", "scalping"):
        slippage = 2.0 * _BASE_SLIPPAGE
        fee_multiplier = 1.5
        min_hold = 1
    elif m == "intraday":
        slippage = 1.0 * _BASE_SLIPPAGE
        fee_multiplier = 1.2
        min_hold = 2
    else:  # swing/default
        slippage = 0.5 * _BASE_SLIPPAGE
        fee_multiplier = 1.0
        min_hold = 3
    fee_per_side = _BASE_FEE * float(fee_multiplier)

    st = _to_dt(start_ts)
    et = _to_dt(end_ts)
    end_str = et.date().isoformat() if et is not None else None

    lookback = _dynamic_lookback(params or {})
    df = load_prices_df(db, symbol, interval, end_date=end_str, lookback_bars=lookback)
    if df is None or df.empty or len(df) < 60:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    # 2) Base config + preset + override
    icfg = default_indicator_config()

    preset_name = _pick_preset_name(params or {})
    if _HAS_PRESET and _apply_preset is not None and preset_name:
        try:
            # FIX: sebelumnya preset_name selalu None → preset tidak terpakai
            icfg = _apply_preset(symbol, interval, preset_name=preset_name, db=db)
        except Exception:
            # jangan mematikan evaluasi bila preset gagal, tetap lanjut dengan default
            pass

    if params and _apply_param_overrides is not None:
        icfg = _apply_param_overrides(icfg, params)

    cache_ctx = {"symbol": symbol, "interval": interval, "run_id": params.get("run_id") or params.get("_run_id")}

    # FIX: default compute_subset=False agar indikator yang dibutuhkan ada.
    # (Anda bisa override lewat params {"compute_subset": true} bila sudah yakin subset aman)
    compute_subset = bool((params or {}).get("compute_subset", False))
    df_feat = compute_indicators(df, icfg, compute_subset=compute_subset, cache_ctx=cache_ctx)

    df_feat = _tzsafe_slice_frame(df_feat, st, et)
    if df_feat.empty or len(df_feat) < 30:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    tp_mode = str((params or {}).get("tp_mode", "atr")).lower()

    try:
        arr = _arr_from_df(df_feat, require_atr=(tp_mode == "atr"))
    except Exception:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    # 4) Signal
    sig = _signals_from_group_choices(arr, params or {})
    sig_sum = int(np.asarray(sig, dtype=bool).sum())

    # Fallback: jika strict group-choice menghasilkan 0 sinyal, coba sinyal simple (bila fiturnya ada)
    # Tujuan: menghindari "always-0" saat preset/compute_subset mismatch.
    used_fallback = False
    if sig_sum == 0:
        try:
            sig2 = _generate_signals_simple(arr, params or {})
            sig2_sum = int(np.asarray(sig2, dtype=bool).sum())
            if sig2_sum > 0:
                sig = sig2
                sig_sum = sig2_sum
                used_fallback = True
        except Exception:
            pass

    # 5) Evaluasi — paksa min_hold sebagai lantai horizon
    trade_params = _merge_trade_params(params or {})
    trade_params["max_hold"] = max(int(trade_params.get("max_hold", 20)), int(min_hold))

    summary = _eval_trade_generic(
        arr, sig,
        tp_mode=tp_mode,
        tp_atr=float(trade_params.get("tp_atr", 1.5)),
        sl_atr=float(trade_params.get("sl_atr", 1.0)),
        tp_pct=float(trade_params.get("tp_pct", 0.03)),
        sl_pct=float(trade_params.get("sl_pct", 0.02)),
        max_hold=int(trade_params.get("max_hold", 20)),
        slippage=float(slippage),
        fee_per_side=float(fee_per_side),
    )

    if os.getenv("WFO_DEBUG", "0") == "1":
        try:
            idx_tz = str(getattr(getattr(df_feat.index, "tz", None), "zone", getattr(df_feat.index, "tz", None)))
            med_close = float(np.nanmedian(arr["close"])) if "close" in arr else None
            med_atr = float(np.nanmedian(arr["atr"])) if "atr" in arr else None
            return {
                "pf": float(summary.get("pf", 0.0)),
                "win_rate": float(summary.get("win_rate", 0.0)),
                "max_dd": float(summary.get("max_dd", 0.0)),
                "avg_rr": float(summary.get("avg_rr", 0.0)),
                "ntrades": int(summary.get("ntrades", 0)),
                "debug": {
                    "symbol": symbol,
                    "interval": interval,
                    "mode": m,
                    "preset_name": preset_name,
                    "compute_subset": compute_subset,
                    "rows_feat": int(len(df_feat)),
                    "sig_sum": int(sig_sum),
                    "used_fallback": bool(used_fallback),
                    "tp_mode": tp_mode,
                    "slippage": float(slippage),
                    "fee_per_side": float(fee_per_side),
                    "min_hold_enforced": int(min_hold),
                    "idx_tz": idx_tz,
                    "choices": {k: v for k, v in (params or {}).items() if str(k).endswith(".choice")},
                    "med_close": med_close,
                    "med_atr": med_atr,
                    "have_cols": sorted(list(arr.keys())),
                },
            }
        except Exception:
            pass

    return {
        "pf": float(summary.get("pf", 0.0)),
        "win_rate": float(summary.get("win_rate", 0.0)),
        "max_dd": float(summary.get("max_dd", 0.0)),
        "avg_rr": float(summary.get("avg_rr", 0.0)),
        "ntrades": int(summary.get("ntrades", 0)),
    }
