# backend/screener/indicators.py
from __future__ import annotations
from typing import Dict, Any, Callable, Optional, List, Iterable, Set, Tuple
from datetime import datetime, timezone
import numpy as np
import pandas as pd

# ============================================================
# Versi/Katalog Metadata (Single Source of Truth for Catalog)
# ============================================================

__version__ = "2025.10.04"
__build_at__ = datetime.now(timezone.utc).isoformat()

# Alias agar router bisa akses nama yang lebih eksplisit
CATALOG_VERSION = __version__
CATALOG_BUILT_AT = __build_at__

# KATALOG: metadata indikator, harus konsisten dengan REGISTRY keys (case-sensitive)
CATALOG: Dict[str, Dict[str, Any]] = {
    "EMA": {
        "group": "trend",
        "params": {
            "fast": {"type": "int", "default": 20, "min": 1, "max": 400},
            "slow": {"type": "int", "default": 50, "min": 2, "max": 600},
        },
        "description": "Exponential Moving Average",
    },
    "RSI": {
        "group": "momentum",
        "params": {"length": {"type": "int", "default": 14, "min": 2, "max": 200}},
        "description": "Relative Strength Index",
    },
    "MACD": {
        "group": "momentum",
        "params": {
            "fast": {"type": "int", "default": 12, "min": 2, "max": 200},
            "slow": {"type": "int", "default": 26, "min": 2, "max": 400},
            "signal": {"type": "int", "default": 9, "min": 1, "max": 100},
        },
        "description": "Moving Average Convergence Divergence",
    },
    "ADX": {
        "group": "strength",
        "params": {"length": {"type": "int", "default": 14, "min": 2, "max": 200}},
        "description": "Average Directional Index",
    },
    "ATR": {
        "group": "volatility",
        "params": {"length": {"type": "int", "default": 14, "min": 1, "max": 400}},
        "description": "Average True Range (includes atr_pct = ATR/close*100)",
    },
    "BB": {
        "group": "channel",
        "params": {
            "length": {"type": "int", "default": 20, "min": 2, "max": 400},
            "std": {"type": "float", "default": 2.0, "min": 0.1, "max": 10.0},
        },
        "description": "Bollinger Bands",
    },
    "KC": {
        "group": "channel",
        "params": {
            "length": {"type": "int", "default": 20, "min": 2, "max": 400},
            "mult": {"type": "float", "default": 2.0, "min": 0.1, "max": 10.0},
        },
        "description": "Keltner Channel",
    },
    "Supertrend": {
        "group": "trend",
        "params": {
            "length": {"type": "int", "default": 10, "min": 2, "max": 400},
            "mult": {"type": "float", "default": 3.0, "min": 0.1, "max": 10.0},
        },
        "description": "Supertrend",
    },
    "HMA": {
        "group": "trend",
        "params": {"length": {"type": "int", "default": 20, "min": 2, "max": 400}},
        "description": "Hull Moving Average",
    },
    "StochRSI": {
        "group": "momentum",
        "params": {
            "rsi_len": {"type": "int", "default": 14, "min": 2, "max": 200},
            "stoch_len": {"type": "int", "default": 14, "min": 2, "max": 200},
            "smooth_k": {"type": "int", "default": 3, "min": 1, "max": 100},
            "smooth_d": {"type": "int", "default": 3, "min": 1, "max": 100},
        },
        "description": "Stochastic RSI",
    },
    "TSI": {
        "group": "momentum",
        "params": {"r": {"type": "int", "default": 25, "min": 2, "max": 200},
                   "s": {"type": "int", "default": 13, "min": 2, "max": 200}},
        "description": "True Strength Index",
    },
    "CMO": {
        "group": "momentum",
        "params": {"length": {"type": "int", "default": 14, "min": 2, "max": 200}},
        "description": "Chande Momentum Oscillator",
    },
    "OBV_Slope": {
        "group": "volume",
        "params": {"win": {"type": "int", "default": 20, "min": 2, "max": 400}},
        "description": "On-Balance Volume slope window",
    },
    "VWAP_Bands": {
        "group": "channel",
        "params": {
            "length": {"type": "int", "default": 20, "min": 2, "max": 400},
            "mult": {"type": "float", "default": 2.0, "min": 0.1, "max": 10.0},
        },
        "description": "VWAP with bands (rolling)",
    },
    "NR7": {
        "group": "volatility",
        "params": {},
        "description": "Narrowest Range of last 7 bars (flag 0/1)",
    },
    "Donchian": {
        "group": "channel",
        "params": {"length": {"type": "int", "default": 20, "min": 2, "max": 400}},
        "description": "Donchian Channel",
    },
}

DEFAULT_GROUP_ORDER = ["trend", "momentum", "strength", "volume", "channel", "volatility", "other"]

def get_catalog() -> Dict[str, Any]:
    """
    Kembalikan payload katalog indikator untuk API /indicators.
    Tidak menghitung apapun; hanya metadata (version, generated_at, groups, items).
    """
    groups: List[str] = []
    items: List[Dict[str, Any]] = []
    for name, meta in CATALOG.items():
        grp = meta.get("group", "other")
        if grp not in groups:
            groups.append(grp)
        items.append({
            "name": name,
            "group": grp,
            "description": meta.get("description", ""),
            "params": meta.get("params", {}),
        })

    # Urutkan groups pakai DEFAULT_GROUP_ORDER, sisanya alfabetis
    ordered: List[str] = [g for g in DEFAULT_GROUP_ORDER if g in groups]
    ordered += [g for g in sorted(groups) if g not in ordered]

    # Urutkan items by group lalu name
    items = sorted(items, key=lambda x: (x["group"], x["name"]))

    return {
        "version": CATALOG_VERSION,
        "generated_at": CATALOG_BUILT_AT,
        "groups": ordered,
        "items": items,
    }

# ============================================================
# REQUIRED COLS MAP untuk subset compute
# ============================================================

# Pemetaan (group, choice) -> set nama kolom yang dihasilkan builder
REQUIRED_COLS_BY_GROUP_CHOICE: Dict[Tuple[str, str], Set[str]] = {
    ("trend", "EMA"): {"ema_fast", "ema_slow"},
    ("trend", "Supertrend"): {"supertrend", "supertrend_trend"},
    ("trend", "HMA"): {"hma"},

    ("momentum", "RSI"): {"rsi"},
    ("momentum", "MACD"): {"macd", "macd_signal", "macd_hist"},
    ("momentum", "StochRSI"): {"stochrsi_k", "stochrsi_d"},
    ("momentum", "TSI"): {"tsi"},
    ("momentum", "CMO"): {"cmo"},

    ("strength", "ADX"): {"adx"},

    ("volume", "OBV_Slope"): {"obv_slope"},

    ("channel", "BB"): {"bb_mid", "bb_upper", "bb_lower"},
    ("channel", "KC"): {"kc_mid", "kc_upper", "kc_lower"},
    ("channel", "VWAP_Bands"): {"vwap", "vwap_upper", "vwap_lower"},
    ("channel", "Donchian"): {"donch_upper", "donch_mid", "donch_lower"},

    ("volatility", "ATR"): {"atr", "atr_pct"},
    ("volatility", "NR7"): {"nr7"},
}

def output_cols_of(ind_name: str) -> Set[str]:
    """Helper: ambil set kolom output untuk sebuah indikator berdasarkan CATALOG + map di atas."""
    meta = CATALOG.get(ind_name, {})
    grp = meta.get("group", "other")
    return set(REQUIRED_COLS_BY_GROUP_CHOICE.get((grp, ind_name), set()))

# ============================================================
# ROLE MAP (indikator → role: filter/trigger/sizer/confirm)
# ============================================================
# Catatan desain:
# - "filter"   : penyaring/trend-state (contoh: EMA/HMA/Supertrend/NR7)
# - "trigger"  : pemicu masuk (contoh: RSI/CMO/StochRSI/MACD/TSI/BB/KC/Donchian/VWAP_Bands)
# - "sizer"    : penentu ukuran/TP-SL berbasis volatilitas (contoh: ATR)
# - "confirm"  : konfirmasi opsional (contoh: ADX, OBV_Slope)

VALID_ROLES: Set[str] = {"filter", "trigger", "sizer", "confirm", "other"}

ROLE_FILTER_SET: Set[str] = {"EMA", "HMA", "Supertrend", "NR7"}
ROLE_TRIGGER_SET: Set[str] = {"RSI", "CMO", "StochRSI", "MACD", "TSI", "BB", "KC", "Donchian", "VWAP_Bands"}
ROLE_SIZER_SET: Set[str] = {"ATR"}
ROLE_CONFIRM_SET: Set[str] = {"ADX", "OBV_Slope"}

# Build ROLE_OF secara deterministik dari set di atas
ROLE_OF: Dict[str, str] = {}
for _name in CATALOG.keys():
    if _name in ROLE_FILTER_SET:
        ROLE_OF[_name] = "filter"
    elif _name in ROLE_TRIGGER_SET:
        ROLE_OF[_name] = "trigger"
    elif _name in ROLE_SIZER_SET:
        ROLE_OF[_name] = "sizer"
    elif _name in ROLE_CONFIRM_SET:
        ROLE_OF[_name] = "confirm"
    else:
        ROLE_OF[_name] = "other"

def role_of(ind_name: str) -> str:
    """Kembalikan role default untuk suatu indikator."""
    return ROLE_OF.get(ind_name, "other")

def indicators_by_role(role: str) -> List[str]:
    """Daftar indikator untuk role tertentu (urut alfabetis)."""
    role = role if role in VALID_ROLES else "other"
    return sorted([name for name, r in ROLE_OF.items() if r == role])

# ============================================================
# Helpers
# ============================================================

def _ensure_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pastikan index adalah DatetimeIndex (naive). Drop baris index NaT.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index, errors="coerce", utc=False)
    if not isinstance(df.index, pd.DatetimeIndex):
        # gagal konversi, kembalikan frame kosong
        return pd.DataFrame(columns=df.columns)
    df = df[~df.index.isna()]
    return df

def _clip_series(s: pd.Series) -> pd.Series:
    try:
        return s.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    except Exception:
        return s

def _wma(s: pd.Series, length: int) -> pd.Series:
    """
    Weighted Moving Average yang aman untuk window parsial.
    Saat jendela rolling < length (awal deret), bobot dipangkas agar
    panjangnya sama dengan panjang x (window saat ini).
    """
    length = int(max(1, length))
    base_weights = np.arange(1, length + 1, dtype="float64")

    def _w(x: np.ndarray) -> float:
        w = base_weights[-len(x):]  # samakan panjang bobot dengan x
        denom = w.sum()
        if denom == 0:
            return float("nan")
        return float(np.dot(x, w) / denom)

    return s.rolling(length, min_periods=max(2, length // 2)).apply(_w, raw=True)

def _require_cols(df: pd.DataFrame, cols: List[str]) -> bool:
    return all(c in df.columns for c in cols)

def _unique_preserve(seq: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def _group_of(ind_name: str) -> str:
    return CATALOG.get(ind_name, {}).get("group", "other")

# ============================================================
# Mode-aware sensitivity overrides
# ============================================================

def _norm_mode(mode: Optional[str]) -> str:
    m = (mode or "").strip().lower()
    if m in ("scalp", "scalping"): return "scalping"
    if m in ("intra", "intraday"): return "intraday"
    return "swing"

def _apply_mode_sensitivity(ind_name: str, param_name: str, base_spec: Dict[str, Any], mode: Optional[str]) -> Dict[str, Any]:
    """
    Kembalikan spec param (min/max/default) yang sudah di-adjust sesuai 'mode'.
    - Tetap menghormati batas global dari CATALOG (clamp).
    - Hanya override yang kita definisikan; sisanya dikembalikan apa adanya.
    """
    m = _norm_mode(mode)
    spec = dict(base_spec or {})
    gmin = float(spec.get("min", spec.get("low", 0)))
    gmax = float(spec.get("max", spec.get("high", 1)))
    gdef = spec.get("default", None)

    def _cl(lo, hi, deff):
        lo2 = max(gmin, float(lo))
        hi2 = min(gmax, float(hi))
        if lo2 > hi2:
            lo2, hi2 = hi2, lo2
        spec["min"] = lo2
        spec["max"] = hi2
        spec["low"] = lo2
        spec["high"] = hi2
        if deff is not None:
            dd = max(lo2, min(hi2, float(deff)))
            spec["default"] = dd

    # Contoh yang diminta: RSI.length = 14 / 9 / 5
    if ind_name == "RSI" and param_name == "length":
        if m == "swing":
            _cl(10, 21, 14)
        elif m == "intraday":
            _cl(6, 15, 9)
        elif m == "scalping":
            _cl(3, 10, 5)
        return spec

    # Tambahan wajar: StochRSI lebih responsif untuk mode cepat
    if ind_name == "StochRSI" and param_name in ("rsi_len", "stoch_len"):
        if m == "intraday":
            _cl(6, 14, 9)
        elif m == "scalping":
            _cl(3, 10, 5)
        return spec

    # Tambahan wajar: ADX length lebih pendek di mode cepat
    if ind_name == "ADX" and param_name == "length":
        if m == "intraday":
            _cl(8, 20, 12)
        elif m == "scalping":
            _cl(5, 16, 10)
        return spec

    # default: tidak diubah
    return spec

def default_cfg_for_mode(mode: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """
    Ambil DEFAULT_CFG lalu terapkan override default param yang peka mode.
    Saat ini: RSI.length (+ beberapa indikator umum).
    """
    m = _norm_mode(mode)
    cfg = {k: dict(v) for k, v in DEFAULT_CFG.items()}

    # Apply contoh yang diminta (RSI.length): 14 / 9 / 5
    if "RSI" in cfg:
        if m == "intraday":
            cfg["RSI"]["length"] = 9
        elif m == "scalping":
            cfg["RSI"]["length"] = 5
        else:
            cfg["RSI"]["length"] = 14
    # (opsional) konsistenkan StochRSI & ADX seperti pada sensitivity
    if "StochRSI" in cfg:
        if m == "intraday":
            cfg["StochRSI"].update({"rsi_len": 9, "stoch_len": 9})
        elif m == "scalping":
            cfg["StochRSI"].update({"rsi_len": 5, "stoch_len": 5})
    if "ADX" in cfg:
        if m == "intraday":
            cfg["ADX"]["length"] = 12
        elif m == "scalping":
            cfg["ADX"]["length"] = 10
    return cfg

# ============================================================
# Core indicators (building blocks)
# ============================================================

def ema(close: pd.Series, n: int) -> pd.Series:
    n = int(max(1, n))
    return close.ewm(span=n, adjust=False, min_periods=max(5, n // 2)).mean()

def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    n = int(max(2, n))
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    roll_up = up.ewm(alpha=1 / n, adjust=False, min_periods=max(5, n // 2)).mean()
    roll_dn = dn.ewm(alpha=1 / n, adjust=False, min_periods=max(5, n // 2)).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = roll_up / roll_dn.replace(0.0, np.nan)
        r = 100.0 - (100.0 / (1.0 + rs))
    return _clip_series(r).fillna(50.0)

def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    n = int(max(1, n))
    tr1 = (high - low).abs()
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()

def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    n = int(max(2, n))
    up_move = high.diff()
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = (high - low).abs()
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_ = tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()

    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr_
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr_

    with np.errstate(divide="ignore", invalid="ignore"):
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx_ = dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return _clip_series(adx_)

def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=max(1, signal), adjust=False).mean()
    hist = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "macd_signal": signal_line, "macd_hist": hist}, index=close.index)

def bb(close: pd.Series, length: int = 20, std: float = 2.0) -> pd.DataFrame:
    length = int(max(1, length))
    mid = close.rolling(length, min_periods=max(3, length // 2)).mean()
    sd = close.rolling(length, min_periods=max(3, length // 2)).std()
    upper = mid + sd * float(std)
    lower = mid - sd * float(std)
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower}, index=close.index)

def kc(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 20, mult: float = 2.0) -> pd.DataFrame:
    mid = ema(close, length)
    rng = atr(high, low, close, length)
    upper = mid + rng * float(mult)
    lower = mid - rng * float(mult)
    return pd.DataFrame({"kc_mid": mid, "kc_upper": upper, "kc_lower": lower}, index=close.index)

def supertrend(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 10, mult: float = 3.0) -> pd.DataFrame:
    """
    Implementasi sederhana namun stabil.
    """
    atr_ = atr(high, low, close, length)
    hl2 = (high + low) / 2.0
    upperband = hl2 + mult * atr_
    lowerband = hl2 - mult * atr_

    n = len(close)
    st = np.full(n, np.nan, dtype="float64")
    tr = np.ones(n, dtype="int64")  # 1 up, -1 down

    c = close.to_numpy(dtype="float64", na_value=np.nan)
    up = upperband.to_numpy(dtype="float64", na_value=np.nan)
    lo = lowerband.to_numpy(dtype="float64", na_value=np.nan)

    for i in range(n):
        if i == 0 or np.isnan(st[i-1]):
            if np.isnan(c[i]) or np.isnan(up[i]) or np.isnan(lo[i]):
                continue
            st[i] = lo[i] if c[i] > up[i] else up[i]
            tr[i] = 1 if c[i] > up[i] else -1
            continue

        prev = st[i-1]
        if np.isnan(prev) or np.isnan(c[i]) or np.isnan(up[i]) or np.isnan(lo[i]):
            st[i] = prev
            tr[i] = tr[i-1]
            continue

        if c[i] > prev:
            tr[i] = 1
            st[i] = max(lo[i], prev)
        else:
            tr[i] = -1
            st[i] = min(up[i], prev)

    out = pd.DataFrame({"supertrend": st, "supertrend_trend": tr}, index=close.index)
    return out

def hma(close: pd.Series, length: int = 20) -> pd.Series:
    length = int(max(2, length))
    wma1 = _wma(close, length // 2)
    wma2 = _wma(close, length)
    raw = 2.0 * wma1 - wma2
    return _wma(raw, int(np.sqrt(length)))

def stochrsi(close: pd.Series, rsi_len: int = 14, stoch_len: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> pd.DataFrame:
    r = rsi(close, rsi_len)
    ll = r.rolling(stoch_len, min_periods=max(2, stoch_len // 2)).min()
    hh = r.rolling(stoch_len, min_periods=max(2, stoch_len // 2)).max()
    with np.errstate(divide="ignore", invalid="ignore"):
        stoch = (r - ll) / (hh - ll).replace(0.0, np.nan)
    k = stoch.rolling(max(1, smooth_k)).mean() * 100.0
    d = k.rolling(max(1, smooth_d)).mean()
    return pd.DataFrame({"stochrsi_k": k, "stochrsi_d": d}, index=close.index)

def tsi(close: pd.Series, r: int = 25, s: int = 13) -> pd.Series:
    m = close.diff()
    m1 = m.ewm(span=max(1, r), adjust=False).mean().ewm(span=max(1, s), adjust=False).mean()
    a1 = m.abs().ewm(span=max(1, r), adjust=False).mean().ewm(span=max(1, s), adjust=False).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (m1 / a1.replace(0.0, np.nan) * 100.0)
    return _clip_series(out)

def cmo(close: pd.Series, length: int = 14) -> pd.Series:
    length = int(max(2, length))
    diff = close.diff()
    up = diff.clip(lower=0.0)
    dn = (-diff).clip(lower=0.0)
    s_up = up.rolling(length, min_periods=max(2, length // 2)).sum()
    s_dn = dn.rolling(length, min_periods=max(2, length // 2)).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = ((s_up - s_dn) / (s_up + s_dn).replace(0.0, np.nan) * 100.0)
    return _clip_series(out)

def obv_slope(close: pd.Series, volume: pd.Series, win: int = 20) -> pd.Series:
    win = int(max(1, win))
    sign = np.sign(close.diff().fillna(0.0))
    obv = (sign * volume.fillna(0.0)).cumsum()
    slope = (obv - obv.shift(win)) / max(1, win)
    return _clip_series(slope)

def vwap_bands(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, length: int = 20, mult: float = 2.0) -> pd.DataFrame:
    length = int(max(1, length))
    pv = close * volume
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = (pv.rolling(length, min_periods=max(3, length // 2)).sum() /
                volume.rolling(length, min_periods=max(3, length // 2)).sum())
    dev = (close - vwap).rolling(length, min_periods=max(3, length // 2)).std()
    upper = vwap + dev * float(mult)
    lower = vwap - dev * float(mult)
    out = pd.DataFrame({"vwap": vwap, "vwap_upper": upper, "vwap_lower": lower}, index=close.index)
    return out.replace([np.inf, -np.inf], np.nan)

def nr7(high: pd.Series, low: pd.Series) -> pd.Series:
    rng = (high - low).abs()
    rn = rng.rolling(7, min_periods=4).min()
    return (rng <= rn).astype(int)

def donchian(high: pd.Series, low: pd.Series, length: int = 20) -> pd.DataFrame:
    length = int(max(1, length))
    upper = high.rolling(length, min_periods=max(2, length // 2)).max()
    lower = low.rolling(length, min_periods=max(2, length // 2)).min()
    mid = (upper + lower) / 2.0
    return pd.DataFrame({"donch_upper": upper, "donch_mid": mid, "donch_lower": lower}, index=high.index)

# ============================================================
# Wrappers "compute_*" → mengembalikan DataFrame kecil
# ============================================================

def compute_EMA(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["close"]):
        return pd.DataFrame(index=df.index)
    fast = int(cfg.get("fast", 20))
    slow = int(cfg.get("slow", 50))
    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema(df["close"], fast)
    out["ema_slow"] = ema(df["close"], slow)
    return out

def compute_RSI(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["close"]):
        return pd.DataFrame(index=df.index)
    n = int(cfg.get("length", 14))
    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi(df["close"], n)
    return out

def compute_MACD(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["close"]):
        return pd.DataFrame(index=df.index)
    fast = int(cfg.get("fast", 12))
    slow = int(cfg.get("slow", 26))
    signal_len = int(cfg.get("signal", 9))
    return macd(df["close"], fast, slow, signal_len)

def compute_ADX(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["high", "low", "close"]):
        return pd.DataFrame(index=df.index)
    n = int(cfg.get("length", 14))
    out = pd.DataFrame(index=df.index)
    out["adx"] = adx(df["high"], df["low"], df["close"], n)
    return out

def compute_ATR(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Menghasilkan dua kolom:
      - atr      : nilai ATR absolut
      - atr_pct  : ATR sebagai % dari close (= ATR/close*100)
    """
    df = _ensure_index(df)
    if not _require_cols(df, ["high", "low", "close"]):
        return pd.DataFrame(index=df.index)
    n = int(cfg.get("length", 14))
    out = pd.DataFrame(index=df.index)
    out["atr"] = atr(df["high"], df["low"], df["close"], n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["atr_pct"] = (out["atr"] / df["close"]) * 100.0
    out["atr_pct"] = out["atr_pct"].replace([np.inf, -np.inf], np.nan)
    return out

def compute_BB(df: pd.DataFrame, cfg: Dict[str, Any]) -> pdDataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["close"]):
        return pd.DataFrame(index=df.index)
    length = int(cfg.get("length", 20))
    std = float(cfg.get("std", 2.0))
    return bb(df["close"], length, std)

def compute_KC(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["high", "low", "close"]):
        return pd.DataFrame(index=df.index)
    length = int(cfg.get("length", 20))
    mult = float(cfg.get("mult", 2.0))
    return kc(df["high"], df["low"], df["close"], length, mult)

def compute_Supertrend(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["high", "low", "close"]):
        return pd.DataFrame(index=df.index)
    length = int(cfg.get("length", 10))
    mult = float(cfg.get("mult", 3.0))
    return supertrend(df["high"], df["low"], df["close"], length, mult)

def compute_HMA(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["close"]):
        return pd.DataFrame(index=df.index)
    length = int(cfg.get("length", 20))
    out = pd.DataFrame(index=df.index)
    out["hma"] = hma(df["close"], length)
    return out

def compute_StochRSI(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["close"]):
        return pd.DataFrame(index=df.index)
    rsilen = int(cfg.get("rsi_len", 14))
    stlen = int(cfg.get("stoch_len", 14))
    k = int(cfg.get("smooth_k", 3))
    d = int(cfg.get("smooth_d", 3))
    return stochrsi(df["close"], rsilen, stlen, k, d)

def compute_TSI(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["close"]):
        return pd.DataFrame(index=df.index)
    r_ = int(cfg.get("r", 25))
    s_ = int(cfg.get("s", 13))
    out = pd.DataFrame(index=df.index)
    out["tsi"] = tsi(df["close"], r_, s_)
    return out

def compute_CMO(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["close"]):
        return pd.DataFrame(index=df.index)
    length = int(cfg.get("length", 14))
    out = pd.DataFrame(index=df.index)
    out["cmo"] = cmo(df["close"], length)
    return out

def compute_OBV_Slope(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["close", "volume"]):
        return pd.DataFrame(index=df.index)
    win = int(cfg.get("win", 20))
    out = pd.DataFrame(index=df.index)
    out["obv_slope"] = obv_slope(df["close"], df["volume"], win)
    return out

def compute_VWAP_Bands(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["high", "low", "close", "volume"]):
        return pd.DataFrame(index=df.index)
    length = int(cfg.get("length", 20))
    mult = float(cfg.get("mult", 2.0))
    return vwap_bands(df["high"], df["low"], df["close"], df["volume"], length, mult)

def compute_NR7(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["high", "low"]):
        return pd.DataFrame(index=df.index)
    out = pd.DataFrame(index=df.index)
    out["nr7"] = nr7(df["high"], df["low"])
    return out

def compute_Donchian(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    df = _ensure_index(df)
    if not _require_cols(df, ["high", "low"]):
        return pd.DataFrame(index=df.index)
    length = int(cfg.get("length", 20))
    return donchian(df["high"], df["low"], length)

# ============================================================
# Registry & Feature Builder
# ============================================================

REGISTRY: Dict[str, Callable[[pd.DataFrame, Dict[str, Any]], pd.DataFrame]] = {
    "EMA": compute_EMA,
    "RSI": compute_RSI,
    "MACD": compute_MACD,
    "ADX": compute_ADX,
    "ATR": compute_ATR,  # <== menyertakan 'atr' dan 'atr_pct'
    "BB": compute_BB,
    "KC": compute_KC,
    "Supertrend": compute_Supertrend,
    "HMA": compute_HMA,
    "StochRSI": compute_StochRSI,
    "TSI": compute_TSI,
    "CMO": compute_CMO,
    "OBV_Slope": compute_OBV_Slope,
    "VWAP_Bands": compute_VWAP_Bands,
    "NR7": compute_NR7,
    "Donchian": compute_Donchian,
}

DEFAULT_CFG: Dict[str, Dict[str, Any]] = {
    "EMA": {"fast": 20, "slow": 50},
    "RSI": {"length": 14},
    "MACD": {"fast": 12, "slow": 26, "signal": 9},
    "ADX": {"length": 14},
    "ATR": {"length": 14},
    "BB": {"length": 20, "std": 2.0},
    "KC": {"length": 20, "mult": 2.0},
    "Supertrend": {"length": 10, "mult": 3.0},
    "HMA": {"length": 20},
    "StochRSI": {"rsi_len": 14, "stoch_len": 14, "smooth_k": 3, "smooth_d": 3},
    "TSI": {"r": 25, "s": 13},
    "CMO": {"length": 14},
    "OBV_Slope": {"win": 20},
    "VWAP_Bands": {"length": 20, "mult": 2.0},
    "Donchian": {"length": 20},
    "NR7": {},
}

def build_features(
        df: pd.DataFrame,
        indicator_cfg_map: Dict[str, Dict[str, Any]],
        *,
        required: Optional[Set[str]] = None,  # ← NEW: subset kolom yang benar-benar dibutuhkan
) -> pd.DataFrame:
    """
    Hitung fitur berdasarkan indicator_cfg_map (nama->cfg). Hanya indikator yang ada di map yang dihitung.
    Aman jika sebagian besar kosong. Mengembalikan DataFrame kolom fitur.
    - Konsisten dengan engine.py: ekspektasi kolom sbb jika dihitung:
        ema_fast, ema_slow, rsi, adx, atr, atr_pct, bb_*, kc_*, dst.
    - Jika 'required' diberikan, builder indikator akan di-skip bila seluruh outputnya tidak dibutuhkan.
    """
    df = _ensure_index(df)
    if df.empty or indicator_cfg_map is None:
        return pd.DataFrame(index=df.index)

    parts: List[pd.DataFrame] = []
    for name, cfg in indicator_cfg_map.items():
        fn = REGISTRY.get(name)
        if not fn:
            continue

        # NEW: fast-skip bila tidak ada kolom output indikator ini yang dibutuhkan
        if required is not None and len(required) > 0:
            outs = output_cols_of(name)
            if outs and outs.isdisjoint(required):
                continue

        try:
            part = fn(df, cfg or {})
            if part is not None and not part.empty:
                # Jika 'required' disediakan, boleh subset kolom hasil untuk mengurangi memory
                if required is not None and len(required) > 0:
                    keep_cols = [c for c in part.columns if c in required]
                    if keep_cols:
                        part = part[keep_cols]
                    else:
                        continue
                parts.append(part)
        except Exception:
            # fail-soft: skip indikator yang error
            continue

    if not parts:
        return pd.DataFrame(index=df.index)

    out = pd.concat(parts, axis=1)
    out.index = df.index
    out = out.replace([np.inf, -np.inf], np.nan)
    return out

# === Auto search-space builder (untuk WFO) ===

AUTO_SPACE_TRADE_BEHAVIOR = {
    "tp_atr":   {"type": "float", "low": 1.0,  "high": 2.5},
    "sl_atr":   {"type": "float", "low": 0.8,  "high": 1.8},
    "max_hold": {"type": "int",   "low": 10,   "high": 40, "step": 1},
}
# NEW: percent-based knobs supaya Optuna bisa mengeksplor tp_mode='percent'
AUTO_SPACE_TRADE_BEHAVIOR_PERCENT = {
    "tp_pct":   {"type": "float", "low": 0.01, "high": 0.08},
    "sl_pct":   {"type": "float", "low": 0.005,"high": 0.05},
}

def _catalog_param_to_space(spec: dict) -> dict:
    """
    Konversi definisi param dari CATALOG -> format Optuna space:
      {"type": "int"/"float", "low": ..., "high": ..., "step"?: int}
    """
    t = (spec or {}).get("type", "float").lower()
    lo = spec.get("min", spec.get("low", 0))
    hi = spec.get("max", spec.get("high", 1))
    step = spec.get("step", None)
    out = {"type": "float", "low": float(lo), "high": float(hi)}
    if t == "int":
        out["type"] = "int"
        if step:
            out["step"] = int(step)
    return out

# ----------------------------
# NEW: Builder per-grup 0/1
# ----------------------------

GROUP_KEYS = ["trend", "momentum", "strength", "volume", "channel", "volatility"]

def _build_choice_key(group: str) -> str:
    return f"{group}.choice"

def build_grouped_search_space(selected_by_group: Dict[str, List[str]], *, mode: Optional[str] = None) -> dict:
    """
    Bangun search space per-grup (0/1) dari pilihan UI (multi-select per grup).
    - Untuk tiap grup: buat "<group>.choice" categorical berisi ["None"] + opsi dari UI (filter yang valid di CATALOG).
    - Untuk tiap indikator yang mungkin dipilih: tambahkan spec param dengan metadata
      'when': { "<group>.choice": "<IndicatorName>" } -> untuk conditional sampling di core.suggest_params.
    - Tambahkan trade behavior (tp_atr/sl_atr/max_hold) + knob percent (tp_pct/sl_pct).
      (Knob 'tp_mode' & Stage-A akan di-inject otomatis oleh core._inject_stageA_and_tp)
    """
    space: dict = {}

    # 1) Kunci choice per grup
    for g in GROUP_KEYS:
        raw = _unique_preserve((selected_by_group or {}).get(g, []) or [])
        candidates = [name for name in raw if CATALOG.get(name, {}).get("group") == g]
        choices = ["None"] + _unique_preserve(candidates)
        space[_build_choice_key(g)] = {
            "type": "categorical",
            "choices": choices,
            "default": "None",
        }

    # 2) Parameter indikator bersyarat (when: { "<group>.choice": "<IND>" })
    for ind_name, meta in CATALOG.items():
        g = meta.get("group", "other")
        if g not in GROUP_KEYS:
            continue
        allowed = space.get(_build_choice_key(g), {}).get("choices", [])
        if ind_name not in allowed:
            continue

        params = (meta.get("params") or {}).items()
        for pkey, pspec in params:
            # ADJUST spec berdasar mode
            pspec_adj = _apply_mode_sensitivity(ind_name, pkey, pspec, mode)
            ss = _catalog_param_to_space(pspec_adj or {})
            dotted = f"{ind_name}.{pkey}"
            ss["when"] = {_build_choice_key(g): ind_name}
            space[dotted] = ss

    # 3) Trade behavior (selalu aktif)
    space.update(AUTO_SPACE_TRADE_BEHAVIOR)
    space.update(AUTO_SPACE_TRADE_BEHAVIOR_PERCENT)
    return space

# ------------------------------------------------------------
# Backward compatibility builder (list indikator -> space flat)
# - Jika 'selected' berupa dict (per-grup), otomatis dialihkan
#   ke build_grouped_search_space.
# ------------------------------------------------------------
def build_search_space_from_indicators(selected: List[str] | Dict | None, *, mode: Optional[str] = None) -> dict:
    """
    (Backward compatible)
    - Jika 'selected' adalah dict per-grup: panggil build_grouped_search_space(selected, mode=...).
    - Jika 'selected' list nama indikator: buat space flat untuk semua param indikator tsb.
      (Dipakai oleh kode lama / fallback).
    - Tambahkan trade behavior (ATR & percent). 'tp_mode' akan di-inject di core.
    """
    if isinstance(selected, dict):
        return build_grouped_search_space(selected, mode=mode)

    # OLD path: daftar nama indikator (tanpa grup)
    base = ["EMA", "RSI", "ADX", "ATR"]
    names = list(dict.fromkeys((selected or base)))  # unique, keep order

    space: dict = {}
    for name in names:
        meta = CATALOG.get(name)
        if not meta:
            continue
        for k, spec in (meta.get("params") or {}).items():
            pspec_adj = _apply_mode_sensitivity(name, k, spec, mode)
            ss = _catalog_param_to_space(pspec_adj or {})
            dotted = f"{name}.{k}"
            space[dotted] = ss

    space.update(AUTO_SPACE_TRADE_BEHAVIOR)
    space.update(AUTO_SPACE_TRADE_BEHAVIOR_PERCENT)
    return space

# ============================================================
# NEW: Roles builder + helper subset compute
# ============================================================

def required_cols_for_group_choice(group: str, choice: Optional[str]) -> Set[str]:
    """
    Ambil required kolom untuk (group, choice). Mengembalikan set kosong jika None/"None".
    """
    ch = (choice or "").strip()
    if not ch or ch.lower() == "none":
        return set()
    return set(REQUIRED_COLS_BY_GROUP_CHOICE.get((group, ch), set()))

def infer_required_cols_from_params(params: Dict[str, Any]) -> Set[str]:
    """
    Dari params Optuna (yang memiliki "<group>.choice"), tentukan kolom fitur yang perlu dihitung.
    Tambahkan 'atr'/'atr_pct' bila 'tp_mode' == 'atr' (agar evaluasi tidak 0 trade).
    """
    req: Set[str] = set()
    for g in GROUP_KEYS:
        req |= required_cols_for_group_choice(g, params.get(f"{g}.choice"))

    # Tambahkan kolom untuk ATR bila tp_mode = 'atr'
    tp_mode = str(params.get("tp_mode", "") or "").lower()
    if tp_mode == "atr":
        req |= {"atr", "atr_pct"}

    return req

def build_roles(cfg_map: Dict[str, Any]) -> Dict[str, Any]:
    """
    Bangun struktur roles dari konfigurasi indikator.
    Mendukung dua pola:
      1) Per-grup via "<group>.choice" (preferensi utama & paling hemat komputasi)
      2) Fallback 'flat' (scan nama indikator yang ada pada cfg_map)
    Output:
      {
        "filter":  [{"name": "EMA"}, ...],
        "trigger": [{"name": "RSI"}, ...],
        "confirm": [{"name": "ADX"}, ...],
        "sizer":   {"tp_mode": "atr", "tp_atr": 1.4, "sl_atr": 0.8, "tp_pct": 0.03, "sl_pct": 0.02, "max_hold": 24},
        "logic":   {"trigger_logic": "AND", "trigger_count": 1},
        "__choices__": {"trend": "EMA", "momentum": "RSI", ...}   # opsional
      }
    """
    cfg_map = dict(cfg_map or {})
    roles: Dict[str, Any] = {"filter": [], "trigger": [], "confirm": []}

    # --- logic defaults (boleh di-override lewat cfg_map["logic"])
    logic = dict(cfg_map.get("logic") or {})
    if not isinstance(logic, dict):
        logic = {}
    logic.setdefault("trigger_logic", "AND")
    logic.setdefault("trigger_count", 1)
    roles["logic"] = logic

    # --- sizer knobs (ambil apa adanya bila ada di cfg_map)
    sizer = {
        "tp_mode": str(cfg_map.get("tp_mode", "atr")).lower(),
        "tp_atr": float(cfg_map.get("tp_atr", 1.4)),
        "sl_atr": float(cfg_map.get("sl_atr", 0.8)),
        "tp_pct": float(cfg_map.get("tp_pct", 0.03)),
        "sl_pct": float(cfg_map.get("sl_pct", 0.02)),
        "max_hold": int(cfg_map.get("max_hold", 24)),
    }
    roles["sizer"] = sizer

    # --- Path A: pilihan per-grup via *.choice
    choices_found = False
    choices_book: Dict[str, str] = {}
    for g in GROUP_KEYS:
        key = f"{g}.choice"
        ch = cfg_map.get(key)
        if ch is None:
            continue
        ch = str(ch).strip()
        if not ch or ch.lower() == "none":
            continue
        # validasi: nama harus ada di CATALOG & group sesuai
        if ch in CATALOG and CATALOG[ch].get("group") == g:
            r = role_of(ch)
            if r == "filter":
                roles["filter"].append({"name": ch})
            elif r == "trigger":
                roles["trigger"].append({"name": ch})
            elif r == "confirm":
                roles["confirm"].append({"name": ch})
            # "sizer" lewat knobs tp_mode, bukan choice
            choices_found = True
            choices_book[g] = ch
    if choices_book:
        roles["__choices__"] = choices_book

    if choices_found:
        return roles

    # --- Path B (fallback): scan nama indikator yang ada pada cfg_map
    #     Untuk menghindari terlalu banyak trigger default, gunakan preferensi urutan.
    pref_filters = ["EMA", "HMA", "Supertrend", "NR7"]
    pref_triggers = ["RSI", "MACD", "CMO", "TSI", "StochRSI", "BB", "KC", "Donchian", "VWAP_Bands"]
    pref_confirms = ["ADX", "OBV_Slope"]

    present = {k for k in cfg_map.keys() if k in CATALOG}  # hanya nama indikator valid

    for name in pref_filters:
        if name in present and role_of(name) == "filter":
            roles["filter"].append({"name": name})
            break  # cukup satu filter default (hemat)

    for name in pref_triggers:
        if name in present and role_of(name) == "trigger":
            roles["trigger"].append({"name": name})
    # Bila tidak ada trigger sama sekali, paksa RSI jika tersedia di DEFAULT_CFG
    if not roles["trigger"] and "RSI" in DEFAULT_CFG:
        roles["trigger"].append({"name": "RSI"})

    for name in pref_confirms:
        if name in present and role_of(name) == "confirm":
            roles["confirm"].append({"name": name})
            break  # cukup satu confirm default

    return roles

def infer_required_cols(roles: Dict[str, Any]) -> Set[str]:
    """
    Turunkan set kolom fitur yang diperlukan berdasarkan roles.
    - Meng-union kolom dari semua indikator pada 'filter', 'trigger', 'confirm'
    - Menambahkan 'atr'/'atr_pct' bila sizer.tp_mode == 'atr'
    """
    req: Set[str] = set()

    def _pull(lst):
        for it in (lst or []):
            nm = str((it or {}).get("name") or "").strip()
            if nm and nm in CATALOG:
                req.update(output_cols_of(nm))

    _pull(roles.get("filter"))
    _pull(roles.get("trigger"))
    _pull(roles.get("confirm"))

    sz = roles.get("sizer") or {}
    if str(sz.get("tp_mode", "") or "").lower() == "atr":
        req |= {"atr", "atr_pct"}

    return req

# ============================================================
# Optional exports
# ============================================================

__all__ = [
    "CATALOG_VERSION", "CATALOG_BUILT_AT", "CATALOG",
    "get_catalog", "ROLE_OF", "role_of", "indicators_by_role",
    "build_features",
    "build_grouped_search_space", "build_search_space_from_indicators",
    "required_cols_for_group_choice", "infer_required_cols_from_params",
    "build_roles", "infer_required_cols",
    "DEFAULT_CFG", "default_cfg_for_mode",
]
