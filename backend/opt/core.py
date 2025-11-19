# backend/opt/core.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Callable
from datetime import datetime, timedelta, timezone

import os
import math  # diperlukan untuk pembulatan/int cast di suggest_params
import pandas as pd

# ==== Evaluator resmi (adapter) ====
try:
    # Adapter yang dipanggil worker (routes/backtest.py)
    from backend.routes.backtest import wfo_evaluate_pair as _adapter_evaluate_pair  # type: ignore
    _HAS_ADAPTER = True
except Exception:
    _adapter_evaluate_pair = None  # type: ignore
    _HAS_ADAPTER = False

# ==== Engine domain (fallback jika adapter tidak ada) ====
try:
    from backend.screener.engine import (
        load_prices_df,
        compute_indicators,
        default_indicator_config,
        _apply_param_overrides,  # override params "dotted"
    )
    _HAS_ENGINE = True
except Exception:
    load_prices_df = compute_indicators = default_indicator_config = _apply_param_overrides = None  # type: ignore
    _HAS_ENGINE = False

# ==== Optional: indikator → auto search space & roles ====
try:
    from backend.screener.indicators import (
        build_search_space_from_indicators,  # type: ignore
        ROLE_OF,  # indikator → role (filter/trigger/sizer/confirm)
    )
    _HAS_SPACE_BUILDER = True
    _HAS_ROLES = True
except Exception:
    _HAS_SPACE_BUILDER = False
    _HAS_ROLES = False

# ==== DB session & optional ensure_feature_cache ====
try:
    from backend.db.session import SessionLocal  # type: ignore
except Exception:
    SessionLocal = None  # type: ignore

try:
    # Fungsi yang melakukan build/refresh feature cache dengan dukungan delta
    from backend.features.ensure_cache import ensure_feature_cache  # type: ignore
except Exception:
    ensure_feature_cache = None  # type: ignore


# =====================================================================================
# Konfigurasi
# =====================================================================================

@dataclass
class CVConfig:
    scheme: str = "rolling"
    folds: int = 4
    step_days: int = 20
    window_days: Optional[int] = None

@dataclass
class ObjectiveConfig:
    # jika None → gunakan bobot default per-mode
    weights: Optional[Dict[str, float]] = None
    dd_penalty: Optional[float] = None
    pf_bonus: float = 0.05

@dataclass
class RuntimeConfig:
    # ★ ditambah agar bisa propagasi ke engine.compute_indicators
    ensure_fetch_before_wfo: bool = True
    feature_cache_dir: Optional[str] = ".cache/optuna"
    max_workers: int = 1
    compute_subset: bool = True   # ← penting untuk subset compute
    log_every_pct: int = 5        # throttle granular progress
    # (opsional, tidak wajib ada) — jika tersedia akan dipakai untuk ensure_feature_cache
    # lookback_bars: int = 600

@dataclass
class IncrementalConfig:
    enabled: bool = True
    allow_backfill_days: int = 90
    hard_rebuild_if_catalog_major_changed: bool = True


# =====================================================================================
# Util waktu & parsing
# =====================================================================================

def _to_naive_utc(x: Optional[Any]) -> Optional[datetime]:
    """Terima 'YYYY-MM-DD' / ISO / datetime → kembalikan naive-UTC."""
    if x is None or x == "":
        return None
    if isinstance(x, datetime):
        dt = x
    else:
        s = str(x).strip()
        if "T" in s:
            s2 = s.replace("Z", "+00:00")
            dt = datetime.fromisoformat(s2)
        else:
            dt = datetime.strptime(s, "%Y-%m-%d").replace(hour=23, minute=59, second=59, microsecond=999000)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


# =====================================================================================
# Folds (rolling)
# =====================================================================================

def make_folds(*, start: Optional[str] = None, end: Optional[str] = None, cv: CVConfig = CVConfig()) -> List[Tuple[datetime, datetime]]:
    """Rolling test folds: mundur dari 'end' (atau UTC now) sepanjang step_days, dikembalikan dari lama→baru."""
    end_dt = _to_naive_utc(end) or datetime.utcnow().replace(tzinfo=None)
    step = timedelta(days=max(1, int(cv.step_days)))
    k = max(1, int(cv.folds))

    folds: List[Tuple[datetime, datetime]] = []
    cur_end = end_dt
    for _ in range(k):
        cur_start = cur_end - step
        folds.append((cur_start, cur_end))
        cur_end = cur_start
    folds.reverse()
    return folds


# =====================================================================================
# Search Space (dari indikator)
# =====================================================================================

def _inject_stageA_and_tp(space: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pastikan Stage-A keys & tp_mode ada di space:
      - trigger_count ∈ {1,2}
      - trigger_logic ∈ {"AND","OR"}
      - tp_mode ∈ {"atr","percent","bars"} (default "atr")
    """
    sp = dict(space or {})
    if "trigger_count" not in sp:
        sp["trigger_count"] = {"type": "int", "low": 1, "high": 2, "step": 1}
    if "trigger_logic" not in sp:
        sp["trigger_logic"] = {"type": "categorical", "choices": ["AND", "OR"], "default": "AND"}
    if "tp_mode" not in sp:
        sp["tp_mode"] = {"type": "categorical", "choices": ["atr", "percent", "bars"], "default": "atr"}
    return sp


def build_space_from_indicators(indicators: Optional[List[str] | Dict[str, List[str]]]) -> Dict[str, Any]:
    """
    Gunakan builder di indicators.py kalau ada; jika tidak, fallback baseline.
    - Mendukung input list (lama) maupun dict per-grup (baru).
    - Ditambah injection Stage-A knobs (trigger_count, trigger_logic) & tp_mode.
    """
    if _HAS_SPACE_BUILDER:
        try:
            base = dict(build_search_space_from_indicators(indicators))  # type: ignore
            return _inject_stageA_and_tp(base)
        except Exception:
            pass
    # Fallback sederhana (tetap sediakan trade params + Stage-A knobs)
    fallback = {
        "EMA.fast": {"type": "int", "low": 8, "high": 30, "step": 1},
        "EMA.slow": {"type": "int", "low": 20, "high": 120, "step": 1},
        "RSI.window_low": {"type": "int", "low": 35, "high": 50, "step": 1},
        "RSI.window_high": {"type": "int", "low": 60, "high": 80, "step": 1},
        "ADX.threshold": {"type": "int", "low": 12, "high": 30, "step": 1},
        "ATR.window": {"type": "int", "low": 10, "high": 30, "step": 1},
        "BB.window": {"type": "int", "low": 12, "high": 30, "step": 1},
        # trade behavior
        "tp_atr": {"type": "float", "low": 1.0, "high": 2.5},
        "sl_atr": {"type": "float", "low": 0.7, "high": 2.0},
        "max_hold": {"type": "int", "low": 5, "high": 60, "step": 1},
    }
    return _inject_stageA_and_tp(fallback)


# =====================================================================================
# Sampling & Objective
# =====================================================================================

def _spec_type(spec: Dict[str, Any]) -> str:
    try:
        return (spec or {}).get("type", "float").lower()
    except Exception:
        return "float"

def _should_enable(spec: Dict[str, Any], params: Dict[str, Any]) -> bool:
    """
    Periksa metadata conditional: spec.get("when") berupa dict {key: value, ...}.
    Parameter disample hanya jika semua kondisi terpenuhi.
    Jika tak ada 'when' → enabled.
    """
    cond = (spec or {}).get("when")
    if not cond:
        return True
    for k, v in cond.items():
        if params.get(k) != v:
            return False
    return True

def _is_choice_key(k: str) -> bool:
    # Konvensi: kunci pilihan grup berakhiran ".choice"
    return isinstance(k, str) and k.endswith(".choice")


# ---------- Normalisasi bounds aman ----------
def _norm_bounds(name: str, spec: Dict[str, Any]) -> Tuple[float, float, bool, bool]:
    """
    Kembalikan (low, high, is_int, is_log) yang sudah dipastikan valid.
    """
    t = str(spec.get("type") or "").lower()
    is_log = ("log" in t)
    is_int = (t in ("int", "int_uniform", "int-quniform", "int_loguniform", "int-loguniform"))

    lw = spec.get("low")
    hi = spec.get("high")

    def _fallback_for(nm: str) -> Tuple[float, float]:
        n = nm.lower()
        if any(k in n for k in (".length", ".len", ".window", ".period", ".slow", "length", "window", "period", "slow")):
            return 2.0, 600.0
        if any(k in n for k in (".mult", "mult", "std")):
            return 0.1, 10.0
        return 0.0, 1.0

    if lw is None or hi is None:
        d_lw, d_hi = _fallback_for(name)
        if lw is None:
            lw = d_lw
        if hi is None:
            hi = d_hi

    try:
        lw = float(lw)
    except Exception:
        lw = float(_fallback_for(name)[0])
    try:
        hi = float(hi)
    except Exception:
        hi = float(_fallback_for(name)[1])

    if is_log:
        if lw <= 0:
            lw = max(lw, 1e-6)
        if hi <= 0:
            hi = max(hi, lw * 10.0)

    if lw > hi:
        lw, hi = hi, lw

    return lw, hi, is_int, is_log


def _weighted_pick(trial, key: str, choices: List[Any], weights: List[float]) -> Any:
    """
    Pilih satu elemen dari 'choices' menurut 'weights' (sudah dinormalisasi).
    Menggunakan random variate dari trial agar terekam di Optuna.
    """
    if not choices:
        return None
    if len(choices) == 1:
        return choices[0]
    w = [max(0.0, float(x)) for x in (weights or [])]
    if len(w) != len(choices) or sum(w) <= 0:
        w = [1.0 / len(choices)] * len(choices)
    total = float(sum(w))
    cdf: List[float] = []
    acc = 0.0
    for x in w:
        acc += (x / total)
        cdf.append(acc)
    u = trial.suggest_float(f"{key}._u", 0.0, 1.0)
    for i, cut in enumerate(cdf):
        if u < cut:
            return choices[i]
    return choices[-1]


def _is_trigger_indicator(name: str) -> bool:
    if not _HAS_ROLES:
        # Tanpa ROLE_OF, asumsikan beberapa nama umum sebagai trigger
        return str(name) in {"RSI", "CMO", "StochRSI", "MACD", "TSI", "BB", "KC", "Donchian", "VWAP_Bands"}
    return (ROLE_OF.get(str(name)) == "trigger")


def _ensure_min_one_trigger_after_pass1(
        *,
        trial,
        params: Dict[str, Any],
        space_meta: Dict[str, Any],
) -> None:
    """
    Pastikan sedikitnya ada satu trigger aktif dari *.choice.
    """
    trigger_cnt = 0
    for key, val in params.items():
        if _is_choice_key(key):
            name = params.get(key)
            if name and name != "None" and _is_trigger_indicator(name):
                trigger_cnt += 1

    if trigger_cnt >= 1:
        return  # sudah aman

    candidates: List[Tuple[str, List[str]]] = []
    for key, spec in (space_meta or {}).items():
        if not _is_choice_key(key):
            continue
        opts = list((spec or {}).get("choices") or [])
        trig_opts = [o for o in opts if o != "None" and _is_trigger_indicator(o)]
        if trig_opts:
            candidates.append((key, trig_opts))

    if not candidates:
        return

    g_idx = trial.suggest_int("._force_trigger_group_idx", 0, len(candidates) - 1, step=1)
    g_key, trig_opts = candidates[g_idx]
    if len(trig_opts) == 1:
        chosen = trig_opts[0]
    else:
        c_idx = trial.suggest_int(f"{g_key}._force_trigger_idx", 0, len(trig_opts) - 1, step=1)
        chosen = trig_opts[c_idx]

    params[g_key] = chosen  # enforce 1 trigger aktif


def _fallback_tp_mode_if_needed(params: Dict[str, Any]) -> None:
    """
    Jika tp_mode='atr' tetapi group volatility.choice != 'ATR' → paksa jadi 'percent'.
    Jika tp_mode tidak ada: default 'atr' jika ATR aktif, else 'percent'.
    """
    # deteksi ATR aktif
    atr_active = False
    for k, v in params.items():
        if _is_choice_key(k) and k.startswith("volatility.") and v == "ATR":
            atr_active = True
            break

    cur = params.get("tp_mode")
    if cur is None:
        params["tp_mode"] = "atr" if atr_active else "percent"
        return

    if str(cur) == "atr" and not atr_active:
        params["tp_mode"] = "percent"


def suggest_params(trial, space_meta: Dict[str, Any], exploration: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Sampling parameter robust dari space_meta:
      1) *.choice (ε-greedy + priors) → ENFORCE ≥1 trigger
      2) Parameter lain yang 'when'-dependent
      3) Fallback tp_mode bila perlu
    """
    if space_meta is None:
        space_meta = {}
    else:
        space_meta = dict(space_meta)
    space_meta = _inject_stageA_and_tp(space_meta)

    params: Dict[str, Any] = {}

    # Bias eksplorasi untuk *.choice
    eps_choice: Optional[float] = None
    priors: Dict[str, Dict[str, float]] = {}
    if isinstance(exploration, dict):
        try:
            val = exploration.get("eps_choice", None)
            if val is not None:
                eps_choice = float(val)
                if not (0.0 <= eps_choice <= 1.0):
                    eps_choice = None
        except Exception:
            eps_choice = None
        pr = exploration.get("priors")
        if isinstance(pr, dict):
            priors = {str(g): {str(n): float(w) for n, w in (mp or {}).items()} for g, mp in pr.items()}

    def _sample_choice_with_bias(key: str, spec: Dict[str, Any]) -> Any:
        choices = list(spec.get("choices") or [])
        if not choices:
            return spec.get("default")
        group = key.split(".", 1)[0] if "." in key else key
        prior_map = priors.get(group, {})
        weights = [float(prior_map.get(str(nm), 0.0)) for nm in choices]
        if sum(weights) <= 0:
            weights = [1.0] * len(choices)
        if eps_choice is not None:
            uniform = [1.0] * len(choices)
            sw = float(sum(weights))
            su = float(sum(uniform))
            wn = [w / sw for w in weights]
            un = [x / su for x in uniform]
            mix = [(1.0 - eps_choice) * p + eps_choice * u for p, u in zip(wn, un)]
            return _weighted_pick(trial, key, choices, mix)
        return _weighted_pick(trial, key, choices, weights)

    # -------- PASS 1: pilih semua *.choice lebih dulu --------
    for name, spec in (space_meta or {}).items():
        if not isinstance(spec, dict):
            continue
        t = _spec_type(spec)
        if t in ("choice", "categorical") or _is_choice_key(name):
            choices = list(spec.get("choices") or [])
            if not choices:
                params[name] = spec.get("default", None)
            else:
                if eps_choice is not None or priors:
                    params[name] = _sample_choice_with_bias(name, spec)
                else:
                    params[name] = trial.suggest_categorical(name, choices)

    # -------- ENFORCE: minimal ≥1 trigger aktif --------
    _ensure_min_one_trigger_after_pass1(trial=trial, params=params, space_meta=space_meta)

    # -------- PASS 2: parameter selain *.choice (menghormati 'when') --------
    for name, spec in (space_meta or {}).items():
        if not isinstance(spec, dict):
            continue
        t = _spec_type(spec)

        # sudah di-pass 1
        if t in ("choice", "categorical") or _is_choice_key(name):
            continue

        # fixed
        if t == "fixed":
            params[name] = spec.get("value")
            continue

        # conditional 'when'
        if not _should_enable(spec, params):
            continue

        # numeric family
        lw, hi, is_int, is_log = _norm_bounds(name, spec)
        step = spec.get("step")

        if is_int or t in ("int", "int_uniform", "int-quniform"):
            lo_i = int(math.floor(lw))
            hi_i = int(math.ceil(hi))
            if step is not None:
                try:
                    q = int(step); q = max(1, q)
                except Exception:
                    q = 1
                params[name] = trial.suggest_int(name, lo_i, hi_i, step=q)
            else:
                params[name] = trial.suggest_int(name, lo_i, hi_i)
            continue

        if t in ("loguniform", "float_loguniform", "log-uniform", "float-loguniform") or is_log:
            params[name] = trial.suggest_float(name, lw, hi, log=True)
            continue

        # float uniform (opsional quantized)
        if step is not None:
            try:
                qf = float(step); qf = max(qf, 1e-12)
            except Exception:
                qf = None
            if qf and qf > 0:
                params[name] = trial.suggest_float(name, lw, hi, step=qf)
            else:
                params[name] = trial.suggest_float(name, lw, hi)
        else:
            params[name] = trial.suggest_float(name, lw, hi)

    # ------------- Constraint sederhana -------------
    # EMA.fast ≤ EMA.slow
    if "EMA.fast" in params and "EMA.slow" in params and params["EMA.fast"] > params["EMA.slow"]:
        params["EMA.fast"], params["EMA.slow"] = params["EMA.slow"], params["EMA.fast"]

    # RSI.window_low ≤ RSI.window_high
    if "RSI.window_low" in params and "RSI.window_high" in params:
        _lw = int(params["RSI.window_low"])
        _hi = int(params["RSI.window_high"])
        if _lw > _hi:
            params["RSI.window_low"], params["RSI.window_high"] = _hi, _lw

    # Fallback tp_mode jika ATR tidak aktif
    _fallback_tp_mode_if_needed(params)

    return params


# ===== Mode-aware defaults =====

def _default_weights_for_mode(mode: str) -> Dict[str, float]:
    """
    Bobot objective default bila ObjectiveConfig.weights tidak diisi.
    - swing   : fokus R/R, lalu winrate
    - intraday: fokus winrate, lalu R/R
    - scalping: seimbang winrate & stabilitas
    """
    m = (mode or "swing").lower()
    if m == "intraday":
        return {"avg_rr": 0.35, "winrate": 0.55, "stability": 0.10}
    if m in ("scalp", "scalping"):
        return {"avg_rr": 0.25, "winrate": 0.50, "stability": 0.25}
    return {"avg_rr": 0.55, "winrate": 0.35, "stability": 0.10}


def _default_trials_for_mode(mode: str) -> int:
    """
    Default n_trials jika tidak diberikan di 'search':
    - swing   : 180 (lebih eksploratif)
    - intraday: 140
    - scalping: 100 (lebih ringan/cepat)
    """
    m = (mode or "swing").lower()
    if m == "intraday":
        return 140
    if m in ("scalp", "scalping"):
        return 100
    return 180


def objective(
        mets: List[Dict[str, Any]],
        *,
        mode: Optional[str] = None,                # ★ NEW: gunakan untuk fallback bobot
        weights: Optional[Dict[str, float]] = None,
        dd_penalty: Optional[float],
        pf_bonus: float = 0.05,
        # ★ NEW: penalti ringan untuk jumlah trade terlalu sedikit
        min_trades: Optional[int] = None,
        min_trades_penalty: float = 0.07,
) -> float:
    """
    Skor komposit lintas folds (mode-aware):
      score = w_rr*avg_rr + w_wr*winrate + w_stab*stability − (dd_penalty*max_dd) + pf_bonus*max(0,pf−1)
    Guard:
      - Jika total ntrades = 0 → 0.
      - Jika total ntrades < min_trades → score -= min_trades_penalty.
    """
    if not mets:
        return 0.0

    total_tr = sum(int(m.get("ntrades", 0)) for m in mets)
    if total_tr == 0:
        return 0.0

    n = float(len(mets))
    avg_rr = sum(float(m.get("avg_rr", 0.0)) for m in mets) / n
    winrate = sum(float(m.get("win_rate", m.get("winrate", 0.0))) for m in mets) / n
    pf = sum(float(m.get("pf", 0.0)) for m in mets) / n
    max_dd = max(float(m.get("max_dd", 0.0)) for m in mets)
    stability = sum(float(m.get("stability", 1.0 / (1.0 + max(0.0, float(m.get("max_dd", 0.0)))))) for m in mets) / n

    eff_w = (weights or _default_weights_for_mode(mode or "swing"))
    score = (eff_w.get("avg_rr", 0.5) * avg_rr) + (eff_w.get("winrate", 0.4) * winrate) + (eff_w.get("stability", 0.1) * stability)

    if dd_penalty is not None:
        score -= float(dd_penalty) * max(0.0, max_dd)
    if pf > 1.0:
        score += pf_bonus * (pf - 1.0)

    if (min_trades is not None) and (total_tr < int(min_trades)):
        score -= float(min_trades_penalty)

    return float(score)


# =====================================================================================
# Evaluasi 1 pair (adapter → fallback engine)
# =====================================================================================

def _flatten_metrics_from_adapter(resp: Dict[str, Any]) -> Dict[str, Any]:
    """Terima output adapter (bisa {ok, metrics:{...}} atau langsung metrics) → kembalikan dict datar."""
    if not isinstance(resp, dict):
        return {}
    if "metrics" in resp and isinstance(resp["metrics"], dict):
        m = resp["metrics"]
    else:
        m = resp
    return {
        "pf": float(m.get("pf", m.get("profit_factor", 0.0))),
        "win_rate": float(m.get("win_rate", m.get("winrate", 0.0))),
        "max_dd": float(m.get("max_dd", 0.0)),
        "avg_rr": float(m.get("avg_rr", 0.0)),
        "ntrades": int(m.get("ntrades", m.get("total_trades", 0))),
    }

def evaluate_pair(
        *,
        db,
        symbol: str,
        interval: str,
        params: Dict[str, Any],
        start_ts: Optional[Any],
        end_ts: Optional[Any],
        mode: str = "swing",
        # ★ NEW:
        runtime: Optional[RuntimeConfig] = None,
        run_id: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluator real untuk 1 window [start..end].
    - Prioritas pakai adapter `backend.routes.backtest.wfo_evaluate_pair`; jika tidak ada, fallback ke engine.
    """
    st = _to_naive_utc(start_ts)  # naive UTC
    et = _to_naive_utc(end_ts)    # naive UTC

    # ===== Jalur utama (adapter) =====
    if _HAS_ADAPTER and _adapter_evaluate_pair is not None:
        start_d = st.date() if st else None
        end_d = et.date() if et else None
        try:
            resp = _adapter_evaluate_pair(
                db=db,
                symbol=symbol,
                interval=interval,
                mode=mode,
                params=params,
                start_ts=start_d,
                end_ts=end_d,
            )
            return _flatten_metrics_from_adapter(resp)
        except Exception:
            pass  # jatuh ke fallback di bawah

    # ===== Fallback (engine langsung) =====
    if not _HAS_ENGINE:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    # Load end_date + lookback konservatif (dinamis berdasar EMA.slow)
    ema_slow = int(params.get("EMA.slow", 50))
    lookback = int(max(400, ema_slow * 6))
    end_str = et.date().isoformat() if et is not None else None

    df = load_prices_df(db, symbol, interval, end_date=end_str, lookback_bars=lookback)  # type: ignore
    if df is None or df.empty or len(df) < 60:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    # Build indikator + override
    icfg = default_indicator_config()  # type: ignore
    icfg = _apply_param_overrides(icfg, params)  # type: ignore

    # Fitur — hormati subset compute bila ada
    compute_subset_flag = bool(getattr(runtime, "compute_subset", True)) if runtime is not None else True
    cache_ctx = {"symbol": symbol, "interval": interval, "run_id": run_id or ""}
    try:
        df_feat = compute_indicators(df, icfg, compute_subset=compute_subset_flag, cache_ctx=cache_ctx)  # type: ignore
    except TypeError:
        # kompat lama: signature compute_indicators(df, cfg) saja
        df_feat = compute_indicators(df, icfg)  # type: ignore

    if df_feat is None or df_feat.empty:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    # === FIX TZ MISMATCH: selaraskan st/et dengan TZ index df_feat ===
    if isinstance(df_feat.index, pd.DatetimeIndex):
        if df_feat.index.tz is not None:
            st_loc = pd.Timestamp(st, tz="UTC").tz_convert(df_feat.index.tz) if st is not None else None
            et_loc = pd.Timestamp(et, tz="UTC").tz_convert(df_feat.index.tz) if et is not None else None
        else:
            st_loc, et_loc = st, et
    else:
        st_loc, et_loc = st, et

    if st_loc is not None:
        try:
            df_feat = df_feat[df_feat.index >= st_loc]
        except Exception:
            if isinstance(df_feat.index, pd.DatetimeIndex) and df_feat.index.tz is not None:
                df_feat = df_feat.tz_convert("UTC").tz_localize(None)
                df_feat = df_feat[df_feat.index >= st]
            else:
                raise
    if et_loc is not None:
        try:
            df_feat = df_feat[df_feat.index <= et_loc]
        except Exception:
            if isinstance(df_feat.index, pd.DatetimeIndex) and df_feat.index.tz is not None:
                df_feat = df_feat.tz_convert("UTC").tz_localize(None)
                df_feat = df_feat[df_feat.index <= et]
            else:
                raise

    if df_feat is None or df_feat.empty or len(df_feat) < 30:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    # ---------- Fallback evaluator yang respect tp_mode ----------
    try:
        from backend.routes.backtest import _generate_signals_simple, _eval_trade_generic  # type: ignore
    except Exception:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    tp_mode = str(params.get("tp_mode", "atr")).lower()
    base_cols = ["open", "high", "low", "close", "volume", "ema_fast", "ema_slow", "rsi", "adx"]
    cols_want = list(base_cols)
    if tp_mode == "atr":
        cols_want.append("atr")

    def _build_arr(df_features: pd.DataFrame) -> Optional[Dict[str, Any]]:
        arr = {c: df_features[c].to_numpy() for c in df_features.columns if c in cols_want}
        for req in ("open", "high", "low", "close"):
            if req not in arr:
                return None
        for req in ("ema_fast", "ema_slow", "rsi", "adx"):
            if req not in arr:
                return None
        if tp_mode == "atr" and "atr" not in arr:
            return None
        return arr

    arr = _build_arr(df_feat)

    if arr is None and compute_subset_flag:
        try:
            df_feat_full = compute_indicators(df, icfg, compute_subset=False, cache_ctx=cache_ctx)  # type: ignore
        except TypeError:
            df_feat_full = compute_indicators(df, icfg)  # type: ignore
        if df_feat_full is not None and not df_feat_full.empty:
            df_feat_full = df_feat_full[(df_feat_full.index >= (st_loc or df_feat_full.index.min()))
                                        & (df_feat_full.index <= (et_loc or df_feat_full.index.max()))]
            arr = _build_arr(df_feat_full)

    if arr is None:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    try:
        sig = _generate_signals_simple(arr, params)
    except Exception:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}

    tparams: Dict[str, Any] = {}
    for k in ("tp_mode", "tp_atr", "sl_atr", "tp_pct", "sl_pct", "max_hold"):
        if k in params:
            tparams[k] = params[k]

    try:
        summ = _eval_trade_generic(arr, sig, **tparams)
        return {
            "pf": float(summ.get("pf", 0.0)),
            "win_rate": float(summ.get("win_rate", summ.get("winrate", 0.0))),
            "max_dd": float(summ.get("max_dd", 0.0)),
            "avg_rr": float(summ.get("avg_rr", 0.0)),
            "ntrades": int(summ.get("ntrades", 0)),
        }
    except Exception:
        return {"pf": 0.0, "win_rate": 0.0, "max_dd": 0.0, "avg_rr": 0.0, "ntrades": 0}


# =====================================================================================
# Optuna runner per pair (study)
# =====================================================================================

def run_pair_study(
        *,
        session_factory: Callable[[], Any],
        run_id: str,
        symbol: str,
        interval: str,
        cv: CVConfig,
        end: Optional[str],
        space_meta: Dict[str, Any],
        objective_cfg: ObjectiveConfig,
        search: Dict[str, Any],
        storage_dir: str = ".cache/optuna",
        on_trial_update: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_best_update: Optional[Callable[[Dict[str, Any]], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
        # granular progress
        on_fold_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        log_every_pct: int = 5,
        mode: str = "swing",
        prefetch_cb: Optional[Callable[[], None]] = None,
        # ★ NEW:
        runtime: Optional[RuntimeConfig] = None,
        incremental: Optional[IncrementalConfig | Dict[str, Any] | bool] = None,
        **_ignored,  # serap keyword tak dikenal agar future-proof
) -> Dict[str, Any]:
    """
    Jalankan Optuna study untuk satu (symbol, interval).
    - Default `n_trials` kini **mode-aware** bila tidak disuplai di `search`.
    - Objective bobot default juga **mode-aware** bila `ObjectiveConfig.weights` kosong.
    - ★ NEW: Mendukung `incremental` dan menjalankan ensure feature cache (delta) sebelum study.
    """
    import optuna
    import math as _m

    # === PRE-ENSURE FEATURE CACHE (delta) — opsional & aman jika modul tidak ada ===
    try:
        if ensure_feature_cache is not None and SessionLocal is not None:
            # normalisasi incremental config
            inc_cfg: Optional[Dict[str, Any]] = None
            if isinstance(incremental, dict):
                inc_cfg = dict(incremental)
            elif isinstance(incremental, IncrementalConfig):
                inc_cfg = {
                    "enabled": bool(getattr(incremental, "enabled", True)),
                    "allow_backfill_days": int(getattr(incremental, "allow_backfill_days", 90)),
                    "hard_rebuild_if_catalog_major_changed": bool(
                        getattr(incremental, "hard_rebuild_if_catalog_major_changed", True)
                    ),
                }
            elif isinstance(incremental, bool):
                inc_cfg = {"enabled": incremental}

            # derive runtime values with safe default
            lookback_bars = None
            # 1) coba dari runtime.lookback_bars jika ada
            try:
                lb_attr = getattr(runtime, "lookback_bars")  # type: ignore[attr-defined]
                if lb_attr is not None:
                    lookback_bars = int(lb_attr)  # type: ignore
            except Exception:
                pass
            # 2) fallback dari search config jika tersedia
            if lookback_bars is None:
                try:
                    if isinstance(search, dict) and search.get("lookback_bars") is not None:
                        lookback_bars = int(search["lookback_bars"])
                except Exception:
                    lookback_bars = None
            # 3) default keras
            if lookback_bars is None:
                lookback_bars = 600

            # runtime dict minimal untuk ensure_feature_cache
            runtime_dict = {
                "feature_cache_dir": getattr(runtime, "feature_cache_dir", ".cache/feature_cache") if runtime else ".cache/feature_cache",
                "compute_subset": bool(getattr(runtime, "compute_subset", True)) if runtime else True,
            }

            if inc_cfg is None or inc_cfg.get("enabled", True):
                _s = SessionLocal()
                try:
                    ensure_feature_cache(
                        db=_s,
                        symbol=symbol,
                        interval=interval,
                        lookback_bars=int(lookback_bars),
                        runtime=runtime_dict,
                        incremental=inc_cfg or {"enabled": True},
                    )
                finally:
                    try:
                        _s.close()
                    except Exception:
                        pass
    except Exception:
        # Jangan gagalkan study hanya karena ensure gagal
        pass

    # Warm-up callback (opsional)
    try:
        if prefetch_cb is not None:
            prefetch_cb()
    except Exception:
        pass

    folds = make_folds(start=None, end=end, cv=cv)
    # ★ mode-aware default trials
    n_trials = int(search.get("n_trials", _default_trials_for_mode(mode)))
    seed = int(search.get("seed", 42))
    # throttle progress
    try:
        log_every_pct = int(getattr(runtime, "log_every_pct", log_every_pct) if runtime is not None else log_every_pct)
    except Exception:
        log_every_pct = 5
    log_every_pct = min(50, max(1, log_every_pct))

    # penalti & multi-objective
    min_trades = int(search.get("min_trades", 6))
    min_trades_penalty = float(search.get("min_trades_penalty", 0.07))
    multi_objective = bool(search.get("multi_objective", False))

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.SuccessiveHalvingPruner()

    base_dir = os.path.join(storage_dir, str(run_id))
    os.makedirs(base_dir, exist_ok=True)
    storage_url = f"sqlite:///{os.path.abspath(os.path.join(base_dir, f'{symbol}_{interval}.db'))}"

    study = optuna.create_study(
        study_name=f"{run_id}:{symbol}:{interval}",
        direction="maximize",
        storage=storage_url,
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )

    best_payload: Optional[Dict[str, Any]] = None
    best_value_local: float = -_m.inf

    # ★ mode-aware default weights when ObjectiveConfig.weights empty
    eff_weights: Dict[str, float] = objective_cfg.weights or _default_weights_for_mode(mode)
    last_emitted_bucket: int = -1

    # gabungkan eksplorasi
    exploration_cfg = {}
    if isinstance(search, dict):
        if isinstance(search.get("exploration"), dict):
            exploration_cfg.update(search.get("exploration"))
        if "eps_choice" in search and search.get("eps_choice") is not None:
            exploration_cfg["eps_choice"] = search.get("eps_choice")
        if isinstance(search.get("priors"), dict):
            exploration_cfg["priors"] = search.get("priors")

    def _objective(trial: "optuna.trial.Trial") -> float:
        if is_cancelled and is_cancelled():
            raise optuna.TrialPruned()

        params = suggest_params(trial, space_meta, exploration=exploration_cfg)

        fold_metrics: List[Dict[str, Any]] = []
        fold_scores: List[float] = []

        for fi, (ws, we) in enumerate(folds):
            if is_cancelled and is_cancelled():
                if on_fold_progress:
                    try:
                        on_fold_progress({"trial": trial.number, "fold_idx": fi, "n_folds": len(folds), "cancelled": True})
                    except Exception:
                        pass
                raise optuna.TrialPruned()

            s = session_factory()
            try:
                met = evaluate_pair(
                    db=s,
                    symbol=symbol,
                    interval=interval,
                    params=params,
                    start_ts=ws,
                    end_ts=we,
                    mode=mode,
                    runtime=runtime,
                    run_id=run_id,
                )
            finally:
                try: s.close()
                except Exception: pass

            met_norm = {
                "pf": float(met.get("pf", 0.0)),
                "win_rate": float(met.get("win_rate", met.get("winrate", 0.0))),
                "max_dd": float(met.get("max_dd", 0.0)),
                "avg_rr": float(met.get("avg_rr", 0.0)),
                "ntrades": int(met.get("ntrades", 0)),
            }
            fold_metrics.append(met_norm)

            # nilai per-fold hanya untuk progress/pruning
            sc_fold = objective(
                [met_norm],
                mode=mode,                       # ★ NEW
                weights=eff_weights,             # hormati override kalau ada
                dd_penalty=objective_cfg.dd_penalty,
                pf_bonus=objective_cfg.pf_bonus,
                # penalti min_trades hanya di agregat final
            )
            fold_scores.append(sc_fold)

            trial.report(sc_fold, fi)
            if trial.should_prune():
                if on_fold_progress:
                    try:
                        on_fold_progress({
                            "trial": trial.number, "fold_idx": fi, "n_folds": len(folds),
                            "pct": int((fi + 1) * 100 / max(1, len(folds))),
                            "value_partial": sc_fold,
                            "metrics": met_norm,
                            "pruned": True,
                        })
                    except Exception:
                        pass
                raise optuna.TrialPruned()

            if on_fold_progress:
                try:
                    on_fold_progress({
                        "trial": trial.number, "fold_idx": fi, "n_folds": len(folds),
                        "pct": int((fi + 1) * 100 / max(1, len(folds))),
                        "value_partial": sc_fold,
                        "metrics": met_norm,
                    })
                except Exception:
                    pass

        # ★ Agregasi final lintas folds (terapkan penalti min_trades di sini)
        value = objective(
            fold_metrics,
            mode=mode,                           # ★ NEW
            weights=eff_weights,
            dd_penalty=objective_cfg.dd_penalty,
            pf_bonus=objective_cfg.pf_bonus,
            min_trades=min_trades,
            min_trades_penalty=min_trades_penalty,
        )

        # Multi-objective light (opsional): simpan vektor untuk UI (kecil → aman)
        if multi_objective:
            n = float(len(fold_metrics)) if fold_metrics else 1.0
            pf_avg = sum(m["pf"] for m in fold_metrics) / n
            wr_avg = sum(m["win_rate"] for m in fold_metrics) / n
            max_dd = max((m["max_dd"] for m in fold_metrics), default=0.0)
            mo_vec = [float(pf_avg), float(wr_avg), float(-max_dd)]
            try:
                trial.set_user_attr("mo_vec", mo_vec)
            except Exception:
                pass

        # ⛔️ JANGAN simpan 'params' ke user_attrs (bisa sangat besar dan memicu StorageInternalError)
        # trial.set_user_attr("params", params)  # ← DIHAPUS

        # Simpan fold_metrics (kecil)
        try:
            trial.set_user_attr("fold_metrics", fold_metrics)
        except Exception:
            pass

        # throttle on_trial_update by log_every_pct
        if on_trial_update:
            try:
                pct = int(((trial.number + 1) * 100) / max(1, n_trials))
                bucket = pct // log_every_pct
                nonlocal last_emitted_bucket
                if bucket > last_emitted_bucket:
                    last_emitted_bucket = bucket
                    # kirim payload ringan (boleh sertakan params ke callback; tidak disimpan ke storage)
                    payload = {"trial": trial.number, "pct": pct, "value": value, "params": params}
                    on_trial_update(payload)
            except Exception:
                pass

        # Update best lokal
        nonlocal best_payload, best_value_local
        if value > best_value_local:
            best_value_local = value
            best_payload = {"score": value, "params": params, "folds": fold_metrics}
            if on_best_update:
                try:
                    on_best_update({"best": best_payload})
                except Exception:
                    pass

        return value

    study.optimize(_objective, n_trials=n_trials, gc_after_trial=True, n_jobs=1)

    # Ambil hasil akhir — prefer dari study jika tersedia, fallback ke best lokal
    try:
        bt = study.best_trial
        out_best = {
            "score": float(study.best_value),
            # ✅ Ambil dari trial.params (built-in Optuna), bukan user_attrs["params"]
            "params": dict(bt.params),
            "folds": bt.user_attrs.get("fold_metrics", []) or [],
        }
        mo_vec = bt.user_attrs.get("mo_vec")
        if mo_vec is not None:
            out_best["extra"] = {"mo_vec": mo_vec}
        return {"best": out_best, "study_name": study.study_name, "storage": storage_url}
    except Exception:
        if best_payload is not None:
            return {"best": best_payload, "study_name": study.study_name, "storage": storage_url}
    return {"best": {"score": 0.0, "params": {}, "folds": []}, "study_name": study.study_name, "storage": storage_url}
