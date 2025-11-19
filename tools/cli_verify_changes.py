#!/usr/bin/env python3
# tools/cli_verify_changes.py
from __future__ import annotations

import argparse
import os
import re
import sys
import ast
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT_CANDIDATES = [
    Path.cwd(),
    Path.cwd().parent,
    Path.cwd().parent.parent,
]

def find_project_root() -> Path:
    for base in PROJECT_ROOT_CANDIDATES:
        if (base / "backend" / "screener" / "indicators.py").exists():
            return base
    return Path.cwd()

ROOT = find_project_root()
BACK_INDICATORS = ROOT / "backend" / "screener" / "indicators.py"
FRONT_PAGE = ROOT / "frontend" / "pages" / "4_Data_Learning.py"

def import_indicators_module():
    sys.path.insert(0, str(ROOT))
    try:
        import backend.screener.indicators as ind
        return ind
    except Exception as e:
        print(f"[FAIL] Import backend.screener.indicators error: {e}")
        sys.exit(2)

def load_csv_or_generate(csv_path: str | None, n: int = 800) -> pd.DataFrame:
    """
    Jika CSV tidak diberikan, buat data OHLCV sintetis yang
    BERAYUN (sinus + noise) supaya RSI bervariasi.
    Pastikan semua array selaras dengan DatetimeIndex (tanpa reindex tak sengaja).
    """
    if csv_path:
        df = pd.read_csv(csv_path)
        cols = {c.lower(): c for c in df.columns}
        if "close" not in cols:
            raise RuntimeError(f"CSV must include 'close' column (case-insensitive). Found: {list(df.columns)}")
        cl = df[cols["close"]].astype(float).to_numpy()
        if "high" in cols and "low" in cols:
            hi = df[cols["high"]].astype(float).to_numpy()
            lo = df[cols["low"]].astype(float).to_numpy()
        else:
            wig = pd.Series(cl).rolling(10, min_periods=3).std().bfill().fillna(np.nanstd(cl))
            rnd = np.random.RandomState(42).randn(len(cl))*0.2
            hi = cl + (np.abs(wig.to_numpy())*0.6 + np.abs(rnd))
            lo = cl - (np.abs(wig.to_numpy())*0.6 + np.abs(rnd))
        vol = (df[cols["volume"]].astype(float).to_numpy()
               if "volume" in cols else np.full(len(cl), 1_000_000.0))
        idx = pd.date_range("2023-01-01", periods=len(cl), freq="D")
        return pd.DataFrame({"high": hi, "low": lo, "close": cl, "volume": vol}, index=idx)
    else:
        rs = np.random.RandomState(123)
        idx = pd.date_range("2023-01-01", periods=n, freq="h")  # lower 'h' (no FutureWarning)
        t = np.arange(n)
        base = 100 + 2.5*np.sin(2*np.pi*t/48.0) + 0.6*np.sin(2*np.pi*t/7.5)
        noise = rs.normal(0, 0.6, size=n)
        close = (base + noise).astype(float)
        spread = (np.abs(rs.normal(0.5, 0.15, size=n)) + 0.15).astype(float)
        high = close + spread
        low  = close - spread
        volume = rs.randint(5e5, 2e6, size=n).astype(float)
        # NOTE: gunakan numpy arrays agar tidak terjadi reindex saat membuat DataFrame dengan index=idx
        return pd.DataFrame({"high": high, "low": low, "close": close, "volume": volume}, index=idx)

def check_catalog_and_roles(ind) -> List[str]:
    msgs: List[str] = []
    cat = ind.get_catalog()
    if not isinstance(cat, dict) or "items" not in cat:
        msgs.append("[FAIL] get_catalog() tidak mengembalikan struktur yang benar.")
        return msgs

    names = {it["name"] for it in cat["items"]}
    want = {"EMA","RSI","ATR","MACD","ADX","BB","KC","Supertrend","HMA","StochRSI","TSI","CMO","OBV_Slope","VWAP_Bands","NR7","Donchian"}
    missing = want - names
    if missing:
        msgs.append(f"[FAIL] Katalog hilang item: {sorted(missing)}")
    else:
        msgs.append("[OK] Katalog indikator lengkap.")

    if ind.role_of("ATR") != "sizer" or ind.role_of("RSI") != "trigger" or ind.role_of("EMA") != "filter":
        msgs.append("[FAIL] role_of() tidak sesuai ekspektasi untuk ATR/RSI/EMA.")
    else:
        msgs.append("[OK] role_of() sesuai untuk ATR/RSI/EMA.")
    return msgs

def check_build_space_and_required_cols(ind) -> List[str]:
    msgs: List[str] = []
    selected_by_group = {
        "momentum": ["RSI","MACD"],
        "trend": ["EMA"],
        "volatility": ["ATR"],
    }
    space = ind.build_grouped_search_space(selected_by_group)
    if "momentum.choice" not in space or "trend.choice" not in space:
        msgs.append("[FAIL] build_grouped_search_space tidak membuat <group>.choice keys.")
    else:
        if "RSI.length" not in space:
            msgs.append("[FAIL] Space tidak berisi 'RSI.length'.")
        else:
            when = space["RSI.length"].get("when", {})
            if when.get("momentum.choice") != "RSI":
                msgs.append("[FAIL] 'when' untuk RSI.length tidak benar.")
            else:
                msgs.append("[OK] Space & conditional param OK.")

    params = {
        "momentum.choice": "RSI",
        "volatility.choice": "ATR",
        "trend.choice": "EMA",
        "tp_mode": "atr",
    }
    req = ind.infer_required_cols_from_params(params)
    expect = {"rsi","atr","atr_pct","ema_fast","ema_slow"}
    if not expect.issubset(req):
        msgs.append(f"[FAIL] infer_required_cols_from_params tidak mengandung {expect}. Dapat: {sorted(req)}")
    else:
        msgs.append("[OK] infer_required_cols_from_params mengembalikan kolom yang benar.")
    return msgs

def check_rsi_sensitivity(ind, df: pd.DataFrame) -> List[str]:
    msgs: List[str] = []
    r14 = ind.rsi(df["close"], 14)
    r9 = ind.rsi(df["close"], 9)
    r5 = ind.rsi(df["close"], 5)

    s14 = float(r14.std(skipna=True))
    s9  = float(r9.std(skipna=True))
    s5  = float(r5.std(skipna=True))

    cond = (s5 > s9) and (s9 >= s14) and (s5 > 0) and (s9 > 0) and (s14 > 0)
    if not cond:
        msgs.append(f"[FAIL] Sensitivitas RSI tidak sesuai (STD). s5={s5:.4f}, s9={s9:.4f}, s14={s14:.4f}")
    else:
        msgs.append(f"[OK] Sensitivitas RSI OK (STD): s5={s5:.4f} > s9={s9:.4f} >= s14={s14:.4f}")

    def crossings(s: pd.Series, level: float = 50.0) -> int:
        a = (s.shift(1) < level) & (s >= level)
        b = (s.shift(1) > level) & (s <= level)
        return int((a | b).sum())

    c14, c9, c5 = crossings(r14), crossings(r9), crossings(r5)
    if not (c5 >= c9 >= c14):
        msgs.append(f"[WARN] Heuristik crossing 50 tidak monotonic: c5={c5}, c9={c9}, c14={c14}")
    else:
        msgs.append(f"[OK] Crossing 50 monotonic: c5={c5} ≥ c9={c9} ≥ c14={c14}")
    return msgs

def check_compute_blocks(ind, df: pd.DataFrame) -> List[str]:
    msgs: List[str] = []
    try:
        out = ind.build_features(df, {
            "EMA": {"fast": 20, "slow": 50},
            "RSI": {"length": 14},
            "ATR": {"length": 14},
            "MACD": {"fast": 12, "slow": 26, "signal": 9},
            "BB": {"length": 20, "std": 2.0},
            "KC": {"length": 20, "mult": 2.0},
            "Supertrend": {"length": 10, "mult": 3.0},
            "HMA": {"length": 20},
            "StochRSI": {"rsi_len": 14, "stoch_len": 14, "smooth_k": 3, "smooth_d": 3},
            "TSI": {"r": 25, "s": 13},
            "CMO": {"length": 14},
            "OBV_Slope": {"win": 20},
            "VWAP_Bands": {"length": 20, "mult": 2.0},
            "NR7": {},
            "Donchian": {"length": 20},
        })
        needed = {"ema_fast","ema_slow","rsi","atr","atr_pct","macd","macd_signal","macd_hist",
                  "bb_mid","bb_upper","bb_lower","kc_mid","kc_upper","kc_lower","supertrend","supertrend_trend",
                  "hma","stochrsi_k","stochrsi_d","tsi","cmo","obv_slope","vwap","vwap_upper","vwap_lower",
                  "nr7","donch_upper","donch_mid","donch_lower"}
        missing = needed - set(out.columns)
        if missing:
            msgs.append(f"[FAIL] build_features kolom hilang: {sorted(missing)}")
        else:
            msgs.append("[OK] build_features menghasilkan semua kolom inti.")
    except Exception as e:
        msgs.append(f"[FAIL] build_features error: {e}")
    return msgs

# ---------- Frontend static checks ----------
def _extract_py_dict_literal(file_path: Path, varname: str) -> Dict[str, Any]:
    text = file_path.read_text(encoding="utf-8")
    m = re.search(rf"{re.escape(varname)}\s*=\s*{{", text)
    if not m:
        raise RuntimeError(f"Tidak menemukan deklarasi {varname} di {file_path}")
    start = m.end() - 1
    level = 0
    end = None
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            level += 1
        elif ch == "}":
            level -= 1
            if level == 0:
                end = i + 1
                break
    if end is None:
        raise RuntimeError(f"Literal dict {varname} tidak tertutup '}}'.")
    literal = text[start:end]
    return ast.literal_eval(literal)

def _regex_contains_mapping(text: str, mapping: Dict[str, List[str]]) -> bool:
    ok = True
    for key, values in mapping.items():
        key_pos = [m.start() for m in re.finditer(re.escape(key), text)]
        if not key_pos:
            ok = False; break
        joined = r"\[\s*" + r"\s*,\s*".join([re.escape(v) for v in values]) + r"\s*\]"
        pattern = re.compile(joined)
        local_ok = False
        for pos in key_pos:
            window = text[max(0, pos-150): pos+150]
            if pattern.search(window):
                local_ok = True
                break
        if not local_ok:
            ok = False; break
    return ok

def check_frontend_defaults() -> List[str]:
    msgs: List[str] = []
    if not FRONT_PAGE.exists():
        return ["[WARN] Frontend page 4_Data_Learning.py tidak ditemukan, lewati cek frontend."]

    text = FRONT_PAGE.read_text(encoding="utf-8")

    expected_iv = {
        "swing": ["\"1d\"", "\"4h\""],
        "intraday": ["\"1h\"", "\"15m\""],
        "scalping": ["\"10m\"", "\"5m\""],
    }
    try:
        intervals = _extract_py_dict_literal(FRONT_PAGE, "MODE_DEFAULT_INTERVALS")
        expect2 = {"swing": ["1d","4h"], "intraday": ["1h","15m"], "scalping": ["10m","5m"]}
        if intervals != expect2:
            msgs.append(f"[FAIL] MODE_DEFAULT_INTERVALS tidak sesuai.\n  expected={expect2}\n  got={intervals}")
        else:
            msgs.append("[OK] MODE_DEFAULT_INTERVALS sesuai.")
    except Exception:
        iv_ok = _regex_contains_mapping(text, expected_iv)
        if iv_ok:
            msgs.append("[OK] Default interval terdeteksi via regex fallback (mapping non-literal).")
        else:
            msgs.append("[FAIL] Tidak menemukan default interval per mode (literal maupun regex).")

    expected_rr = {"swing": 1.5, "intraday": 1.0, "scalping": 0.7}
    try:
        minrr = _extract_py_dict_literal(FRONT_PAGE, "MODE_DEFAULT_MIN_RR")
        if minrr != expected_rr:
            msgs.append(f"[FAIL] MODE_DEFAULT_MIN_RR tidak sesuai.\n  expected={expected_rr}\n  got={minrr}")
        else:
            msgs.append("[OK] MODE_DEFAULT_MIN_RR sesuai.")
    except Exception:
        rr_ok = True
        for k, v in expected_rr.items():
            key_pos = [m.start() for m in re.finditer(re.escape(k), text)]
            local_ok = False
            for pos in key_pos:
                window = text[max(0, pos-150): pos+150]
                if re.search(rf"\b{v}\b", window):
                    local_ok = True; break
            if not local_ok:
                rr_ok = False; break
        if rr_ok:
            msgs.append("[OK] Default Min RR terdeteksi via regex fallback (mapping non-literal).")
        else:
            msgs.append("[FAIL] Tidak menemukan default Min RR per mode (literal maupun regex).")

    fn_ok = ("def _ensure_opt_defaults" in text) and ("def _ensure_preview_defaults" in text)
    if not fn_ok:
        msgs.append("[FAIL] Fungsi _ensure_opt_defaults/_ensure_preview_defaults tidak ditemukan.")
    else:
        if ("MODE_DEFAULT_INTERVALS" in text) or ("MODE_DEFAULT_MIN_RR" in text):
            msgs.append("[OK] Fungsi default UI ditemukan & referensi ke mapping terdeteksi.")
        else:
            msgs.append("[WARN] Fungsi ditemukan; referensi mapping tidak eksplisit (mungkin di-inline).")
    return msgs

def main():
    parser = argparse.ArgumentParser(description="Verify indicators & Data_Learning changes.")
    parser.add_argument("--csv", help="Optional OHLCV CSV (columns need at least 'close'; 'high','low','volume' optional)", default=None)
    parser.add_argument("--only", choices=["backend","frontend","all"], default="all", help="Batas cakupan tes.")
    args = parser.parse_args()

    any_fail = False

    if args.only in ("backend","all"):
        print(f"== Backend checks (root: {ROOT}) ==")
        ind = import_indicators_module()
        for msg in check_catalog_and_roles(ind):
            print(msg);  any_fail |= msg.startswith("[FAIL]")
        for msg in check_build_space_and_required_cols(ind):
            print(msg);  any_fail |= msg.startswith("[FAIL]")
        df = load_csv_or_generate(args.csv)
        for msg in check_rsi_sensitivity(ind, df):
            print(msg);  any_fail |= msg.startswith("[FAIL]")
        for msg in check_compute_blocks(ind, df):
            print(msg);  any_fail |= msg.startswith("[FAIL]")

    if args.only in ("frontend","all"):
        print(f"\n== Frontend checks (file: {FRONT_PAGE}) ==")
        for msg in check_frontend_defaults():
            print(msg);  any_fail |= msg.startswith("[FAIL]")

    print("\n== Summary ==")
    if any_fail:
        print("❌ Some checks FAILED. Lihat pesan di atas.")
        sys.exit(1)
    else:
        print("✅ All checks passed (or warnings only).")
        sys.exit(0)

if __name__ == "__main__":
    main()
