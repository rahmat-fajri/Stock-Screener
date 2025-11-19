#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WFO Intraday Diagnostic + Mini Runner
- Mengecek prefetch guard (have_bars vs need_bars) untuk interval intraday (1h/4h/…)
- Jika lolos, menjalankan run_pair_study (mini trials) untuk membuktikan eksekusi real
- Tidak perlu Celery/Redis; langsung panggil fungsi core + engine

Cara pakai:
  python wfo_diag_intraday.py --symbols BBCA TLKM SHIP --interval 1h --end 2025-10-01 \
      --folds 2 --step-days 12 --lookback-bars 600 --trials 5
"""

import os
import sys
import math
import argparse
from typing import Any, Dict, List, Optional

# --- Sesuaikan PYTHONPATH bila perlu (mis. saat run dari root repo) ---
# if "backend" not in sys.modules:
#     sys.path.append(os.path.abspath("."))  # pastikan bisa import backend/*

# DB Session
from backend.db.session import SessionLocal
from sqlalchemy import select

# Engine (load prices)
from backend.screener.engine import load_prices_df

# Core WFO
from backend.opt.core import (
    CVConfig,
    ObjectiveConfig,
    RuntimeConfig,
    run_pair_study,
    build_space_from_indicators,
)

# ---------- Helper: bars per day sesuai patch tasks.py ----------
def bars_per_day(interval: str) -> int:
    iv = (interval or "").lower()
    if iv in ("1d", "1day", "day", "d"):
        return 1
    if iv in ("4h", "4hr", "240m"):
        return 2
    if iv in ("1h", "60m"):
        return 6
    if iv in ("30m", "30min", "1800s"):
        return 12
    if iv in ("15m", "15min", "900s"):
        return 24
    if iv in ("5m", "5min", "300s"):
        return 72
    return 6

def is_intraday(interval: str) -> bool:
    iv = (interval or "").lower()
    return iv not in ("1d","1day","day","d","1wk","1w","week","wk")

def estimate_prefetch_bars(interval: str, folds: int, step_days: int, runtime_lb: Optional[int]) -> int:
    folds_days = max(1, int(folds)) * max(1, int(step_days))
    if runtime_lb is not None:
        warmup_bars = int(runtime_lb)
    else:
        warmup_bars = 300 if is_intraday(interval) else 400
    iv = (interval or "").lower()
    if iv in ("1wk", "1w", "week", "wk"):
        fold_bars = max(1, math.ceil(folds_days / 7.0))
    else:
        bpd = bars_per_day(interval)
        fold_bars = folds_days * bpd
    return max(200, warmup_bars + fold_bars)

def main():
    ap = argparse.ArgumentParser(description="WFO intraday diagnostic + mini runner")
    ap.add_argument("--symbols", nargs="+", required=True, help="Daftar symbol, contoh: BBCA TLKM SHIP")
    ap.add_argument("--interval", required=True, help="Interval, contoh: 1h / 4h")
    ap.add_argument("--end", default=None, help="End date (YYYY-MM-DD) opsional, contoh: 2025-10-01")
    ap.add_argument("--folds", type=int, default=2, help="CV folds (default 2)")
    ap.add_argument("--step-days", type=int, default=12, help="CV step days (default 12)")
    ap.add_argument("--lookback-bars", type=int, default=600, help="runtime.lookback_bars (default 600)")
    ap.add_argument("--trials", type=int, default=5, help="mini trials untuk run_pair_study (default 5)")
    ap.add_argument("--mode", default="intraday", help="mode (intraday/swing), default intraday")
    ap.add_argument("--seed", type=int, default=2025, help="seed Optuna")
    ap.add_argument("--indicators", nargs="+",
                    default=["EMA","RSI","ADX","ATR","BB","VWAP_Bands"],
                    help="daftar indikator (nama katalog). Default: EMA RSI ADX ATR BB VWAP_Bands")
    args = ap.parse_args()

    symbols: List[str] = args.symbols
    interval: str = args.interval
    end: Optional[str] = args.end
    folds: int = args.folds
    step_days: int = args.step_days
    runtime_lb: int = args.lookback_bars
    trials: int = args.trials
    mode: str = args.mode
    seed: int = args.seed
    indicators = args.indicators

    # Build space dari indikator (pakai builder SoT yang sama dengan tasks)
    space_meta = build_space_from_indicators(indicators)

    # Config WFO
    cv = CVConfig(scheme="rolling", folds=folds, step_days=step_days, window_days=None)
    oc = ObjectiveConfig(weights=None, dd_penalty=None, pf_bonus=0.05)
    runtime_cfg = RuntimeConfig(compute_subset=True, ensure_fetch_before_wfo=True, log_every_pct=20)

    # DB session
    db = SessionLocal()

    try:
        print("=== WFO Intraday Diagnostic ===")
        print(f"Symbols      : {symbols}")
        print(f"Interval     : {interval}")
        print(f"End          : {end}")
        print(f"CV           : folds={folds}, step_days={step_days}")
        print(f"Runtime LB   : {runtime_lb}")
        print(f"Trials       : {trials}")
        print(f"Indicators   : {indicators}")
        print("-" * 70)

        any_ok = False

        for sym in symbols:
            # Hitung kebutuhan prefetch
            lookback_bars = estimate_prefetch_bars(interval, folds, step_days, runtime_lb)
            need_bars = max(80, int(0.3 * lookback_bars))

            # Load data
            df = load_prices_df(db, sym, interval, end_date=end, lookback_bars=lookback_bars)
            have_bars = 0 if (df is None or getattr(df, "empty", True)) else len(df)

            print(f"[{sym} {interval}] have_bars={have_bars}  need_bars={need_bars}  (lookback_bars_calc={lookback_bars})")
            if have_bars < need_bars:
                print(f" -> SKIP: data belum cukup. Sarankan: naikkan --lookback-bars atau pendekkan rentang (END lebih dekat).")
                continue

            print(" -> OK: Prefetch guard lolos. Menjalankan mini WFO ...")
            any_ok = True

            # Mini run per pair untuk bukti eksekusi (2–5 trial rekomendasi)
            # Callback sederhana ke stdout
            def on_trial(ev: Dict[str, Any]) -> None:
                t = ev.get("trial")
                val = ev.get("value")
                print(f"    [trial] #{t} value={val}")

            def on_best(ev: Dict[str, Any]) -> None:
                best = ev.get("best") or {}
                score = best.get("score")
                print(f"    [best] score={score}")

            def on_fold(ev: Dict[str, Any]) -> None:
                fold_idx = ev.get("fold_idx")
                metrics = ev.get("metrics")
                print(f"    [fold] idx={fold_idx} metrics={metrics}")

            result = run_pair_study(
                session_factory=SessionLocal,
                run_id=f"diag:{sym}:{interval}",
                symbol=sym,
                interval=interval,
                cv=cv,
                end=end,
                space_meta=space_meta,
                objective_cfg=oc,
                search={"n_trials": trials, "seed": seed},
                storage_dir=".cache/optuna",
                on_trial_update=on_trial,
                on_best_update=on_best,
                is_cancelled=lambda: False,
                on_fold_progress=on_fold,
                log_every_pct=50,
                mode=mode,
                prefetch_cb=lambda: None,
                runtime=runtime_cfg,
            )

            best = result.get("best") or {}
            print(f" -> DONE: best.score={best.get('score')}  params={best.get('params')}")
            print("-" * 70)

        if not any_ok:
            print("Tidak ada pair yang lolos guard. Silakan:")
            print("- Coba naikkan --lookback-bars (mis. 1200 untuk 1h, 800 untuk 4h)")
            print("- Pastikan data intraday memang tersedia (Yahoo/DB biasanya 30–60 hari)")
            print("- Pertimbangkan resample 1h dari 5m jika fetcher mendukung")
            sys.exit(2)

        print("Selesai. Minimal satu pair intraday berhasil dieksekusi WFO mini.")
        sys.exit(0)

    finally:
        try:
            db.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
