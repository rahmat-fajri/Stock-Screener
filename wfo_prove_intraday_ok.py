#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WFO Intraday Proof Runner:
1) Prefill target interval (1h/4h/30m/15m) via resample from 5m (fallback 15m)
2) Run a tiny WFO (3-5 trials) to prove execution beyond 'done' instant

Contoh:
  python wfo_prove_intraday_ok.py --symbols BBCA TLKM SHIP --interval 1h --end 2025-10-01 \
      --folds 2 --step-days 12 --lookback-bars 700 --trials 5
"""

import sys, math, argparse
from typing import List, Optional, Dict, Any

# ---- Import dari project kamu ----
from backend.db.session import SessionLocal
from backend.opt.core import CVConfig, ObjectiveConfig, RuntimeConfig, run_pair_study, build_space_from_indicators
from backend.screener.engine import load_prices_df
from backend.fetcher.yf_client import fetch_prices_if_needed
from backend.fetcher.resample import resample_ohlcv_to

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from backend.db import models as m

# ---------- util interval ----------
def is_weekly(iv: str) -> bool:
    v = (iv or "").lower()
    return v in ("1wk","1w","week","wk")

def bars_per_day(iv: str) -> int:
    v = (iv or "").lower()
    if v in ("1d","1day","day","d"): return 1
    if v in ("4h","4hr","240m"):     return 2
    if v in ("1h","60m"):            return 6
    if v in ("30m","30min","1800s"): return 12
    if v in ("15m","15min","900s"):  return 24
    if v in ("5m","5min","300s"):    return 72
    return 6

def estimate_prefetch_bars(interval: str, folds: int, step_days: int, runtime_lb: Optional[int]) -> int:
    folds_days = max(1, int(folds)) * max(1, int(step_days))
    warmup_bars = int(runtime_lb) if runtime_lb is not None else (300 if not is_weekly(interval) and interval.lower()!="1d" else 400)
    if is_weekly(interval):
        fold_bars = max(1, math.ceil(folds_days/7.0))
    else:
        fold_bars = folds_days * bars_per_day(interval)
    return max(200, warmup_bars + fold_bars)

# ---------- Prefill dari 5m/15m ----------
def prefill_via_resample(db, symbol: str, target_iv: str, end_date: Optional[str], lookback_bars: int) -> int:
    """
    Paksa isi tabel price untuk target_iv dengan cara:
    - coba fetch 5m, kalau kosong baru 15m
    - resample ke target_iv
    - upsert ke m.StockPrice
    Return: jumlah bar target_iv yang tersedia setelah prefill (len(df_final))
    """
    # rentang fetch: copy dari engine (kasar tapi cukup)
    from datetime import datetime, timedelta, timezone
    from zoneinfo import ZoneInfo
    TZ_WIB = ZoneInfo("Asia/Jakarta")

    def to_wib_date(s: Optional[str]):
        if not s: return None
        y,m,d = [int(x) for x in s.split("-")]
        return datetime(y,m,d,tzinfo=TZ_WIB).date()

    def end_of_day_wib(d):
        return datetime(d.year, d.month, d.day, 23,59,59, tzinfo=TZ_WIB)

    def bars_to_start_date(end_date: Optional[str], interval: str, bars: int):
        ed = to_wib_date(end_date) or datetime.now(TZ_WIB).date()
        # kira-kira: 1h~6/hari; 4h~2/hari; 15m~24/hari; 5m~72/hari
        bpd = bars_per_day(interval)
        days = max(1, int(math.ceil(bars / max(1, bpd))))
        return ed - timedelta(days=days+2)  # +buffer

    ed = to_wib_date(end_date) or datetime.now(TZ_WIB).date()
    end_dt = end_of_day_wib(ed)
    start_d = bars_to_start_date(end_date, target_iv, lookback_bars)
    start_dt = datetime(start_d.year, start_d.month, start_d.day, 0,0,0, tzinfo=TZ_WIB)

    # baca existing target
    def read_df(iv):
        q = select(m.StockPrice).where(
            (m.StockPrice.symbol==symbol) &
            (m.StockPrice.interval==iv) &
            (m.StockPrice.ts>=start_dt) & (m.StockPrice.ts<=end_dt)
        ).order_by(m.StockPrice.ts.asc())
        rows = db.execute(q).scalars().all()
        if not rows: return None
        import pandas as pd
        idx = [r.ts.replace(tzinfo=TZ_WIB) for r in rows]
        data = {"open":[r.open for r in rows], "high":[r.high for r in rows], "low":[r.low for r in rows],
                "close":[r.close for r in rows], "volume":[r.volume for r in rows]}
        df = pd.DataFrame(data, index=idx).sort_index()
        df.index.name = "ts"
        return df

    df_target = read_df(target_iv)
    have = 0 if df_target is None else len(df_target)
    if have >= lookback_bars:
        return have  # sudah cukup

    # siapkan sumber
    for src_iv in ("5m", "15m"):
        try:
            fetch_prices_if_needed(db=db, symbol=symbol, interval=src_iv,
                                   start=str(start_dt), end=str(end_dt))
            df_src = read_df(src_iv)
            if df_src is None or df_src.empty:
                continue
            df_res = resample_ohlcv_to(df_src, target_iv)
            if df_res is None or df_res.empty:
                continue
            # upsert ke DB untuk target interval
            rows = [{
                "symbol": symbol,
                "ts": ts.tz_convert(TZ_WIB).to_pydatetime() if hasattr(ts, "tz_convert") else ts,
                "interval": target_iv,
                "open": float(r["open"]) if r.get("open") is not None else None,
                "high": float(r["high"]) if r.get("high") is not None else None,
                "low":  float(r["low"])  if r.get("low")  is not None else None,
                "close":float(r["close"])if r.get("close")is not None else None,
                "volume":float(r["volume"]) if r.get("volume") is not None else None,
            } for ts, r in df_res.iterrows()]
            if rows:
                ins = pg_insert(m.StockPrice.__table__).values(rows)
                db.execute(ins.on_conflict_do_nothing(index_elements=["symbol","ts","interval"]))
                db.commit()
            # hitung lagi
            df_target = read_df(target_iv)
            have = 0 if df_target is None else len(df_target)
            if have >= lookback_bars:
                return have
        except Exception as e:
            # lanjut ke sumber berikutnya
            pass
    return have

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", required=True)
    p.add_argument("--interval", required=True)  # 1h / 4h / 30m / 15m
    p.add_argument("--end", default=None)
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--step-days", type=int, default=12)
    p.add_argument("--lookback-bars", type=int, default=700)  # sedikit > hasil kalkulasi 1h
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--mode", default="intraday")
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--indicators", nargs="+",
                   default=["EMA","RSI","ADX","ATR","BB","VWAP_Bands"])
    args = p.parse_args()

    symbols: List[str] = args.symbols
    interval: str = args.interval
    end: Optional[str] = args.end
    folds = args.folds
    step = args.step_days
    lb = args.lookback_bars
    trials = args.trials
    mode = args.mode
    seed = args.seed
    indicators = args.indicators

    # space yang sama dengan tasks
    space_meta = build_space_from_indicators(indicators)

    cv = CVConfig(scheme="rolling", folds=folds, step_days=step, window_days=None)
    oc = ObjectiveConfig(weights=None, dd_penalty=None, pf_bonus=0.05)
    runtime_cfg = RuntimeConfig(compute_subset=True, ensure_fetch_before_wfo=True, log_every_pct=20)

    db = SessionLocal()
    try:
        print("=== PROVE: Prefill via resample + mini-WFO ===")
        print(f"Symbols   : {symbols}")
        print(f"Interval  : {interval}")
        print(f"End       : {end}")
        print(f"CV        : folds={folds}, step_days={step}")
        print(f"LB (ask)  : {lb}")
        print(f"Indicators: {indicators}")
        print("-"*72)

        ok_any = False
        need_total = estimate_prefetch_bars(interval, folds, step, lb)
        need_guard = max(80, int(0.3 * need_total))

        for sym in symbols:
            # Prefill agresif: paksa isi target interval dari 5m/15m
            have_after = prefill_via_resample(db, sym, interval, end, lookback_bars=need_total)
            print(f"[{sym} {interval}] after prefill have_bars={have_after}  need_bars~={need_guard} (lookback_calc={need_total})")

            if have_after < need_guard:
                print(" -> Masih kurang. Coba ulangi dengan END lebih dekat (<=60 hari ke belakang) atau ganti folds/step.")
                continue

            print(" -> OK. Jalankan mini-WFO untuk bukti eksekusi...")
            def on_trial(ev: Dict[str, Any]) -> None:
                print(f"    [trial] #{ev.get('trial')} value={ev.get('value')}")

            def on_best(ev: Dict[str, Any]) -> None:
                b = ev.get("best") or {}
                print(f"    [best] score={b.get('score')}")

            def on_fold(ev: Dict[str, Any]) -> None:
                print(f"    [fold] idx={ev.get('fold_idx')} metrics={ev.get('metrics')}")

            safe_run_id = f"prove_{sym}_{interval}"
            result = run_pair_study(
                session_factory=SessionLocal,
                run_id=safe_run_id,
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
            print(f" -> DONE: best.score={best.get('score')} params={best.get('params')}")
            print("-"*72)
            ok_any = True

        if not ok_any:
            print("Tidak ada pair yang berhasil dieksekusi. Perbaiki dulu ketersediaan data (prefill/END) lalu ulangi.")
            sys.exit(2)

        print("Sukses: minimal satu pair intraday terbukti dieksekusi WFO mini.")
        sys.exit(0)

    finally:
        try:
            db.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
