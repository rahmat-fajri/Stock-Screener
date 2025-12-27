#!/usr/bin/env python3
"""
tools/test_preview_backtest.py

Tester untuk Preview Backtest (Data & Learning).

Fix utama:
- Robust: timestamp sinyal bisa datang dari key berbeda: ts_signal_dt / ts_signal / ts / timestamp.
- Robust: timestamp bisa datetime / string ISO / naive. Semua dinormalkan ke WIB-aware.
- Debug: jika signals > 0 tapi trades = 0, print sample sinyal agar cepat ketahuan mismatch field.

Catatan:
- Script ini tidak mengubah logika engine/backtest Anda, hanya memastikan test tidak "false zero"
  akibat mismatch field timestamp.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

TZ_WIB = ZoneInfo(os.getenv("EXCHANGE_TZ", "Asia/Jakarta"))

_INTERVAL_DELTA: Dict[str, timedelta] = {
    "1d": timedelta(days=1),
    "4h": timedelta(hours=4),
    "1h": timedelta(hours=1),
    "15m": timedelta(minutes=15),
    "10m": timedelta(minutes=10),
    "5m": timedelta(minutes=5),
}


# ------------------------------
# Utilities
# ------------------------------
def _json_print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str, ensure_ascii=False))


def _parse_date(s: str) -> date:
    return date.fromisoformat(str(s)[:10])


def _daterange(d1: date, d2: date):
    cur = d1
    while cur <= d2:
        yield cur
        cur += timedelta(days=1)


def _ensure_project_root_on_syspath() -> Path:
    """
    Cari folder yang memiliki 'backend/' dari lokasi script, tambahkan ke sys.path.
    """
    here = Path(__file__).resolve()
    candidates = [here.parent] + list(here.parents)
    for p in candidates:
        if (p / "backend").exists():
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
            return p

    cwd = Path.cwd()
    if (cwd / "backend").exists():
        if str(cwd) not in sys.path:
            sys.path.insert(0, str(cwd))
        return cwd

    return Path.cwd()


def _safe_len(x: Any) -> int:
    try:
        return len(x)  # type: ignore
    except Exception:
        return 0


def _coerce_dt_any(value: Any) -> Optional[datetime]:
    """
    Terima datetime / str ISO, lalu kembalikan datetime tz-aware WIB.
    Rules:
    - datetime aware -> convert ke WIB
    - datetime naive -> dianggap WIB (karena requirement Anda: simpan & tampil WIB)
    - string -> parse ISO (support 'Z' dan '+HH:MM'), lalu convert/attach WIB
    """
    if value is None:
        return None

    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=TZ_WIB)
        return value.astimezone(TZ_WIB)

    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except Exception:
            # fallback: potong ke detik, hilangkan noise
            try:
                dt = datetime.fromisoformat(s[:19])
            except Exception:
                return None

        if dt.tzinfo is None:
            # jika string tidak punya TZ, anggap WIB
            return dt.replace(tzinfo=TZ_WIB)
        return dt.astimezone(TZ_WIB)

    return None


def _extract_signal_ts(sig: Dict[str, Any]) -> Optional[datetime]:
    """
    Ambil timestamp dari beberapa kemungkinan key.
    """
    for k in ("ts_signal_dt", "ts_signal", "ts", "timestamp", "time"):
        if k in sig:
            dt = _coerce_dt_any(sig.get(k))
            if dt:
                return dt
    return None


# ------------------------------
# Outcome evaluator (local mode)
# ------------------------------
def eval_trade_outcome(
        future_bars: List[Tuple[datetime, float, float]],  # [(ts, high, low)]
        *,
        tp1: float,
        tp2: float,
        cl: float,
        max_hold: int,
) -> Tuple[str, int, Optional[datetime]]:
    """
    Outcome:
      - CL (prioritas lebih dulu jika bar sama-sama tembus)
      - TP2
      - TP1
      - TIMEOUT
    """
    horizon = max(1, int(max_hold))
    for i, (ts, hi, lo) in enumerate(future_bars[:horizon], start=1):
        if cl and lo <= cl:
            return "CL", i, ts
        if tp2 and hi >= tp2:
            return "TP2", i, ts
        if tp1 and hi >= tp1:
            return "TP1", i, ts

    if future_bars:
        last_idx = min(horizon, len(future_bars)) - 1
        return "TIMEOUT", min(horizon, len(future_bars)), future_bars[last_idx][0]
    return "TIMEOUT", 0, None


def realized_rr(entry: float, tp1: float, tp2: float, cl: float, outcome: str) -> float:
    risk = float(entry - cl)
    if risk <= 0:
        return 0.0
    if outcome == "TP2":
        return float(tp2 - entry) / risk
    if outcome == "TP1":
        return float(tp1 - entry) / risk
    if outcome == "CL":
        return -1.0
    return 0.0


def summarize(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    dist = {"TP2": 0, "TP1": 0, "CL": 0, "TIMEOUT": 0}
    rr_vals: List[float] = []

    for t in trades:
        o = str(t.get("outcome") or "TIMEOUT")
        if o not in dist:
            o = "TIMEOUT"
        dist[o] += 1

        try:
            rr_vals.append(float(t.get("rr_realized") or 0.0))
        except Exception:
            rr_vals.append(0.0)

    total = len(trades)
    wins = dist["TP1"] + dist["TP2"]
    winrate = (wins / total) if total else 0.0
    avg_rr = (sum(rr_vals) / len(rr_vals)) if rr_vals else 0.0
    median_rr = statistics.median(rr_vals) if rr_vals else 0.0

    return {
        "summary": {
            "total_trades": total,
            "n_trades": total,
            "winrate": float(winrate),
            "avg_rr": float(avg_rr),
            "median_rr": float(median_rr),
        },
        "distribution": dist,
    }


# ------------------------------
# HTTP mode
# ------------------------------
def _http_call_one_day(args, the_date: str) -> Dict[str, Any]:
    import requests  # type: ignore

    url = args.http.rstrip("/") + "/screen/backtest"

    payload: Dict[str, Any] = {
        "mode": args.mode,
        "interval": args.interval,
        "intervals": [args.interval],
        "date": the_date,
        "min_rr": float(args.min_rr),
        "lookback_bars": int(args.lookback_bars),
        "symbols": args.symbols_list,
        "topn": int(args.topn) if args.topn is not None else None,
        # opsional: jika backend Anda support, ini membantu konsistensi WIB
        "exchange_tz": str(TZ_WIB),
    }

    if args.preset:
        payload["preset_name"] = args.preset
        payload["use_preset"] = True
    else:
        payload["use_preset"] = False
        if args.indicators_json:
            payload["indicators"] = json.loads(args.indicators_json)

    payload = {k: v for k, v in payload.items() if v is not None}

    r = requests.post(url, json=payload, timeout=int(args.timeout))
    out: Dict[str, Any] = {"http_status": r.status_code, "date": the_date, "payload": payload}

    try:
        js = r.json()
        out["json"] = js
    except Exception:
        out["json"] = {"raw_text": r.text}

    return out


def run_http_test(args) -> int:
    if args.start and args.end:
        d1 = _parse_date(args.start)
        d2 = _parse_date(args.end)
    else:
        d1 = d2 = _parse_date(args.date)

    all_trades = 0
    agg_dist = {"TP2": 0, "TP1": 0, "CL": 0, "TIMEOUT": 0}
    rr_avgs: List[float] = []
    rr_meds: List[float] = []
    wins = 0

    for d in _daterange(d1, d2):
        day = d.isoformat()
        res = _http_call_one_day(args, day)
        status = int(res.get("http_status") or 0)
        js = res.get("json") or {}

        print("\n=== HTTP", day, "===")
        print("HTTP status:", status)

        if status >= 400:
            print("ERROR response:")
            _json_print(js)
            print("Payload sent:")
            _json_print(res.get("payload"))
            continue

        keys = sorted(list(js.keys())) if isinstance(js, dict) else []
        print("Top-level keys:", keys)

        summary_obj = js.get("summary") if isinstance(js, dict) else None
        dist_obj = js.get("distribution") if isinstance(js, dict) else None

        excerpt = {
            "ok": js.get("ok") if isinstance(js, dict) else None,
            "summary": summary_obj,
            "distribution": dist_obj,
            "rows_len": _safe_len(js.get("rows")) if isinstance(js, dict) else 0,
            "signals_len": _safe_len(js.get("signals")) if isinstance(js, dict) else 0,
            "trades_len": _safe_len(js.get("trades")) if isinstance(js, dict) else 0,
        }
        _json_print(excerpt)

        if args.print_days and args.show_response:
            print("Full response:")
            _json_print(js)

        if isinstance(summary_obj, dict) and isinstance(dist_obj, dict):
            t = int(summary_obj.get("total_trades") or summary_obj.get("n_trades") or 0)
            all_trades += t
            wins += int(dist_obj.get("TP1", 0)) + int(dist_obj.get("TP2", 0))

            for k in agg_dist:
                agg_dist[k] += int(dist_obj.get(k, 0))

            rr_avgs.append(float(summary_obj.get("avg_rr") or 0.0))
            rr_meds.append(float(summary_obj.get("median_rr") or 0.0))

    if (d2 > d1) and all_trades >= 0:
        grand = {
            "range": {"start": d1.isoformat(), "end": d2.isoformat()},
            "grand": {
                "total_trades": all_trades,
                "winrate": (wins / all_trades) if all_trades else 0.0,
                "avg_rr_avg_of_days": (sum(rr_avgs) / len(rr_avgs)) if rr_avgs else 0.0,
                "median_rr_avg_of_days": (sum(rr_meds) / len(rr_meds)) if rr_meds else 0.0,
                "distribution": agg_dist,
            },
        }
        print("\n=== HTTP GRAND SUMMARY ===")
        _json_print(grand)

    return 0


# ------------------------------
# Local mode
# ------------------------------
def run_local_test(args) -> int:
    root = _ensure_project_root_on_syspath()

    try:
        from sqlalchemy import and_, select  # type: ignore
        from sqlalchemy.orm import sessionmaker  # type: ignore

        try:
            from backend.db.session import SessionLocal  # type: ignore
        except Exception:
            SessionLocal = None  # type: ignore

        from backend.db import models as m  # type: ignore
        from backend.screener.engine import run_screening_real  # type: ignore

        try:
            from backend.screener.engine import MODE_PROFILES, MODE_DEFAULT  # type: ignore
        except Exception:
            MODE_PROFILES, MODE_DEFAULT = {}, "intraday"  # type: ignore

        if SessionLocal is None:
            from backend.db.session import engine  # type: ignore
            SessionLocal = sessionmaker(bind=engine)  # type: ignore

    except Exception as e:
        print("ERROR: gagal import modul backend.")
        print("Project root detected:", str(root))
        print("Detail:", repr(e))
        return 2

    if args.start and args.end:
        d1 = _parse_date(args.start)
        d2 = _parse_date(args.end)
    else:
        d1 = d2 = _parse_date(args.date)

    mm = (args.mode or "").strip().lower()
    if mm == "long":
        mm = "swing"
    prof = (MODE_PROFILES or {}).get(mm) or (MODE_PROFILES or {}).get(MODE_DEFAULT) or {}
    max_hold = int(args.max_hold or prof.get("max_hold", 24))

    delta = _INTERVAL_DELTA.get(args.interval)
    if delta is None:
        print("ERROR: interval tidak valid:", args.interval)
        return 2

    grand_trades: List[Dict[str, Any]] = []

    with SessionLocal() as db:
        def load_future_high_low(symbol: str, interval: str, entry_ts: datetime, need_bars: int) -> List[Tuple[datetime, float, float]]:
            # pastikan entry_ts WIB-aware
            if entry_ts.tzinfo is None:
                entry_ts = entry_ts.replace(tzinfo=TZ_WIB)
            else:
                entry_ts = entry_ts.astimezone(TZ_WIB)

            q = (
                select(m.StockPrice.ts, m.StockPrice.high, m.StockPrice.low)
                .where(
                    and_(
                        m.StockPrice.symbol == symbol,
                        m.StockPrice.interval == interval,
                        m.StockPrice.ts > entry_ts,
                        )
                )
                .order_by(m.StockPrice.ts.asc())
                .limit(int(need_bars))
            )
            rows = db.execute(q).all()
            out: List[Tuple[datetime, float, float]] = []
            for ts, hi, lo in rows:
                out.append((ts, float(hi or float("-inf")), float(lo or float("inf"))))
            return out

        for d in _daterange(d1, d2):
            day_str = d.isoformat()

            sig_rows = run_screening_real(
                db=db,
                mode=args.mode,
                interval=args.interval,
                date=day_str,
                symbols=args.symbols_list,
                min_rr=float(args.min_rr),
                lookback_bars=int(args.lookback_bars),
                preset_name=args.preset,
                use_preset=True if args.preset else False,
                override_params=None,
                runtime={"compute_subset": True, "run_id": f"test_preview_backtest_{day_str}"},
            )

            trades: List[Dict[str, Any]] = []
            skipped_ts = 0

            for s in sig_rows:
                if not isinstance(s, dict):
                    continue

                ts_sig = _extract_signal_ts(s)
                if not isinstance(ts_sig, datetime):
                    skipped_ts += 1
                    continue

                sym = (s.get("symbol") or "").strip().upper()
                if not sym:
                    continue

                entry = float(s.get("entry") or 0.0)
                tp1 = float(s.get("tp1") or 0.0)
                tp2 = float(s.get("tp2") or 0.0)
                cl = float(s.get("cl") or 0.0)

                fut = load_future_high_low(sym, args.interval, ts_sig, max_hold)
                out, bars, exit_ts = eval_trade_outcome(fut, tp1=tp1, tp2=tp2, cl=cl, max_hold=max_hold)
                rr = realized_rr(entry, tp1, tp2, cl, out)

                trades.append({
                    "symbol": sym,
                    "interval": args.interval,
                    "ts_entry": ts_sig.isoformat(),
                    "entry": entry,
                    "tp1": tp1,
                    "tp2": tp2,
                    "cl": cl,
                    "outcome": out,
                    "hold_bars": bars,
                    "exit_ts": exit_ts.isoformat() if exit_ts else None,
                    "rr_realized": float(rr),
                    "rr_planned": float(s.get("rr_ratio") or 0.0),
                    "reason": s.get("reason"),
                })

            day_pack = {
                "date": day_str,
                "signals": len(sig_rows),
                "skipped_due_to_ts_parse": skipped_ts,
                **summarize(trades),
            }

            if args.print_days:
                print("\n=== LOCAL", day_str, "===")
                _json_print(day_pack)

            # DEBUG KRITIS: sinyal ada tapi trades 0 -> hampir pasti mismatch field/tipe timestamp
            if len(sig_rows) > 0 and len(trades) == 0:
                print("\n[DEBUG] signals > 0 tetapi trades = 0. Sample 3 sinyal pertama:")
                for ss in sig_rows[:3]:
                    if isinstance(ss, dict):
                        sample = {
                            "keys": sorted(list(ss.keys())),
                            "ts_signal_dt": str(type(ss.get("ts_signal_dt"))),
                            "ts_signal": str(type(ss.get("ts_signal"))),
                            "ts": str(type(ss.get("ts"))),
                            "timestamp": str(type(ss.get("timestamp"))),
                            "example_values": {
                                "ts_signal_dt": ss.get("ts_signal_dt"),
                                "ts_signal": ss.get("ts_signal"),
                                "ts": ss.get("ts"),
                                "timestamp": ss.get("timestamp"),
                            }
                        }
                        _json_print(sample)
                    else:
                        _json_print({"type": str(type(ss)), "value": str(ss)[:200]})

            if args.print_signals and trades:
                print(f"\n[LOCAL sample trades] show up to {int(args.print_signals)}")
                for t in trades[: int(args.print_signals)]:
                    _json_print(t)

            grand_trades.extend(trades)

    print("\n=== LOCAL GRAND SUMMARY ===")
    _json_print({
        "range": {"start": d1.isoformat(), "end": d2.isoformat()},
        **summarize(grand_trades),
    })
    return 0


# ------------------------------
# Main
# ------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()

    ap.add_argument("--http", help="Base URL API: contoh http://localhost:8000/api/v1 (opsional). Jika diisi -> HTTP mode.")
    ap.add_argument("--mode", default="intraday", choices=["long", "swing", "intraday", "scalping"])
    ap.add_argument("--interval", default="1h", choices=list(_INTERVAL_DELTA.keys()))
    ap.add_argument("--preset", default=None, help="Nama preset, mis: OneClick-Preset-Intraday@REG-UNK")
    ap.add_argument("--min-rr", dest="min_rr", default=1.0, type=float)

    ap.add_argument("--lookback-bars", dest="lookback_bars", default=300, type=int)

    ap.add_argument("--date", default=None, help="YYYY-MM-DD (single day)")
    ap.add_argument("--start", default=None, help="YYYY-MM-DD (multi-day)")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD (multi-day)")

    ap.add_argument("--symbols", default="", help="CSV symbols, mis: RAJA,BBCA (wajib)")
    ap.add_argument("--topn", default=None, type=int, help="Top N picks (opsional)")
    ap.add_argument("--timeout", default=180, type=int, help="HTTP timeout seconds")

    ap.add_argument("--max-hold", dest="max_hold", default=None, type=int, help="Override max_hold bars (local)")
    ap.add_argument("--print-signals", default=3, type=int, help="Local: print N sample trades per hari")
    ap.add_argument("--print-days", action="store_true", help="Print ringkasan harian (single/multi-day)")

    ap.add_argument("--indicators-json", dest="indicators_json", default=None, help="Override indicators JSON (tanpa preset)")

    ap.add_argument("--show-response", action="store_true", help="HTTP: print full response JSON (bisa besar).")

    args = ap.parse_args()

    if not args.date and not (args.start and args.end):
        ap.error("wajib isi --date atau --start & --end")

    args.symbols_list = [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()]
    if not args.symbols_list:
        ap.error("wajib isi --symbols, contoh: --symbols RAJA atau --symbols RAJA,BBCA")

    if args.http:
        return run_http_test(args)

    return run_local_test(args)


if __name__ == "__main__":
    raise SystemExit(main())
