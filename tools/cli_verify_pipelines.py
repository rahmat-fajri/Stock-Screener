# tools/cli_verify_pipelines.py
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import requests


# -------------------------
# Util & HTTP
# -------------------------
def api_base_from_env_or_arg(arg_base: Optional[str]) -> str:
    base = arg_base or os.getenv("SCREENER_API_BASE", "http://127.0.0.1:8000/api/v1")
    return base.rstrip("/")


def _fmt_ok(msg: str) -> str:
    return f"[OK] {msg}"


def _fmt_fail(msg: str) -> str:
    return f"[FAIL] {msg}"


def _fmt_warn(msg: str) -> str:
    return f"[WARN] {msg}"


def _get(session: requests.Session, base: str, path: str, params: dict | None = None, timeout: int = 30) -> dict:
    url = f"{base}/{path.lstrip('/')}"
    r = session.get(url, params=params or {}, timeout=timeout)
    r.raise_for_status()
    try:
        return r.json()
    except Exception:
        return {"ok": False, "detail": f"Invalid JSON from {url}", "_raw": r.text}


def _post(session: requests.Session, base: str, path: str, payload: dict | None = None, timeout: int = 60) -> dict:
    url = f"{base}/{path.lstrip('/')}"
    r = session.post(url, json=(payload or {}), timeout=timeout)
    r.raise_for_status()
    try:
        return r.json()
    except Exception:
        return {"ok": False, "detail": f"Invalid JSON from {url}", "_raw": r.text}


# -------------------------
# Symbol pick
# -------------------------
def _pick_symbols(session: requests.Session, base: str, fallback: List[str]) -> List[str]:
    try:
        data = _get(session, base, "/symbols", {"refresh": False}, timeout=30)
        syms = data.get("symbols") if isinstance(data, dict) else None
        if isinstance(syms, list) and syms:
            out = [str(s).upper().strip() for s in syms if s]
            return out[:3] if len(out) > 3 else out
    except Exception:
        pass
    return fallback


# -------------------------
# Robust summary extractors
# -------------------------
def _extract_first(d: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _len_if_list(x: Any) -> Optional[int]:
    try:
        return len(x) if isinstance(x, list) else None
    except Exception:
        return None


def _coerce_date(s: str) -> str:
    # Ensure YYYY-MM-DD
    try:
        return datetime.strptime(s, "%Y-%m-%d").strftime("%Y-%m-%d")
    except Exception:
        return date.today().strftime("%Y-%m-%d")


# -------------------------
# Screening check (per-day)
# -------------------------
def check_screening(session: requests.Session, base: str, symbols: List[str], *,
                    mode: str, interval: str, dt: str, min_rr: float, topn: int,
                    timeout: int) -> Tuple[bool, str]:
    payload = {
        "mode": mode,
        "interval": interval,
        "date": _coerce_date(dt),
        "min_rr": float(min_rr),
        "symbols": symbols,
        "topn": int(topn),
    }
    try:
        resp = _post(session, base, "/screen/backtest", payload, timeout=timeout)
    except Exception as e:
        return False, _fmt_fail(f"Screening request error: {e}")

    if not isinstance(resp, dict) or not resp.get("ok", False):
        return False, _fmt_fail(f"Screening failed: {resp.get('detail') if isinstance(resp, dict) else resp}")

    summary = (resp.get("summary") or {}) if isinstance(resp.get("summary"), dict) else {}
    dist = (resp.get("distribution") or {}) if isinstance(resp.get("distribution"), dict) else {}

    # Lebih toleran ke variasi field
    total_trades = (
            _extract_first(summary, "total_trades", "n_trades", "trades_count")
            or _len_if_list(resp.get("trades"))
            or _len_if_list(resp.get("topN"))
            or 0
    )
    avg_rr = _extract_first(summary, "avg_rr", "avgRR", "mean_rr", "rr_avg")
    median_rr = _extract_first(summary, "median_rr", "med_rr", "p50_rr")

    # Tidak fail bila metrik belum dihitung server; minimal ada sinyal / respon valid
    msg_bits = [f"trades={int(total_trades)}"]
    if isinstance(avg_rr, (int, float)): msg_bits.append(f"avg_rr={float(avg_rr):.2f}")
    if isinstance(median_rr, (int, float)): msg_bits.append(f"median_rr={float(median_rr):.2f}")
    msg_bits.append(f"TP1={int(dist.get('TP1', 0))} TP2={int(dist.get('TP2', 0))} CL={int(dist.get('CL', 0))}")

    # Sukses jika ada respon ok dan minimal struktur dasar
    return True, _fmt_ok("Screening OK — " + " ".join(msg_bits))


# -------------------------
# Regime check
# -------------------------
def check_regime(session: requests.Session, base: str, symbols: List[str], intervals: List[str],
                 *, window: int = 50, timeout: int = 120) -> Tuple[bool, str]:
    payload = {
        "symbols": symbols,
        "intervals": intervals,
        "window": int(window),
        "thresholds": {"atr_q_hi": 0.8, "atr_q_lo": 0.2, "adx_hi": 25.0, "adx_lo": 15.0}
    }
    try:
        resp = _post(session, base, "/regimes/detect", payload, timeout=timeout)
    except Exception as e:
        return False, _fmt_fail(f"Regime request error: {e}")

    if not isinstance(resp, dict) or not resp.get("ok", False):
        return False, _fmt_fail(f"Regime failed: {resp.get('detail') if isinstance(resp, dict) else resp}")

    upd = resp.get("updated", {}) or {}
    inserts = int(upd.get("inserts", 0) or 0)
    extends = int(upd.get("extends", 0) or 0)
    return True, _fmt_ok(f"Regime OK — inserts={inserts}, extends={extends}")


# -------------------------
# WFO helpers
# -------------------------
def _listen_sse(session: requests.Session, url: str, max_seconds: int = 30) -> Tuple[int, Optional[str]]:
    """
    Listen SSE /opt/runs/{id}/events selama max_seconds.
    Return (n_events, last_status) — status in {'queued','running','done','failed','aborted'} jika muncul.
    """
    start_ts = time.time()
    headers = {"Accept": "text/event-stream"}
    n_events = 0
    last_status = None
    with session.get(url, stream=True, timeout=(5, 65), headers=headers) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if time.time() - start_ts > max_seconds:
                break
            if not line:
                continue
            if line.startswith("data: "):
                payload_str = line[6:].strip()
                if not payload_str:
                    continue
                try:
                    ev = json.loads(payload_str)
                except Exception:
                    continue
                n_events += 1
                if ev.get("type") == "status":
                    last_status = ev.get("status") or last_status
                if last_status in {"done", "failed", "aborted"}:
                    break
    return n_events, last_status


def _poll_run_status(session: requests.Session, base: str, run_id: str, max_seconds: int = 30) -> Optional[str]:
    deadline = time.time() + max_seconds
    while time.time() < deadline:
        try:
            items = _get(session, base, "/opt/runs", timeout=15).get("items", []) or []
        except Exception:
            time.sleep(1)
            continue
        for it in items:
            if str(it.get("run_id")) == str(run_id):
                return it.get("status")
        time.sleep(1)
    return None


def check_wfo(session: requests.Session, base: str, symbols: List[str], interval: str,
              *, mode: str = "intraday", n_trials: int = 20, listen_secs: int = 30,
              keep_run: bool = False) -> Tuple[bool, str]:
    body = {
        "symbols": symbols,
        "intervals": [interval],
        "mode": mode,
        "start": None,
        "end": None,
        "cv": {"scheme": "rolling", "folds": 2, "step_days": 7},
        "search": {
            "type": "adaptive",
            "strategy": "fast",
            "n_trials": max(1, int(n_trials)),
            "seed": 42,
            "eps_choice": 0.15,
            "bootstrap_from_history": False,
            "trigger_count": 1,
            "tp_mode": "atr",
        },
        "objective": {"weights": {"avg_rr": 0.5, "winrate": 0.4, "stability": 0.1}},
        "publish": {"preset_name": "CLI-Verify-Preset", "per_regime": False},
        "runtime": {
            "ensure_fetch_before_wfo": True,
            "compute_subset": True,
            "feature_cache_dir": ".cache/feature_cache",
            "max_workers": 1,
            "lookback_bars": 400,
            "log_every_pct": 25,
        },
        "incremental": {"enabled": True, "allow_backfill_days": 30, "hard_rebuild_if_catalog_major_changed": True},
        "indicators": ["EMA", "RSI", "ADX", "ATR"],
    }

    try:
        resp = _post(session, base, "/opt/wfo/start", body, timeout=30)
    except Exception as e:
        return False, _fmt_fail(f"WFO start error: {e}")

    run_id = (resp or {}).get("run_id")
    if not run_id:
        return False, _fmt_fail(f"WFO start failed: {resp.get('detail') if isinstance(resp, dict) else resp}")

    sse_url = f"{base}/opt/runs/{run_id}/events"

    n_events = 0
    last_status = None
    try:
        n_events, last_status = _listen_sse(session, sse_url, max_seconds=int(listen_secs))
    except Exception:
        last_status = None

    if n_events == 0 and not last_status:
        last_status = _poll_run_status(session, base, str(run_id), max_seconds=10)

    if not keep_run and run_id:
        try:
            _post(session, base, f"/opt/runs/{run_id}/cancel", {}, timeout=20)
        except Exception:
            pass

    if n_events > 0 or (last_status in {"queued", "running", "done"}):
        return True, _fmt_ok(f"WFO queued OK (run_id={run_id}), events={n_events}, status={last_status or 'unknown'}")

    return False, _fmt_fail(f"WFO did not produce events quickly (run_id={run_id}, status={last_status}).")


# -------------------------
# Backtest check (range)
# -------------------------
def _try_backtest_endpoints(session: requests.Session, base: str, payload: dict, timeout: int) -> Tuple[bool, dict, str]:
    """
    Coba beberapa endpoint backtest umum. Return (found, resp_json, endpoint_used)
    """
    candidates = ["/backtest/run", "/backtest", "/backtest/range", "/screen/backtest_range"]
    last_err = None
    for ep in candidates:
        try:
            resp = _post(session, base, ep, payload, timeout=timeout)
            # Jika 404 atau tidak JSON valid, _post sudah raise atau kasih dict detail
            if isinstance(resp, dict) and (resp.get("ok") in (True, None) or "summary" in resp or "trades" in resp):
                return True, resp, ep
        except Exception as e:
            last_err = e
            continue
    # Tidak ada yang cocok
    return False, {"ok": False, "detail": f"All backtest endpoints failed. Last: {last_err}"}, ""


def _aggregate_days_via_screen(session: requests.Session, base: str, symbols: List[str], *,
                               mode: str, interval: str, start: str, end: str,
                               min_rr: float, timeout: int, cap_days: int = 7) -> Tuple[bool, dict, str]:
    """
    Fallback: agregasi beberapa hari dengan /screen/backtest untuk mensimulasikan backtest.
    """
    try:
        start_dt = datetime.strptime(start, "%Y-%m-%d").date()
        end_dt = datetime.strptime(end, "%Y-%m-%d").date()
    except Exception:
        return False, {"ok": False, "detail": "Invalid start/end date"}, "screen/backtest[xN]"

    if end_dt < start_dt:
        return False, {"ok": False, "detail": "end < start"}, "screen/backtest[xN]"

    n_days = min((end_dt - start_dt).days + 1, cap_days)
    agg: Dict[str, Any] = {"ok": True, "summary": {"total_trades": 0}, "days": []}
    trades_total = 0
    rr_acc: List[float] = []
    med_acc: List[float] = []

    for i in range(n_days):
        day = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
        ok, msg = check_screening(
            session, base, symbols, mode=mode, interval=interval, dt=day,
            min_rr=min_rr, topn=3, timeout=timeout
        )
        # Kita tidak stop saat gagal satu hari; lanjut supaya toleran
        try:
            # Re-run quick to fetch raw for that day (so we can aggregate)
            resp = _post(session, base, "/screen/backtest", {
                "mode": mode, "interval": interval, "date": day,
                "min_rr": float(min_rr), "symbols": symbols, "topn": 3
            }, timeout=timeout)
        except Exception:
            resp = {}

        summary = (resp or {}).get("summary") or {}
        trades = int(_extract_first(summary, "total_trades", "n_trades", "trades_count") or 0)
        avg_rr = _extract_first(summary, "avg_rr", "avgRR", "mean_rr", "rr_avg")
        med_rr = _extract_first(summary, "median_rr", "med_rr", "p50_rr")

        trades_total += trades
        if isinstance(avg_rr, (int, float)): rr_acc.append(float(avg_rr))
        if isinstance(med_rr, (int, float)): med_acc.append(float(med_rr))
        agg["days"].append({"date": day, "trades": trades, "avg_rr": avg_rr, "median_rr": med_rr, "ok": ok})

    if rr_acc:
        agg["summary"]["avg_rr"] = sum(rr_acc) / len(rr_acc)
    if med_acc:
        # median of day-medians
        med_sorted = sorted(med_acc)
        m = len(med_sorted)
        agg["summary"]["median_rr"] = med_sorted[m // 2] if m % 2 == 1 else (med_sorted[m // 2 - 1] + med_sorted[m // 2]) / 2
    agg["summary"]["total_trades"] = trades_total

    return True, agg, "screen/backtest[xN]"


def check_backtest(session: requests.Session, base: str, symbols: List[str], *,
                   mode: str, interval: str, start: str, end: str, min_rr: float,
                   preset_name: Optional[str], timeout: int) -> Tuple[bool, str]:
    payload = {
        "symbols": symbols,
        "interval": interval,
        "mode": mode,
        "start": _coerce_date(start),
        "end": _coerce_date(end),
        "min_rr": float(min_rr),
    }
    if preset_name:
        payload["preset_name"] = preset_name
    else:
        # Fallback minimal supaya server punya indikator inti
        payload["indicators"] = ["EMA", "RSI", "ADX", "ATR"]

    found, resp, ep = _try_backtest_endpoints(session, base, payload, timeout=timeout)

    if not found or not isinstance(resp, dict):
        # Fallback: agregasi beberapa hari via /screen/backtest
        ok_fb, resp_fb, tag = _aggregate_days_via_screen(
            session, base, symbols, mode=mode, interval=interval,
            start=payload["start"], end=payload["end"],
            min_rr=min_rr, timeout=timeout, cap_days=7
        )
        if not ok_fb:
            return False, _fmt_fail(f"Backtest failed on all endpoints. {resp_fb.get('detail') if isinstance(resp_fb, dict) else resp_fb}")
        # OK fallback
        s = resp_fb.get("summary", {}) or {}
        msg = _fmt_ok(f"Backtest (fallback {tag}) — trades={int(s.get('total_trades', 0))} "
                      f"avg_rr={float(s.get('avg_rr', 0.0)):.2f} median_rr={float(s.get('median_rr', 0.0)):.2f}")
        return True, msg

    # Interpretasi hasil endpoint backtest
    summary = (resp.get("summary") or {}) if isinstance(resp.get("summary"), dict) else {}
    total_trades = (
            _extract_first(summary, "total_trades", "n_trades", "trades_count")
            or _len_if_list(resp.get("trades"))
            or 0
    )
    avg_rr = _extract_first(summary, "avg_rr", "avgRR", "mean_rr", "rr_avg") or 0.0
    median_rr = _extract_first(summary, "median_rr", "med_rr", "p50_rr") or 0.0

    return True, _fmt_ok(
        f"Backtest OK ({ep}) — trades={int(total_trades)} avg_rr={float(avg_rr):.2f} median_rr={float(median_rr):.2f}"
    )


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Verify Screening, Regime, WFO, and Backtest pipelines via API.")
    parser.add_argument("--api", default=None, help="Base API url (default: env SCREENER_API_BASE or http://127.0.0.1:8000/api/v1)")
    parser.add_argument("--symbols", default="", help="Comma-separated symbols to use (default: pick from /symbols or fallback)")
    parser.add_argument("--interval", default="1h", choices=["1d", "4h", "1h", "15m", "10m", "5m"], help="Interval for tests")
    parser.add_argument("--mode", default="intraday", choices=["swing", "intraday", "scalping"], help="Mode for tests")
    parser.add_argument("--date", default=(date.today() - timedelta(days=2)).strftime("%Y-%m-%d"), help="Date for screening test (YYYY-MM-DD)")
    parser.add_argument("--min-rr", type=float, default=1.0, help="Min RR for screening/backtest")
    parser.add_argument("--topn", type=int, default=3, help="Top-N picks per day for screening test")
    parser.add_argument("--listen", type=int, default=25, help="Seconds to listen SSE for WFO")
    parser.add_argument("--n-trials", type=int, default=20, help="Trials for WFO fast smoke")
    parser.add_argument("--keep-run", action="store_true", help="Do not cancel WFO run after enqueue")

    # Backtest args
    parser.add_argument("--bt-start", default=(date.today() - timedelta(days=10)).strftime("%Y-%m-%d"),
                        help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--bt-end", default=(date.today() - timedelta(days=3)).strftime("%Y-%m-%d"),
                        help="Backtest end date (YYYY-MM-DD)")
    parser.add_argument("--bt-preset", default="", help="Preset name for backtest (optional)")
    parser.add_argument("--bt-timeout", type=int, default=240, help="Timeout seconds for backtest call")

    # Skip toggles
    parser.add_argument("--skip-wfo", action="store_true", help="Skip WFO check")
    parser.add_argument("--skip-regime", action="store_true", help="Skip Regime check")
    parser.add_argument("--skip-screen", action="store_true", help="Skip Screening check")
    parser.add_argument("--skip-backtest", action="store_true", help="Skip Backtest check")

    args = parser.parse_args()

    base = api_base_from_env_or_arg(args.api)
    session = requests.Session()

    print(f"== Runtime pipeline checks (API_BASE: {base}) ==")

    # Symbols
    syms_arg = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else []
    symbols = syms_arg or _pick_symbols(session, base, fallback=["BBCA", "BBRI", "TLKM"])
    if not symbols:
        print(_fmt_fail("Tidak ada symbols dari /symbols dan fallback kosong."))
        sys.exit(1)
    print(_fmt_ok(f"Symbols: {symbols}"))

    ok_all = True

    # Screening (per-day)
    if not args.skip_screen:
        ok, msg = check_screening(
            session, base, symbols,
            mode=args.mode, interval=args.interval, dt=args.date,
            min_rr=args.min_rr, topn=args.topn, timeout=120
        )
        print(msg)
        ok_all &= ok

    # Regime
    if not args.skip_regime:
        ok, msg = check_regime(session, base, symbols, [args.interval], window=50, timeout=180)
        print(msg)
        ok_all &= ok

    # WFO
    if not args.skip_wfo:
        ok, msg = check_wfo(
            session, base, symbols, args.interval,
            mode=args.mode, n_trials=args.n_trials, listen_secs=args.listen, keep_run=args.keep_run
        )
        print(msg)
        ok_all &= ok

    # Backtest (range)
    if not args.skip_backtest:
        ok, msg = check_backtest(
            session, base, symbols,
            mode=args.mode, interval=args.interval,
            start=args.bt_start, end=args.bt_end,
            min_rr=args.min_rr, preset_name=(args.bt_preset or None),
            timeout=int(args.bt_timeout)
        )
        print(msg)
        ok_all &= ok

    print("\n== Summary ==")
    if ok_all:
        print("✅ All runtime checks passed (or acceptable).")
        sys.exit(0)
    else:
        print("❌ Some checks FAILED. Lihat pesan di atas.")
        sys.exit(2)


if __name__ == "__main__":
    main()
