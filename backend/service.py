# backend/service.py
from __future__ import annotations

from typing import Optional, List, Any, Dict, Tuple
from datetime import datetime, date, timezone
from zoneinfo import ZoneInfo
import logging
import statistics

from fastapi import FastAPI, Depends, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.orm import Session
from sqlalchemy import select, and_

# DB & Session
from backend.db.session import get_db, engine
from backend.db import models as m

# Utils & domain
from backend.utils.excel_symbols import load_symbols, clear_cache
from backend.fetcher.yf_client import fetch_prices_if_needed
from backend.screener.engine import (
    run_screening_real,
    api_screen_run,  # legacy/other usage (tetap dibiarkan)
    MODE_PROFILES,
    MODE_DEFAULT,
)

from backend.screener import indicators as ind

# Routers (HTTP)
from backend.routes.bulk import router as bulk_router
from backend.routes import presets as presets_routes
from backend.routes import opt as opt_routes
from backend.routes import regimes as regimes_routes
from backend.routes import presets_publish as presets_publish_routes
from backend.routes import opt_status_fallback

# --- Init DB (tanpa Alembic untuk tahap awal) ---
m.Base.metadata.create_all(bind=engine)

# --- App ---
app = FastAPI(title="Stock Screener API", version="0.3.0")

# Mount routers (/api/v1 prefix sudah di dalam masing-masing router)
app.include_router(bulk_router)
app.include_router(presets_routes.router)
app.include_router(opt_routes.router)
app.include_router(regimes_routes.router)
app.include_router(presets_publish_routes.router)
app.include_router(opt_status_fallback.router)

# --- CORS (dev: all origins) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: batasi di production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_PREFIX = "/api/v1"
log = logging.getLogger(__name__)

TZ_WIB = ZoneInfo("Asia/Jakarta")
_ALLOWED_INTERVALS = {"1d", "4h", "1h", "15m", "10m", "5m"}


# =========================
# Schemas (request/response)
# =========================

class FetchPricesBody(BaseModel):
    symbol: str
    interval: str = Field(pattern="^(1d|4h|1h|15m|10m|5m)$")
    start: Optional[str] = None  # ISO date
    end: Optional[str] = None    # ISO date


class PriceRow(BaseModel):
    ts: datetime
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    volume: Optional[float] = None


class PricesResponse(BaseModel):
    symbol: str
    interval: str
    rows: List[PriceRow]
    next_cursor: Optional[str] = None


# (legacy, masih dipakai beberapa tempat)
class ScreenRunBody(BaseModel):
    mode: str
    interval: str = Field(pattern="^(1d|4h|1h|15m|10m|5m)$")
    date: Optional[str] = None  # anchor date (YYYY-MM-DD)

    # >>> penting: payload indikator dinamis (nama -> config)
    indicators: Dict[str, Any] = Field(default_factory=dict)

    tp: Dict[str, Any] = Field(default_factory=dict)
    cl: Dict[str, Any] = Field(default_factory=dict)
    min_rr: Optional[float] = 1.0
    use_ml: Optional[bool] = False
    symbols: Optional[List[str]] = None
    lookback_bars: Optional[int] = 300


# === SoT 3.5: Preview Backtest (per-hari, ringan) ===
class PreviewBacktestBody(BaseModel):
    # terima "long" untuk kompat UI, akan dinormalisasi -> "swing"
    mode: str = Field(pattern="^(long|swing|intraday|scalping)$", default="long")

    # Terima list intervals (SoT) atau fallback dari single 'interval'
    intervals: Optional[List[str]] = None
    interval: Optional[str] = Field(default=None, pattern="^(1d|4h|1h|15m|10m|5m)$")

    # Tanggal anchor (YYYY-MM-DD); UI memanggil per-hari
    date: Optional[str] = None

    # Screening params
    min_rr: float = 1.0
    lookback_bars: int = 300
    symbols: Optional[List[str]] = None

    # Preset & override (DB-first preset)
    preset_name: Optional[str] = None
    use_preset: Optional[bool] = True
    override_params: Optional[Dict[str, Any]] = None

    # kompat: UI lama/opsional
    indicators: Optional[Dict[str, Any]] = None

    # kompat UI 4_Data_Learning.py: UI mengirim "override"
    override: Optional[Dict[str, Any]] = None

    # UI hint
    topn: Optional[int] = None

    model_config = {
        "extra": "ignore",
    }

    @model_validator(mode="after")
    def _normalize(self) -> "PreviewBacktestBody":
        # Normalisasi intervals dari single interval
        if (not self.intervals) and self.interval:
            self.intervals = [self.interval]
        if not self.intervals:
            self.intervals = ["1h"]

        # Filter intervals valid
        self.intervals = [iv for iv in self.intervals if iv in _ALLOWED_INTERVALS]
        if not self.intervals:
            self.intervals = ["1h"]

        # Alihkan override/indicators -> override_params bila override_params kosong
        if self.override_params is None:
            if self.override:
                self.override_params = self.override
            elif self.indicators:
                self.override_params = self.indicators

        # Jika tidak ada preset_name tapi ada override_params -> asumsi use_preset False
        if (not self.preset_name) and self.override_params and (self.use_preset is None):
            self.use_preset = False

        return self


# ================
# Helpers (Backtest preview)
# ================

def _today_wib() -> date:
    return datetime.now(TZ_WIB).date()

def _parse_day(s: Optional[str]) -> date:
    if not s:
        return _today_wib()
    try:
        return date.fromisoformat(str(s)[:10])
    except Exception:
        return _today_wib()

def _normalize_mode(mode: str) -> str:
    mm = (mode or "").strip().lower()
    if mm == "long":
        return "swing"
    if mm not in MODE_PROFILES:
        return MODE_DEFAULT
    return mm

def _tz_aware(dt: datetime) -> datetime:
    # DB StockPrice.ts adalah timestamptz; pastikan dt tz-aware.
    if dt.tzinfo is None:
        return dt.replace(tzinfo=TZ_WIB)
    return dt

def _eval_outcome_rows(
        rows: List[Tuple[datetime, Optional[float], Optional[float], Optional[float]]],
        *,
        entry: float,
        tp1: float,
        tp2: float,
        cl: float,
) -> Tuple[str, Optional[datetime], float]:
    """
    Evaluasi konservatif:
      - Jika CL kena pada bar yang sama, dianggap terjadi terlebih dahulu (CL prioritas).
      - Lalu TP2.
      - Lalu TP1.
      - Jika tidak, TIMEOUT dan exit di close bar terakhir (RR=0 default).
    Return: (outcome, exit_ts, rr_realized)
    """
    risk = float(entry - cl) if cl is not None else 0.0
    if risk <= 0:
        risk = 0.0

    for (ts, hi, lo, close) in rows:
        hi_v = float(hi) if hi is not None else float("-inf")
        lo_v = float(lo) if lo is not None else float("inf")

        if cl and lo_v <= cl:
            # CL
            rr = -1.0 if risk > 0 else 0.0
            return "CL", ts, rr

        if tp2 and hi_v >= tp2:
            rr = (tp2 - entry) / risk if risk > 0 else 0.0
            return "TP2", ts, float(rr)

        if tp1 and hi_v >= tp1:
            rr = (tp1 - entry) / risk if risk > 0 else 0.0
            return "TP1", ts, float(rr)

    # TIMEOUT
    if rows:
        last_ts, _, _, last_close = rows[-1]
        _ = float(last_close) if last_close is not None else entry
        return "TIMEOUT", last_ts, 0.0
    return "TIMEOUT", None, 0.0

def _summarize_trades(trades: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, int]]:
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

    summary = {
        "total_trades": total,   # UI memakai ini
        "n_trades": total,       # fallback
        "winrate": float(winrate),
        "avg_rr": float(avg_rr),
        "median_rr": float(median_rr),
    }
    return summary, dist


# ================
# Public Endpoints
# ================

# Indicators catalog (SoT 3.2)
@app.get(f"{BASE_PREFIX}/indicators")
def get_catalog_route():
    return ind.get_catalog()

# Health
@app.get(f"{BASE_PREFIX}/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": "0.3.0"}

# Symbols (Excel/Cache di backend.utils.excel_symbols)
@app.get(f"{BASE_PREFIX}/symbols")
def get_symbols(
        q: str | None = Query(default=None),
        refresh: bool = Query(default=False, description="Clear cache & reload Excel"),
) -> dict:
    if refresh:
        clear_cache()
    try:
        syms = load_symbols()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memuat symbols: {e}")
    if q:
        ql = q.strip().upper()
        syms = [s for s in syms if ql in s]
    return {"symbols": syms}

# Fetch prices (DB-first upsert via fetcher)
@app.post(f"{BASE_PREFIX}/prices/fetch")
def post_prices_fetch(body: FetchPricesBody, db: Session = Depends(get_db)) -> dict[str, Any]:
    status = fetch_prices_if_needed(
        db=db,
        symbol=body.symbol,
        interval=body.interval,
        start=body.start,
        end=body.end,
    )
    return status

# Read prices (from DB)
@app.get(f"{BASE_PREFIX}/prices", response_model=PricesResponse)
def get_prices(
        symbol: str = Query(...),
        interval: str = Query(..., pattern="^(1d|4h|1h|15m|10m|5m)$"),
        start: Optional[str] = None,
        end: Optional[str] = None,
        limit: int = Query(1000, ge=1, le=10000),
        db: Session = Depends(get_db),
):
    stmt = select(m.StockPrice).where(
        m.StockPrice.symbol == symbol,
        m.StockPrice.interval == interval
    )
    if start:
        stmt = stmt.where(m.StockPrice.ts >= start)
    if end:
        stmt = stmt.where(m.StockPrice.ts <= end)
    stmt = stmt.order_by(m.StockPrice.ts.asc()).limit(limit)

    rows = db.execute(stmt).scalars().all()
    out = [
        PriceRow(ts=r.ts, open=r.open, high=r.high, low=r.low, close=r.close, volume=r.volume)
        for r in rows
    ]
    return PricesResponse(symbol=symbol, interval=interval, rows=out, next_cursor=None)

# (Legacy helper) direct screen run for 1 interval
@app.post(f"{BASE_PREFIX}/screen/run")
def post_screen_run(body: ScreenRunBody, db: Session = Depends(get_db)) -> dict[str, Any]:
    """
    Penting:
    - Meneruskan payload indikator dinamis (body.indicators) apa adanya ke engine
      melalui 'override_params'. Tidak ada penyempitan ke baseline di layer service.
    """
    syms = body.symbols or load_symbols()
    if not syms:
        raise HTTPException(status_code=422, detail="Daftar symbols kosong")
    try:
        signals = run_screening_real(
            db=db,
            mode=body.mode,
            interval=body.interval,
            date=body.date,
            symbols=syms,
            min_rr=body.min_rr or 1.0,
            lookback_bars=int(body.lookback_bars or 300),
            # >>> pass-through indikator dinamis dari UI
            override_params=body.indicators or {},
            # Tidak set use_preset & preset_name pada jalur legacy ini,
            # agar engine menganggap override_params sebagai sumber utama.
        )
        return {"signals": signals}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal screening: {e}")

# === SoT 3.5: Preview Backtest (benar-benar evaluasi TP/CL, output summary+distribution) ===
@app.post(f"{BASE_PREFIX}/screen/backtest")
def post_screen_backtest_v2(body: PreviewBacktestBody, db: Session = Depends(get_db)) -> dict[str, Any]:
    """
    Kontrak output untuk UI (wajib):
      {
        "ok": true,
        "summary": {"total_trades": N, "winrate": 0.xx, "avg_rr": x, "median_rr": y, ...},
        "distribution": {"TP2": a, "TP1": b, "CL": c, "TIMEOUT": d},
        "signals": [...],   # opsional (untuk debug)
        "trades": [...]     # opsional (untuk debug)
      }

    Catatan:
    - Endpoint ini TIDAK melakukan persist (tidak insert signals/indicator_stats).
    - Outcome dihitung berdasarkan forward bars (<= max_hold bars) pada tabel stock_prices.
    """
    symbols = body.symbols or load_symbols()
    if not symbols:
        raise HTTPException(status_code=422, detail="Daftar symbols kosong")

    mode = _normalize_mode(body.mode)
    prof = MODE_PROFILES.get(mode) or MODE_PROFILES.get(MODE_DEFAULT) or {}
    max_hold = int(prof.get("max_hold", 24))

    intervals = [iv for iv in (body.intervals or ["1h"]) if iv in _ALLOWED_INTERVALS]
    if not intervals:
        intervals = ["1h"]

    day = _parse_day(body.date)
    day_str = day.isoformat()

    # runtime untuk caching subset features di engine (opsional)
    runtime = {"compute_subset": True, "run_id": f"pvbt-{day_str}-{mode}"}

    all_signals: List[Dict[str, Any]] = []
    all_trades: List[Dict[str, Any]] = []

    try:
        for iv in intervals:
            sigs = run_screening_real(
                db=db,
                mode=mode,
                interval=iv,
                date=day_str,
                symbols=symbols,
                min_rr=float(body.min_rr),
                lookback_bars=int(body.lookback_bars),
                preset_name=body.preset_name,
                use_preset=body.use_preset,
                override_params=body.override_params,
                runtime=runtime,
            )

            # Top-N (opsional)
            if body.topn and int(body.topn) > 0:
                sigs = sigs[: int(body.topn)]

            all_signals.extend(sigs)

            # evaluasi forward bars untuk tiap signal
            for s in sigs:
                sym = s.get("symbol")
                ts_entry = s.get("ts_signal_dt")
                if not sym or not isinstance(ts_entry, datetime):
                    continue

                ts_entry = _tz_aware(ts_entry)

                entry = float(s.get("entry") or 0.0)
                tp1 = float(s.get("tp1") or 0.0)
                tp2 = float(s.get("tp2") or 0.0)
                cl = float(s.get("cl") or 0.0)

                stmt = (
                    select(m.StockPrice.ts, m.StockPrice.high, m.StockPrice.low, m.StockPrice.close)
                    .where(
                        and_(
                            m.StockPrice.symbol == sym,
                            m.StockPrice.interval == iv,
                            m.StockPrice.ts > ts_entry,
                            )
                    )
                    .order_by(m.StockPrice.ts.asc())
                    .limit(max_hold)
                )
                rows = db.execute(stmt).all()

                outcome, exit_ts, rr_realized = _eval_outcome_rows(
                    rows,
                    entry=entry, tp1=tp1, tp2=tp2, cl=cl
                )

                all_trades.append({
                    "symbol": sym,
                    "interval": iv,
                    "ts_entry": ts_entry.isoformat(),
                    "entry": entry,
                    "tp1": tp1,
                    "tp2": tp2,
                    "cl": cl,
                    "outcome": outcome,
                    "exit_ts": exit_ts.isoformat() if exit_ts else None,
                    "rr_realized": float(rr_realized),
                    "rr_planned": float(s.get("rr_ratio") or 0.0),
                })

        summary, dist = _summarize_trades(all_trades)

        return {
            "ok": True,
            "summary": summary,
            "distribution": dist,
            # debug/helpful untuk UI/devtools (tidak wajib dipakai UI)
            "signals": all_signals,
            "trades": all_trades,
            "date": day_str,
            "mode": mode,
            "intervals": intervals,
            "symbols": len(symbols),
            "preset_name": body.preset_name,
            "use_preset": body.use_preset,
            "has_override": bool(body.override_params),
            "max_hold": max_hold,
        }

    except HTTPException:
        raise
    except Exception as e:
        log.exception("Error in /screen/backtest")
        raise HTTPException(status_code=500, detail=f"Gagal backtest preview: {e}")
