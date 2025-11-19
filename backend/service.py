# backend/service.py
from __future__ import annotations
from typing import Optional, List, Any, Dict
from datetime import datetime
import logging

from fastapi import FastAPI, Depends, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.orm import Session
from sqlalchemy import select

# DB & Session
from backend.db.session import get_db, engine
from backend.db import models as m

# Utils & domain
from backend.utils.excel_symbols import load_symbols, clear_cache
from backend.fetcher.yf_client import fetch_prices_if_needed
from backend.screener.engine import run_screening_real, api_screen_run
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

# === SoT 3.5: Preview Backtest (screening harian, ringan) ===
class PreviewBacktestBody(BaseModel):
    mode: str = Field(pattern="^(long|swing|intraday|scalping)$", default="long")

    # Terima list intervals (SoT) atau fallback dari single 'interval'
    intervals: Optional[List[str]] = None
    interval: Optional[str] = Field(default=None, pattern="^(1d|4h|1h|15m|10m|5m)$")

    # Tanggal anchor (YYYY-MM-DD); jika None → pakai hari ini (di engine)
    date: Optional[str] = None

    # Screening params
    min_rr: float = 1.0
    lookback_bars: int = 300
    symbols: Optional[List[str]] = None

    # Preset & override (DB-first preset)
    preset_name: Optional[str] = None
    use_preset: Optional[bool] = True
    override_params: Optional[Dict[str, Any]] = None

    # >>> kompatibilitas: UI boleh kirim "indicators" dan akan dialihkan
    indicators: Optional[Dict[str, Any]] = None

    # UI hint (diabaikan backend; aman untuk diterima)
    topn: Optional[int] = None

    @model_validator(mode="after")
    def _normalize(self) -> "PreviewBacktestBody":
        # Normalisasi intervals dari single interval
        if (not self.intervals) and self.interval:
            self.intervals = [self.interval]
        if not self.intervals:
            self.intervals = ["1h"]

        # Alihkan indicators -> override_params bila override_params kosong
        if (self.override_params is None) and (self.indicators):
            self.override_params = self.indicators

        return self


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

# === SoT 3.5: Preview Backtest (multi-interval, rank & summary) ===
@app.post(f"{BASE_PREFIX}/screen/backtest")
def post_screen_backtest_v2(body: PreviewBacktestBody, db: Session = Depends(get_db)) -> dict[str, Any]:
    """
    Mengembalikan:
      {
        "ok": true,
        "summary": {"symbols": N, "intervals": K, "signals": M, "date": "YYYY-MM-DD", "preset": "...", "use_preset": true, "has_override": false},
        "by_interval": {"1h":[...], "4h":[...]},
        "signals": [ {symbol, interval, entry, tp1, cl, rr_ratio, rank, top_pick, ...}, ... ]
      }
    """
    # Ambil symbols default jika tidak dikirim
    symbols = body.symbols or load_symbols()
    if not symbols:
        raise HTTPException(status_code=422, detail="Daftar symbols kosong")

    try:
        result = api_screen_run(
            db=db,
            symbols=symbols,
            intervals=body.intervals or ["1h"],
            mode=body.mode,
            date=body.date,
            min_rr=float(body.min_rr),
            lookback_bars=int(body.lookback_bars),
            preset_name=body.preset_name,
            use_preset=body.use_preset,
            # >>> pass-through override_params (atau hasil alih dari indicators)
            override_params=body.override_params,
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        log.exception("Error in /screen/backtest")
        raise HTTPException(status_code=500, detail=f"Gagal backtest preview: {e}")
