# backend/routes/presets_publish.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.db.session import get_db
from backend.db import models as m
from backend.db.presets_dao import upsert_indicator_preset

router = APIRouter(prefix="/api/v1", tags=["presets"])


class PublishFromRunBody(BaseModel):
    run_id: str
    preset_name: str
    strategy: str = "best_avg"  # placeholder, reserved for future selection policy
    per_regime: bool = False    # if True, rename to "<preset_name>@REG-<LABEL>"


# ----------------------------- helpers ---------------------------------

def _sanitize_regime_label(label: Optional[str]) -> str:
    """
    Normalisasi label regime agar konsisten di nama preset.
    None/empty -> "UNK"
    e.g. "Trend" -> "TREND", "range market" -> "RANGE-MARKET"
    """
    if not label:
        return "UNK"
    lab = str(label).strip()
    if not lab:
        return "UNK"
    return lab.upper().replace(" ", "-")

def _name_with_regime(base: str, regime_label: Optional[str]) -> str:
    return f"{base}@REG-{_sanitize_regime_label(regime_label)}"

def _current_regime_label(
        db: Session, symbol: str, interval: str, cache: Dict[Tuple[str, str], Optional[str]]
) -> Optional[str]:
    """
    Ambil regime terkini dari tabel SymbolRegimeCurrent untuk (symbol, interval).
    Gunakan cache sederhana agar hemat query.
    Return: label atau None jika tidak ada.
    """
    key = (symbol, interval)
    if key in cache:
        return cache[key]
    row = (
        db.query(m.SymbolRegimeCurrent)
        .filter(m.SymbolRegimeCurrent.symbol == symbol)
        .filter(m.SymbolRegimeCurrent.interval == interval)
        .one_or_none()
    )
    lbl = row.label if row else None
    cache[key] = lbl
    return lbl

def _entry_regime_hint(entry: Dict[str, Any]) -> Optional[str]:
    """
    Beberapa payload optuna/metrics bisa menyertakan petunjuk label regime,
    misalnya 'regime', 'label', atau 'current'={'label':...}.
    Jika ada, gunakan ini untuk menghindari extra query ke DB.
    """
    if not isinstance(entry, dict):
        return None
    for k in ("regime", "label", "reg_label", "regime_label"):
        if k in entry and isinstance(entry[k], str):
            return entry[k]
    cur = entry.get("current")
    if isinstance(cur, dict):
        lab = cur.get("label")
        if isinstance(lab, str):
            return lab
    return None


# ----------------------------- endpoint --------------------------------

@router.post("/presets/publish_from_opt")
def post_publish_from_opt(body: PublishFromRunBody, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Publish indicator presets dari hasil Optimasi (OptRun.metrics_json.top).

    - Membaca 'top' list dari run.metrics_json.top.
    - Menyimpan tiap entry sebagai preset indikator (per symbol+interval) via upsert_indicator_preset.
    - Jika body.per_regime == True:
        Nama preset akan dimodifikasi menjadi "<preset_name>@REG-<LABEL>" dimana LABEL diambil dari:
          1) Hint pada entry (entry.regime / entry.label / entry.current.label) bila tersedia; else
          2) Tabel m.SymbolRegimeCurrent untuk (symbol, interval); jika tetap tidak ada → REG-UNK.
    - Field 'source' akan diisi "opt:<run_id>".

    Response:
      {
        "ok": true,
        "saved": <int>,
        "details": [ ... ],
        "per_regime": <bool>,
        "base_name": "<preset_name>"
      }
    """
    run: Optional[m.OptRun] = db.query(m.OptRun).get(body.run_id)
    if not run:
        raise HTTPException(status_code=404, detail="run not found")

    metrics_json = run.metrics_json or {}
    top_list: List[Dict[str, Any]] = metrics_json.get("top") or []
    if not isinstance(top_list, list):
        raise HTTPException(status_code=400, detail="run.metrics_json.top is not a list")

    saved = 0
    details: List[Dict[str, Any]] = []
    regime_cache: Dict[Tuple[str, str], Optional[str]] = {}

    for r in top_list:
        # Validasi minimal fields
        if not isinstance(r, dict):
            details.append({"status": "skip", "reason": "invalid_entry_type"})
            continue

        symbol = r.get("symbol")
        interval = r.get("interval")
        params = r.get("params")

        if not (isinstance(symbol, str) and isinstance(interval, str) and isinstance(params, dict)):
            details.append({"status": "skip", "reason": "missing(symbol/interval/params)", "entry": r})
            continue

        # Per-regime naming
        preset_name = body.preset_name
        regime_label: Optional[str] = None
        if body.per_regime:
            # coba gunakan hint yang ada di entry
            regime_label = _entry_regime_hint(r)
            if not regime_label:
                # fallback cari dari tabel current
                regime_label = _current_regime_label(db, symbol, interval, regime_cache)
            preset_name = _name_with_regime(body.preset_name, regime_label)

        # Upsert
        upsert_indicator_preset(
            db,
            preset_name=preset_name,
            params_json=params,
            symbol=symbol,
            interval=interval,
            source=f"opt:{body.run_id}",
        )
        saved += 1
        details.append(
            {
                "status": "saved",
                "symbol": symbol,
                "interval": interval,
                "preset_name": preset_name,
                "regime": _sanitize_regime_label(regime_label) if body.per_regime else None,
            }
        )

    db.commit()
    return {
        "ok": True,
        "saved": saved,
        "details": details,
        "per_regime": body.per_regime,
        "base_name": body.preset_name,
    }
