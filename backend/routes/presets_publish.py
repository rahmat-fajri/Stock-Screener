# backend/routes/presets_publish.py
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db.session import get_db
from backend.db import models as m
from backend.db.presets_dao import upsert_indicator_preset

router = APIRouter(prefix="/api/v1", tags=["presets"])


class PublishFromRunBody(BaseModel):
    run_id: str
    preset_name: str
    strategy: str = Field(default="best_avg")  # reserved
    # NOTE:
    # per_regime tetap dipertahankan untuk kompatibilitas payload lama,
    # namun TIDAK LAGI mempengaruhi nama preset di DB.
    # Regime hanya boleh muncul di output/response (detail/regime_stats), bukan di preset_name.
    per_regime: bool = Field(default=False)


# ----------------------------- helpers ---------------------------------

def _sanitize_regime_label(label: Optional[str]) -> Optional[str]:
    """
    Normalisasi label regime untuk kebutuhan statistik/response.
    Tidak digunakan untuk membentuk nama preset.
    """
    if not label:
        return None
    lab = str(label).strip()
    if not lab:
        return None
    lab = lab.upper().replace(" ", "-")
    if lab in {"UNK", "UNKNOWN", "N/A", "NA"}:
        return None
    return lab


def _current_regime_label(
        db: Session,
        symbol: str,
        interval: str,
        cache: Dict[Tuple[str, str], Optional[str]],
) -> Optional[str]:
    """
    Ambil regime terkini dari tabel SymbolRegimeCurrent untuk (symbol, interval).
    Dipakai hanya untuk metadata response/statistik (bukan untuk nama preset).
    """
    key = (symbol, interval)
    if key in cache:
        return cache[key]

    # Jika model tidak ada di proyek Anda, aman: return None
    if not hasattr(m, "SymbolRegimeCurrent"):
        cache[key] = None
        return None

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
    Beberapa payload opt/wfo menyertakan petunjuk label regime.
    Cek beberapa kemungkinan key.
    Dipakai hanya untuk metadata response/statistik.
    """
    if not isinstance(entry, dict):
        return None

    for k in ("regime", "label", "reg_label", "regime_label", "regimeCurrent", "regime_current"):
        v = entry.get(k)
        if isinstance(v, str) and v.strip():
            return v

    cur = entry.get("current")
    if isinstance(cur, dict):
        lab = cur.get("label")
        if isinstance(lab, str) and lab.strip():
            return lab

    return None


def _extract_top_list_from_metrics(metrics_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Support beberapa versi struktur:
    - metrics_json["top"]  : list
    - metrics_json["tops"] : list
    """
    raw = metrics_json.get("top")
    if isinstance(raw, list):
        return raw

    raw2 = metrics_json.get("tops")
    if isinstance(raw2, list):
        return raw2

    return []


# ----------------------------- endpoint --------------------------------

@router.post("/presets/publish_from_opt")
def post_publish_from_opt(body: PublishFromRunBody, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Publish indicator presets dari hasil Optimasi.

    PRIORITAS SUMBER DATA:
    1) opt_results (run_id = body.run_id, fold = 0)
    2) fallback: run.metrics_json.top / run.metrics_json.tops

    Naming (FIXED):
    - preset_name di DB SELALU persis seperti input body.preset_name (base name).
    - TIDAK ADA lagi suffix "@REG-..." di preset_name, walaupun per_regime=True.
    - Regime hanya muncul di output response (details.regime dan regime_stats), untuk kebutuhan observability.

    Side effects:
    - update OptRun.published_at & OptRun.publish_info_json
    """
    # --- load run
    run = db.execute(select(m.OptRun).where(m.OptRun.run_id == body.run_id)).scalar_one_or_none()
    if not run:
        raise HTTPException(status_code=404, detail="run not found")

    base_name = (body.preset_name or "").strip()
    if not base_name:
        raise HTTPException(status_code=422, detail="preset_name is required")

    # --- source #1: opt_results fold=0
    opt_rows = (
        db.execute(
            select(m.OptResult)
            .where(m.OptResult.run_id == body.run_id)
            .where(m.OptResult.fold == 0)
        )
        .scalars()
        .all()
    )

    source_used = "opt_results(fold=0)"
    publish_candidates: List[Dict[str, Any]] = []

    if opt_rows:
        for r in opt_rows:
            publish_candidates.append(
                {
                    "symbol": r.symbol,
                    "interval": r.interval,
                    "params": r.params_json or {},
                    # hint regime (opsional, hanya untuk response/statistik)
                    "regime": _entry_regime_hint(r.metrics_json or {}) or _entry_regime_hint(r.choices_json or {}),
                }
            )
    else:
        # --- fallback source #2: metrics_json
        metrics_json = run.metrics_json or {}
        top_list = _extract_top_list_from_metrics(metrics_json)
        if not top_list:
            raise HTTPException(
                status_code=400,
                detail="no opt_results(fold=0) and run.metrics_json has no 'top'/'tops' list",
            )
        source_used = "metrics_json(top/tops)"
        for e in top_list:
            if not isinstance(e, dict):
                continue
            publish_candidates.append(
                {
                    "symbol": e.get("symbol"),
                    "interval": e.get("interval"),
                    "params": e.get("params") or e.get("params_json"),
                    "regime": _entry_regime_hint(e),
                }
            )

    # --- publish loop
    saved = 0
    skipped = 0
    details: List[Dict[str, Any]] = []
    regime_cache: Dict[Tuple[str, str], Optional[str]] = {}
    regime_stats: Dict[str, int] = {}

    for e in publish_candidates:
        symbol = e.get("symbol")
        interval = e.get("interval")
        params = e.get("params")

        if not (isinstance(symbol, str) and symbol.strip()):
            skipped += 1
            details.append({"status": "skip", "reason": "missing_symbol", "entry": e})
            continue
        if not (isinstance(interval, str) and interval.strip()):
            skipped += 1
            details.append({"status": "skip", "reason": "missing_interval", "entry": e})
            continue
        if not isinstance(params, dict) or not params:
            skipped += 1
            details.append({"status": "skip", "reason": "empty_params", "symbol": symbol, "interval": interval})
            continue

        sym_u = symbol.strip().upper()
        iv = interval.strip()

        # IMPORTANT FIX: final_name selalu base_name (tidak ada @REG-... lagi)
        final_name = base_name

        # Regime hanya untuk metadata response/statistik
        regime_label: Optional[str] = None
        if body.per_regime:
            regime_label = e.get("regime")
            if not regime_label:
                regime_label = _current_regime_label(db, sym_u, iv, regime_cache)

        lab_norm = _sanitize_regime_label(regime_label) if body.per_regime else None
        if lab_norm:
            regime_stats[lab_norm] = regime_stats.get(lab_norm, 0) + 1

        # upsert to current + version (sesuai implementasi DAO Anda)
        upsert_indicator_preset(
            db,
            preset_name=final_name,
            params_json=params,
            symbol=sym_u,
            interval=iv,
            source=f"opt:{body.run_id}",
            author="publish_api",
        )
        saved += 1

        details.append(
            {
                "status": "saved",
                "symbol": sym_u,
                "interval": iv,
                "preset_name": final_name,
                "regime": lab_norm,  # hanya untuk output/observability
            }
        )

    # commit presets
    try:
        db.commit()
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"publish commit failed: {type(e).__name__}: {e}")

    # update run publish info
    try:
        publish_info = {
            "ok": bool(saved > 0),
            "source_used": source_used,
            "base_name": base_name,
            "per_regime": bool(body.per_regime),  # tetap direkam, tapi tidak mempengaruhi nama preset
            "saved": int(saved),
            "skipped": int(skipped),
            "total_candidates": int(len(publish_candidates)),
            "regime_stats": regime_stats if body.per_regime else None,
            "strategy": body.strategy,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        run.publish_info_json = publish_info
        run.published_at = datetime.now(timezone.utc)

        mets = dict(run.metrics_json or {})
        mets["publish"] = publish_info
        run.metrics_json = mets

        db.commit()
    except Exception:
        # publish berhasil, metadata update gagal -> tidak fatal
        db.rollback()

    return {
        "ok": True,
        "source_used": source_used,
        "saved": saved,
        "skipped": skipped,
        "total_candidates": len(publish_candidates),
        "per_regime": body.per_regime,   # informatif saja
        "base_name": base_name,
        "regime_stats": regime_stats if body.per_regime else None,
        "details": details,
    }
