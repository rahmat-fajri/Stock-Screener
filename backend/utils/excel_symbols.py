from __future__ import annotations
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple, Dict, Any

import pandas as pd

EXCEL_FILENAME = "Stock List_20250802.xlsx"

def _build_candidate_paths(cli_override: str | None = None) -> List[Path]:
    """
    Bangun daftar kandidat path ABSOLUT yang stabil, tidak tergantung CWD.
    Urutan prioritas:
      1) Argumen CLI (jika diberikan)
      2) ENV STOCK_LIST_PATH (jika ada)
      3) screenerApp/data/Stock List_20250802.xlsx (absolut dari lokasi file ini)
      4) repo_root/data/Stock List_20250802.xlsx
      5) /mnt/data/Stock List_20250802.xlsx
    """
    cand: List[Path] = []

    # 1) CLI override
    if cli_override:
        cand.append(Path(cli_override))

    # 2) ENV override
    env_p = os.getenv("STOCK_LIST_PATH")
    if env_p:
        cand.append(Path(env_p))

    # 3) Absolut ke screenerApp/data/...
    here = Path(__file__).resolve()
    backend_dir = here.parents[1]           # .../screenerApp/backend
    app_root = backend_dir.parent          # .../screenerApp
    cand.append(app_root / "data" / EXCEL_FILENAME)

    # 4) repo_root/data/...
    repo_root = app_root.parent
    cand.append(repo_root / "data" / EXCEL_FILENAME)

    # 5) /mnt/data/...
    cand.append(Path("/mnt/data") / EXCEL_FILENAME)

    # Hapus duplikat sambil pertahankan urutan
    uniq: List[Path] = []
    seen = set()
    for p in cand:
        k = str(p.resolve()) if p.is_absolute() else str((Path.cwd() / p).resolve())
        if k not in seen:
            uniq.append(Path(k))
            seen.add(k)
    return uniq

def _read_any_sheet(path: Path) -> pd.DataFrame:
    # coba openpyxl dulu agar konsisten, fallback ke auto
    try:
        return pd.read_excel(path, engine="openpyxl")
    except Exception:
        return pd.read_excel(path)

def _extract_symbols(df: pd.DataFrame) -> List[str]:
    if df is None or df.empty:
        return []
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()
    col = "code" if "code" in df.columns else df.columns[0]
    ser = (
        df[col]
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"NAN": ""})
    )
    syms = [s for s in ser.tolist() if s]
    # unik sambil pertahankan urutan
    seen, out = set(), []
    for s in syms:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out

@lru_cache(maxsize=1)
def load_symbols() -> List[str]:
    """Baca symbols dari Excel dengan path absolut yang stabil."""
    # Saat dipanggil dari FastAPI, tidak ada CLI arg; saat CLI, kita ambil sys.argv[1] jika ada
    cli_path = sys.argv[1] if len(sys.argv) > 1 else None
    for p in _build_candidate_paths(cli_path):
        if p.exists():
            try:
                df = _read_any_sheet(p)
                return _extract_symbols(df)
            except Exception:
                # lanjut ke kandidat berikutnya jika gagal baca
                continue
    return []

def clear_cache() -> None:
    try:
        load_symbols.cache_clear()  # type: ignore[attr-defined]
    except Exception:
        pass

def diagnose_symbols() -> Dict[str, Any]:
    """Diagnostik ringan untuk verifikasi."""
    cli_path = sys.argv[1] if len(sys.argv) > 1 else None
    tried = [str(p) for p in _build_candidate_paths(cli_path)]
    used = None
    count = 0
    sample: List[str] = []
    for p in _build_candidate_paths(cli_path):
        if p.exists():
            try:
                df = _read_any_sheet(p)
                syms = _extract_symbols(df)
                used = str(p)
                count = len(syms)
                sample = syms[:10]
                break
            except Exception as e:
                used = f"{p} (read error: {e})"
                break
    return {
        "used_path": used,
        "count": count,
        "sample": sample,
        "paths_tried": tried,
        "cwd": os.getcwd(),
        "env_STOCK_LIST_PATH": os.getenv("STOCK_LIST_PATH"),
    }

if __name__ == "__main__":
    # CLI: bisa diberi argumen path explicit
    info = diagnose_symbols()
    print(info)
