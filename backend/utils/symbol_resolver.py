# backend/utils/symbol_resolver.py
from __future__ import annotations

def resolve_yf_symbol(code: str, market_hint: str | None = "JK") -> str:
    """
    Convert code internal (mis. 'BBCA') -> vendor symbol (mis. 'BBCA.JK').
    Aturan sederhana:
      - jika code sudah mengandung '.' -> dianggap sudah vendor-formatted
      - jika tidak, dan market_hint ada -> tambahkan f".{market_hint}"
      - fallback: kembalikan code as-is
    """
    code = (code or "").strip().upper()
    if not code:
        return code
    if "." in code:
        return code  # sudah vendor symbol
    if market_hint:
        return f"{code}.{market_hint}"
    return code
