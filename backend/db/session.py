from __future__ import annotations

import os
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker


def _env(name: str, default: str | None = None) -> str:
    val = os.getenv(name, default)
    if val is None or str(val).strip() == "":
        raise RuntimeError(f"Missing required env var: {name}")
    return str(val)


# ============================================================
# Database URL
# ============================================================
DATABASE_URL = _env(
    "DATABASE_URL",
    "postgresql+psycopg2://stockuser:stockpass@localhost:5432/postgres",
)

# ============================================================
# Timezone policy (WIB) for DB session
# ============================================================
# IMPORTANT:
# - Your DB columns use timestamptz (timezone=True).
# - PostgreSQL stores absolute instants; the "display timezone" is session-level.
# - We enforce WIB at the session level to keep outputs consistent and avoid confusion.
DB_TIMEZONE = os.getenv("DB_TIMEZONE", "Asia/Jakarta").strip() or "Asia/Jakarta"

# If you prefer connect_args instead of event hook, you can use:
# connect_args={"options": f"-c timezone={DB_TIMEZONE}"}
# However, the event hook below is robust and works with pooled connections too.

engine = create_engine(
    DATABASE_URL,
    echo=False,
    future=True,
    pool_pre_ping=True,
)

# Ensure every DBAPI connection sets timezone to WIB
@event.listens_for(engine, "connect")
def _set_timezone(dbapi_connection, connection_record) -> None:
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute(f"SET TIME ZONE '{DB_TIMEZONE}'")
        cursor.close()
    except Exception:
        # Best effort: do not block app startup if SET TIME ZONE fails
        pass


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
