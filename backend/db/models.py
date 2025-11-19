# backend/db/models.py
from __future__ import annotations

from datetime import datetime
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import (
    Column, String, Text, Float, Boolean, Integer, BigInteger,
    DateTime, Date, ForeignKey, UniqueConstraint, Index, text
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP
from sqlalchemy.sql import func


class Base(DeclarativeBase):
    pass


# ==============================
# OHLCV (cache harga per bar)
# ==============================
class StockPrice(Base):
    __tablename__ = "stock_prices"

    symbol: Mapped[str]   = mapped_column(String, primary_key=True, index=True)
    ts: Mapped[datetime]  = mapped_column(TIMESTAMP(timezone=True), primary_key=True, index=True)
    interval: Mapped[str] = mapped_column(String, primary_key=True, index=True)

    open:   Mapped[float | None] = mapped_column(Float)
    high:   Mapped[float | None] = mapped_column(Float)
    low:    Mapped[float | None] = mapped_column(Float)
    close:  Mapped[float | None] = mapped_column(Float)
    volume: Mapped[float | None] = mapped_column(Float)


# ==============================
# SIGNALS
# ==============================
class Signal(Base):
    __tablename__ = "signals"

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String, index=True, nullable=False)
    ts_signal = Column(DateTime(timezone=True), index=True, nullable=False)  # timestamptz
    interval = Column(String, nullable=False)
    mode = Column(String, nullable=True)  # nullable sesuai DDL
    reason = Column(Text, default="")
    entry = Column(Float)
    tp1 = Column(Float)
    tp2 = Column(Float)
    cl = Column(Float)
    rr_ratio = Column(Float)
    trend = Column(String)
    volume_valid = Column(Boolean)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        UniqueConstraint("symbol", "ts_signal", "mode", "interval", name="signals_symbol_ts_mode_iv_unique"),
    )


# ====================================
# FEATURES at SIGNAL (snapshot fitur)
# ====================================
class FeatureAtSignal(Base):
    __tablename__ = "features_at_signal"

    signal_id    = Column(Integer, ForeignKey("signals.id", ondelete="CASCADE"), primary_key=True)
    features_json = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    params_json   = Column(JSONB, nullable=True)
    created_at    = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    signal = relationship("Signal", backref="features")


# ==============================
# OUTCOMES (hasil evaluasi sinyal)
# ==============================
class SignalOutcome(Base):
    __tablename__ = "signal_outcomes"

    # PK sesuai DDL
    signal_id       = Column(Integer, ForeignKey("signals.id", ondelete="CASCADE"), primary_key=True, index=True)
    outcome         = Column(Text, nullable=False)   # 'TP1' | 'TP2' | 'CL' | 'TIMEOUT'
    rr_real         = Column(Float, nullable=True)
    days_to_outcome = Column(Integer, nullable=True)
    ts_hit          = Column(DateTime(timezone=True), nullable=True)
    # DDL: eval_window int4 NULL + UNIQUE (signal_id, eval_window)
    eval_window     = Column(Integer, nullable=True)
    stats_json      = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))

    signal = relationship("Signal", backref="outcomes")

    __table_args__ = (
        UniqueConstraint("signal_id", "eval_window", name="uq_signal_outcomes_signal_window"),
        Index("idx_signal_outcomes_stats_json", text("stats_json jsonb_path_ops"), postgresql_using="gin"),
    )


# ==============================
# SCORE MODELS (rekap model/learning run)
# ==============================
class ScoreModel(Base):
    __tablename__ = "score_models"

    model_id: Mapped[str]        = mapped_column(String, primary_key=True)
    name: Mapped[str]            = mapped_column(String, nullable=False)
    version: Mapped[str]         = mapped_column(String, nullable=False)
    trained_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    params_json  = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    metrics_json = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))

    path: Mapped[str | None]     = mapped_column(Text)
    active: Mapped[bool]         = mapped_column(Boolean, nullable=False, server_default=text("true"))

    __table_args__ = (
        UniqueConstraint("name", "version", name="score_models_name_version_key"),
        Index("score_models_active_idx", "active"),
        Index("score_models_metrics_json_gin", text("metrics_json jsonb_path_ops"), postgresql_using="gin"),
        # Urutan trained_at DESC agar sejalan DDL referensi
        Index("score_models_name_active_trained_idx", "name", "active", text("trained_at DESC")),
        Index("score_models_params_json_gin", text("params_json jsonb_path_ops"), postgresql_using="gin"),
    )


# ==============================
# SYMBOL PROFILE (hasil learning)
# ==============================
class SymbolProfile(Base):
    __tablename__ = "symbol_profiles"

    symbol = Column(Text, primary_key=True)
    interval = Column(Text, primary_key=True)  # ex: '1d','4h','1h','15m','10m','5m'

    # DDL: jsonb DEFAULT '{}'::jsonb NOT NULL
    metrics_json   = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    suggested_json = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))

    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


# ==============================
# INDICATOR STATS (ringkasan indikator)
# ==============================
class IndicatorStat(Base):
    __tablename__ = "indicator_stats"

    symbol = Column(Text, primary_key=True)
    interval = Column(Text, primary_key=True)
    indicator = Column(Text, primary_key=True)

    # DDL: jsonb DEFAULT '{}'::jsonb NOT NULL
    params_json  = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    metrics_json = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))

    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


# ==============================
# OPTIMIZATION / WFO
# ==============================
class OptRun(Base):
    __tablename__ = "opt_runs"

    run_id       = Column(Text, primary_key=True)
    created_at   = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    mode         = Column(Text, nullable=False)
    intervals    = Column(JSONB, nullable=False)   # ["1d","1h",...]
    symbols_count = Column(Integer, nullable=False)
    params_json  = Column(JSONB, nullable=False)
    metrics_json = Column(JSONB, nullable=False)
    status       = Column(Text, nullable=False, server_default=text("'done'"))

    # simpan pilihan UI per grup untuk audit (opsional)
    selected_groups_json = Column(JSONB, nullable=True)

    # orkestrasi
    updated_at   = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
    aborted_at   = Column(DateTime(timezone=True), nullable=True)
    started_at   = Column(DateTime(timezone=True), nullable=True)
    ended_at     = Column(DateTime(timezone=True), nullable=True)

    # Publish artifacts/info
    published_at      = Column(DateTime(timezone=True), nullable=True)          # waktu dipublish (timestamptz)
    publish_info_json = Column(JSONB, nullable=True)                            # ringkasan publish (target, counts, per_regime, dsb)
    artifacts_json    = Column(JSONB, nullable=True)                            # link/path preset, file, dsb (opsional)

    __table_args__ = (
        # created_at DESC sesuai DDL referensi
        Index("idx_opt_run_created_at", text("created_at DESC")),
        Index("idx_opt_run_mode", "mode"),
        Index("idx_opt_run_status", "status"),
        Index("idx_opt_runs_metrics_gin", text("metrics_json jsonb_path_ops"), postgresql_using="gin"),
        Index("idx_opt_runs_params_gin", text("params_json jsonb_path_ops"), postgresql_using="gin"),
        Index("idx_opt_runs_selected_groups_gin", text("selected_groups_json jsonb_path_ops"), postgresql_using="gin"),
        # indexes for publish columns
        Index("idx_opt_runs_published_at", "published_at"),
        Index("idx_opt_runs_publish_info_gin", text("publish_info_json jsonb_path_ops"), postgresql_using="gin"),
        Index("idx_opt_runs_artifacts_gin", text("artifacts_json jsonb_path_ops"), postgresql_using="gin"),
    )


class OptResult(Base):
    __tablename__ = "opt_results"

    run_id      = Column(Text, ForeignKey("opt_runs.run_id", ondelete="CASCADE"), primary_key=True)
    symbol      = Column(Text, primary_key=True)
    interval    = Column(Text, primary_key=True)
    fold        = Column(Integer, primary_key=True)

    # parameter “dotted”/flat (tetap)
    params_json = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    metrics_json= Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))

    # pilihan indikator per grup + param terstruktur
    # contoh: {"trend":{"choice":"HMA","params":{"length":20}}, ...}
    choices_json = Column(JSONB, nullable=True)

    # string ringkas komposisi strategi — memudahkan UI/query cepat
    # contoh: "HMA + CMO + ATR"
    choice_str   = Column(Text, nullable=True)

    __table_args__ = (
        Index("idx_opt_results_choices_gin", text("choices_json jsonb_path_ops"), postgresql_using="gin"),
        Index("idx_opt_results_choice_str", "choice_str"),
    )


# ==============================
# (Opsional) TRIAL LOG — granular trial Optuna
# ==============================
class OptTrialLog(Base):
    __tablename__ = "opt_trial_log"

    run_id      = Column(Text, primary_key=True)
    symbol      = Column(Text, primary_key=True)
    interval    = Column(Text, primary_key=True)
    params_hash = Column(Text, primary_key=True)  # PK sesuai DDL

    params_json = Column(JSONB, nullable=False)
    fold_scores = Column(JSONB, nullable=True)
    objective   = Column(Float, nullable=True)
    state       = Column(Text, nullable=False)
    error_text  = Column(Text, nullable=True)

    created_at  = Column(DateTime(timezone=True), nullable=True, server_default=func.now())
    updated_at  = Column(DateTime(timezone=True), nullable=True, server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        Index("idx_opt_trial_log_pair", "symbol", "interval"),
    )


# ==============================
# REGIMES
# ==============================
class SymbolRegime(Base):
    __tablename__ = "symbol_regimes"

    id           = Column(Integer, primary_key=True, autoincrement=True)
    symbol       = Column(Text, nullable=False, index=True)
    interval     = Column(Text, nullable=False, index=True)
    ts_start     = Column(DateTime(timezone=True), nullable=False)
    ts_end       = Column(DateTime(timezone=True), nullable=False)
    label        = Column(Text, nullable=False)  # TREND | RANGE | VOLATILE
    metrics_json = Column(JSONB, nullable=False)
    created_at   = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("idx_symbol_regimes_si", "symbol", "interval"),
    )


class SymbolRegimeCurrent(Base):
    __tablename__ = "symbol_regimes_current"

    symbol       = Column(Text, primary_key=True)
    interval     = Column(Text, primary_key=True)
    label        = Column(Text, nullable=False)
    metrics_json = Column(JSONB, nullable=False)
    updated_at   = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


# ==============================
# FETCH LOG (audit fetch/resample)
# ==============================
class FetchLog(Base):
    __tablename__ = "fetch_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(32), nullable=False, index=True)
    interval = Column(String(8), nullable=False, index=True)

    started_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    ended_at   = Column(DateTime(timezone=True), nullable=True)

    inserted = Column(Integer, nullable=False, server_default=text("0"))
    skipped  = Column(Integer, nullable=False, server_default=text("0"))
    error    = Column(Text, nullable=True)


# ==============================
# PRICE GAP CACHE
# ==============================
class PriceGap(Base):
    __tablename__ = "price_gaps"

    id = Column(Integer, primary_key=True, autoincrement=True)

    symbol = Column(String(64), nullable=False, index=True)
    interval = Column(String(16), nullable=False, index=True)

    start_date = Column(Date, nullable=False)
    end_date = Column(Date, nullable=False)

    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        UniqueConstraint("symbol", "interval", "start_date", "end_date", name="uq_price_gaps_symbol_iv_range"),
        Index("ix_price_gaps_sym_iv", "symbol", "interval"),
    )


# ==============================
# PRESETS (DB-first)
# ==============================
class IndicatorPresetCurrent(Base):
    __tablename__ = "indicator_presets_current"

    preset_name: Mapped[str] = mapped_column(String, primary_key=True)
    # PK tidak boleh NULL; pakai '*' untuk wildcard global
    symbol: Mapped[str] = mapped_column(String, primary_key=True, nullable=False)
    interval: Mapped[str] = mapped_column(String, primary_key=True, nullable=False)
    params_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    source: Mapped[str | None] = mapped_column(String, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        Index("idx_indicator_presets_current_gin", text("params_json jsonb_path_ops"), postgresql_using="gin"),
    )


class IndicatorPresetVersion(Base):
    __tablename__ = "indicator_presets_versions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    preset_name: Mapped[str] = mapped_column(String, nullable=False, index=True)
    symbol: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    interval: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    params_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    source: Mapped[str | None] = mapped_column(String, nullable=True)
    author: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        Index("idx_indicator_presets_versions_gin", text("params_json jsonb_path_ops"), postgresql_using="gin"),
    )


# ==============================
# FEATURE CACHE (NPZ metadata)
# ==============================
class FeatureCache(Base):
    __tablename__ = "feature_cache"

    symbol = Column(String, primary_key=True)
    interval = Column(String, primary_key=True)
    params_hash = Column(String, primary_key=True)
    start_ts = Column(TIMESTAMP(timezone=True), primary_key=True)
    end_ts = Column(TIMESTAMP(timezone=True), primary_key=True)

    params_json = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    n_rows = Column(Integer, nullable=False)
    # DDL: path text NULL → kita izinkan NULL
    path = Column(Text, nullable=True)
    etag = Column(String, nullable=True)

    last_index_ns = Column(BigInteger, nullable=True)
    supports_incremental = Column(Boolean, nullable=False, server_default=text("false"))
    checksum = Column(String(64), nullable=True)
    catalog_version = Column(Integer, nullable=False, server_default=text("1"))

    metrics_json = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    preview_json = Column(JSONB, nullable=True)

    updated_at = Column(TIMESTAMP(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        Index("gin_feature_cache_params_json", text("params_json jsonb_path_ops"), postgresql_using="gin"),
        Index("idx_feature_cache_lastidx", "symbol", "interval", "params_hash", "last_index_ns"),
        Index("idx_feature_cache_pair", "symbol", "interval"),
        Index("idx_feature_cache_params", "symbol", "interval", "params_hash"),
        Index("idx_feature_cache_updated_at", text("updated_at DESC")),
    )
