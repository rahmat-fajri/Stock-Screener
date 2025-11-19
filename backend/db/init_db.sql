-- =========================================================
-- backend/db/init_db.sql  (schema v2025-09)
-- Kompatibel dengan Postgres. Idempotent + migrasi inline.
-- Perubahan penting vs existing:
--  - signals: UNIQUE (symbol, ts_signal, mode, interval)
--  - features_at_signal: migrasi KV -> JSONB (features_json, params_json)
--  - signal_outcomes: PK (signal_id, eval_window) + kolom stats_json JSONB
--  - index tambahan untuk performa query
-- =========================================================

-- 1) STOCK PRICES ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS stock_prices (
                                            symbol   TEXT NOT NULL,
                                            ts       TIMESTAMPTZ NOT NULL,
                                            interval TEXT NOT NULL,
                                            open     DOUBLE PRECISION,
                                            high     DOUBLE PRECISION,
                                            low      DOUBLE PRECISION,
                                            close    DOUBLE PRECISION,
                                            volume   DOUBLE PRECISION,
                                            PRIMARY KEY(symbol, ts, interval)
    );

-- Indeks bantu (opsional, tapi bagus untuk scan per simbol/interval rentang waktu)
CREATE INDEX IF NOT EXISTS ix_stock_prices_sym_iv_ts
    ON stock_prices(symbol, interval, ts);

-- 2) SIGNALS ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS signals (
                                       id            BIGSERIAL PRIMARY KEY,
                                       symbol        TEXT NOT NULL,
                                       ts_signal     TIMESTAMPTZ NOT NULL,
                                       interval      TEXT NOT NULL,
                                       mode          TEXT,
                                       reason        TEXT,
                                       entry         DOUBLE PRECISION,
                                       tp1           DOUBLE PRECISION,
                                       tp2           DOUBLE PRECISION,
                                       cl            DOUBLE PRECISION,
                                       rr_ratio      DOUBLE PRECISION,
                                       trend         TEXT,
                                       volume_valid  BOOLEAN,
                                       created_at    TIMESTAMPTZ DEFAULT now()
    );

-- Pastikan mode default 'long' agar UNIQUE stabil (NULL dianggap berbeda di UNIQUE)
ALTER TABLE signals
    ALTER COLUMN mode SET DEFAULT 'long';

-- Dedup dahulu agar UNIQUE bisa ditambahkan aman
DO $$
BEGIN
  -- samakan nilai NULL -> 'long'
UPDATE signals SET mode = 'long' WHERE mode IS NULL;

-- hapus duplikat, sisakan id terkecil
DELETE FROM signals a
    USING signals b
WHERE a.id > b.id
  AND a.symbol = b.symbol
  AND a.ts_signal = b.ts_signal
  AND a.mode = b.mode
  AND a.interval = b.interval;

-- tambahkan UNIQUE bila belum ada
IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conname = 'uq_signals_sym_ts_mode_iv'
      AND conrelid = 'signals'::regclass
  ) THEN
ALTER TABLE signals
    ADD CONSTRAINT uq_signals_sym_ts_mode_iv
        UNIQUE (symbol, ts_signal, mode, interval);
END IF;
END$$;

CREATE INDEX IF NOT EXISTS ix_signals_sym_ts
    ON signals(symbol, ts_signal);

-- 3) FEATURES_AT_SIGNAL (JSONB per-signal) ----------------------------------
-- Jika tabel lama masih format KV (feature_name/value), migrasikan ke JSONB.
DO $$
BEGIN
  -- Deteksi skema lama: ada kolom feature_name?
  IF EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_name='features_at_signal' AND column_name='feature_name'
  ) THEN
    -- Rename sekali saja bila belum ada backup KV
    IF NOT EXISTS (
      SELECT 1 FROM information_schema.tables
      WHERE table_name='features_at_signal_kv'
    ) THEN
ALTER TABLE features_at_signal RENAME TO features_at_signal_kv;
END IF;

    -- Buat tabel JSONB baru jika belum ada
CREATE TABLE IF NOT EXISTS features_at_signal (
                                                  signal_id    BIGINT PRIMARY KEY REFERENCES signals(id) ON DELETE CASCADE,
    features_json JSONB,
    params_json   JSONB
    );

-- Migrasi data: agregasi KV -> JSONB (hanya fitur numerik yang ada di KV)
INSERT INTO features_at_signal (signal_id, features_json)
SELECT
    fas.signal_id,
    jsonb_object_agg(fas.feature_name, to_jsonb(fas.feature_value))
FROM features_at_signal_kv fas
GROUP BY fas.signal_id
    ON CONFLICT (signal_id) DO UPDATE
                                   SET features_json = EXCLUDED.features_json;

ELSE
    -- Skema sudah JSON? Pastikan kolom ada.
    IF NOT EXISTS (
      SELECT 1 FROM information_schema.columns
      WHERE table_name='features_at_signal' AND column_name='features_json'
    ) THEN
CREATE TABLE IF NOT EXISTS features_at_signal (
                                                  signal_id    BIGINT PRIMARY KEY REFERENCES signals(id) ON DELETE CASCADE,
    features_json JSONB,
    params_json   JSONB
    );
ELSE
      -- Tambahkan params_json jika belum ada
      IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name='features_at_signal' AND column_name='params_json'
      ) THEN
ALTER TABLE features_at_signal
    ADD COLUMN params_json JSONB;
END IF;
END IF;
END IF;
END$$;

-- 4) SIGNAL_OUTCOMES (PK gabungan + stats_json) -----------------------------
CREATE TABLE IF NOT EXISTS signal_outcomes (
                                               signal_id       BIGINT REFERENCES signals(id) ON DELETE CASCADE,
    outcome         TEXT NOT NULL,
    rr_real         DOUBLE PRECISION,
    days_to_outcome INTEGER,
    ts_hit          TIMESTAMPTZ,
    eval_window     INTEGER,
    stats_json      JSONB,
    PRIMARY KEY(signal_id, eval_window)
    );

-- Migrasi dari skema lama (tanpa stats_json & PK hanya signal_id)
DO $$
DECLARE
has_old_pk BOOLEAN;
BEGIN
  -- Tambah kolom stats_json jika belum ada
  IF NOT EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_name='signal_outcomes' AND column_name='stats_json'
  ) THEN
ALTER TABLE signal_outcomes
    ADD COLUMN stats_json JSONB;
END IF;

  -- Jika PK lama hanya (signal_id), ubah jadi gabungan (signal_id, eval_window)
SELECT EXISTS (
    SELECT 1
    FROM   pg_constraint
    WHERE  conrelid = 'signal_outcomes'::regclass
        AND    contype  = 'p'
        AND    conname  = 'signal_outcomes_pkey'
        AND    pg_get_constraintdef(oid) LIKE '%(signal_id)%'
        AND    pg_get_constraintdef(oid) NOT LIKE '%eval_window%'
) INTO has_old_pk;

IF has_old_pk THEN
    -- Bersihkan duplikat pasangan (signal_id, eval_window) jika ada
DELETE FROM signal_outcomes a
    USING signal_outcomes b
WHERE a.ctid < b.ctid
  AND a.signal_id = b.signal_id
  AND COALESCE(a.eval_window, -1) = COALESCE(b.eval_window, -1);

-- Pastikan eval_window tidak NULL agar bisa dijadikan PK
UPDATE signal_outcomes SET eval_window = 0 WHERE eval_window IS NULL;

-- Drop PK lama & pasang PK baru
ALTER TABLE signal_outcomes DROP CONSTRAINT IF EXISTS signal_outcomes_pkey;
ALTER TABLE signal_outcomes ADD CONSTRAINT signal_outcomes_pkey
    PRIMARY KEY (signal_id, eval_window);
END IF;
END$$;

CREATE INDEX IF NOT EXISTS ix_signal_outcomes_sig
    ON signal_outcomes(signal_id);

-- 5) SCORE MODELS -----------------------------------------------------------
CREATE TABLE IF NOT EXISTS score_models (
                                            model_id     TEXT PRIMARY KEY,
                                            name         TEXT,
                                            version      TEXT,
                                            trained_at   TIMESTAMPTZ,
                                            metrics_json JSONB,
                                            path         TEXT,
                                            active       BOOLEAN DEFAULT false
);

-- 6) SYMBOL PROFILES --------------------------------------------------------
CREATE TABLE IF NOT EXISTS symbol_profiles (
                                               symbol         TEXT        NOT NULL,
                                               interval       TEXT        NOT NULL,
                                               metrics_json   JSONB,
                                               suggested_json JSONB,
                                               updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (symbol, interval)
    );

-- 7) INDICATOR STATS --------------------------------------------------------
CREATE TABLE IF NOT EXISTS indicator_stats (
                                               symbol       TEXT        NOT NULL,
                                               interval     TEXT        NOT NULL,
                                               indicator    TEXT        NOT NULL,
                                               params_json  JSONB,
                                               metrics_json JSONB,
                                               updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (symbol, interval, indicator)
    );

-- (opsional) indeks bantu lookup
CREATE INDEX IF NOT EXISTS ix_indicator_stats_sym_iv
    ON indicator_stats(symbol, interval);

-- 8) FETCH LOG --------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fetch_log (
                                         id         BIGSERIAL   PRIMARY KEY,
                                         symbol     TEXT        NOT NULL,
                                         interval   TEXT        NOT NULL,
                                         started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at   TIMESTAMPTZ,
    inserted   INTEGER,
    skipped    INTEGER,
    error      TEXT
    );

-- 9) PRICE GAPS -------------------------------------------------------------
CREATE TABLE IF NOT EXISTS price_gaps (
                                          id         BIGSERIAL   PRIMARY KEY,
                                          symbol     VARCHAR(64) NOT NULL,
    interval   VARCHAR(16) NOT NULL,
    start_date DATE        NOT NULL,
    end_date   DATE        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

CREATE UNIQUE INDEX IF NOT EXISTS uq_price_gaps_symbol_iv_range
    ON price_gaps(symbol, interval, start_date, end_date);

CREATE INDEX IF NOT EXISTS ix_price_gaps_sym_iv
    ON price_gaps(symbol, interval);

-- 01_indicator_presets.sql
CREATE TABLE IF NOT EXISTS indicator_presets_current (
                                                         preset_name   TEXT NOT NULL,
                                                         symbol        TEXT,              -- NULL = global (berlaku untuk semua symbol)
                                                         interval      TEXT,              -- NULL = global (berlaku untuk semua interval)
                                                         params_json   JSONB NOT NULL,    -- konfigurasi indikator utuh (dict)
                                                         source        TEXT,              -- 'manual' | 'bulk_learning' | 'import' | dll
                                                         updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (preset_name, symbol, interval)
    );

CREATE INDEX IF NOT EXISTS idx_indicator_presets_current_gin
    ON indicator_presets_current
    USING GIN (params_json);

CREATE TABLE IF NOT EXISTS indicator_presets_versions (
                                                          id           BIGSERIAL PRIMARY KEY,
                                                          preset_name  TEXT NOT NULL,
                                                          symbol       TEXT,
                                                          interval     TEXT,
                                                          params_json  JSONB NOT NULL,
                                                          source       TEXT,
                                                          created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    author       TEXT
    );

CREATE INDEX IF NOT EXISTS idx_indicator_presets_versions_gin
    ON indicator_presets_versions
    USING GIN (params_json);

-- 1) Optimization runs (header)
CREATE TABLE IF NOT EXISTS opt_runs (
                                        run_id         TEXT PRIMARY KEY,
                                        created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    mode           TEXT NOT NULL,
    intervals      JSONB NOT NULL,              -- ["1d","1h",...]
    symbols_count  INT NOT NULL,
    params_json    JSONB NOT NULL,              -- cv, search space, objective, dsb
    metrics_json    JSONB NOT NULL,              -- agregasi global run (avg winrate/rr/stability)
    status         TEXT NOT NULL DEFAULT 'done' -- future: 'running','failed'
    );

-- 2) Optimization results (detail per symbol/interval/fold)
CREATE TABLE IF NOT EXISTS opt_results (
                                           run_id       TEXT NOT NULL REFERENCES opt_runs(run_id) ON DELETE CASCADE,
    symbol       TEXT NOT NULL,
    interval     TEXT NOT NULL,
    fold         INT  NOT NULL,
    params_json  JSONB NOT NULL,
    metrics_json JSONB NOT NULL,
    PRIMARY KEY (run_id, symbol, interval, fold)
    );

-- 3) Regimes (segments)
CREATE TABLE IF NOT EXISTS symbol_regimes (
                                              id           BIGSERIAL PRIMARY KEY,
                                              symbol       TEXT NOT NULL,
                                              interval     TEXT NOT NULL,
                                              ts_start     TIMESTAMPTZ NOT NULL,
                                              ts_end       TIMESTAMPTZ NOT NULL,
                                              label        TEXT NOT NULL,                   -- TREND | RANGE | VOLATILE
                                              metrics_json JSONB NOT NULL,                  -- atr_pct, adx, quantiles, ambang, dll
                                              created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
    );
CREATE INDEX IF NOT EXISTS idx_symbol_regimes_si ON symbol_regimes(symbol, interval);

-- 4) Current regime (snapshot)
CREATE TABLE IF NOT EXISTS symbol_regimes_current (
                                                      symbol       TEXT NOT NULL,
                                                      interval     TEXT NOT NULL,
                                                      label        TEXT NOT NULL,
                                                      metrics_json JSONB NOT NULL,
                                                      updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (symbol, interval)
    );

-- contoh migrasi aman (opsional, jika belum sesuai)
ALTER TABLE features_at_signal
    ADD COLUMN IF NOT EXISTS features_json JSONB,
    ADD COLUMN IF NOT EXISTS params_json   JSONB;

-- ==============================
-- Table: score_models
-- ==============================
CREATE TABLE public.score_models (
                                     model_id     TEXT PRIMARY KEY,                -- biasanya "<name>:<version>"
                                     name         TEXT NOT NULL,
                                     version      TEXT NOT NULL,
                                     trained_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
                                     params_json  JSONB NOT NULL DEFAULT '{}'::jsonb,
                                     metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                                     path         TEXT NULL,                       -- opsional: lokasi file model (jika ada)
                                     active       BOOLEAN NOT NULL DEFAULT TRUE
);

-- Unik di (name, version) ⇢ dipakai oleh ON CONFLICT di kode
ALTER TABLE public.score_models
    ADD CONSTRAINT score_models_name_version_key UNIQUE (name, version);

-- ==============================
-- Indexes yang disarankan
-- ==============================

-- 1) Untuk cepat ambil model aktif terbaru per name
--    (tipikal query: WHERE name = ? AND active = true ORDER BY trained_at DESC LIMIT 1)
CREATE INDEX score_models_name_active_trained_idx
    ON public.score_models (name, active, trained_at DESC);

-- Alternatif (lebih selektif) sebagai partial index:
-- CREATE INDEX score_models_active_latest_idx
--     ON public.score_models (name, trained_at DESC)
--     WHERE active;

-- 2) Jika sering filter by active saja (opsional)
CREATE INDEX score_models_active_idx
    ON public.score_models (active);

-- 3) JSONB GIN indexes untuk pencarian key/value di params & metrics
CREATE INDEX score_models_params_json_gin
    ON public.score_models
    USING gin (params_json);

CREATE INDEX score_models_metrics_json_gin
    ON public.score_models
    USING gin (metrics_json);

CREATE TABLE IF NOT EXISTS public.precomputed_indicators (
                                                             symbol       text    NOT NULL,
                                                             interval     text    NOT NULL,
                                                             ts           timestamp without time zone NOT NULL,  -- naive UTC
                                                             atr_window   int2    NOT NULL,                      -- panjang ATR (contoh 50)
                                                             atr_pct      double precision NULL,                 -- ATR% * 100
                                                             adx_len      int2    NOT NULL DEFAULT 14,           -- panjang ADX (default 14)
                                                             adx          double precision NULL,
                                                             updated_at   timestamp without time zone NOT NULL DEFAULT now(),
    PRIMARY KEY (symbol, interval, ts, atr_window, adx_len)
    );

-- Akselerasi query rangka waktu
CREATE INDEX IF NOT EXISTS precomp_indicators_sym_iv_ts_idx
    ON public.precomputed_indicators (symbol, interval, ts);

-- Optional partial index jika hanya pakai adx_len=14
CREATE INDEX IF NOT EXISTS precomp_indicators_adx14_idx
    ON public.precomputed_indicators (symbol, interval, ts)
    WHERE adx_len = 14;

-- ============================================
-- Feature Cache storage (metadata + optional path)
-- ============================================
CREATE TABLE IF NOT EXISTS public.feature_cache (
                                                    symbol          text        NOT NULL,
                                                    interval        text        NOT NULL,
                                                    params_hash     text        NOT NULL,        -- hash dari params_json (mis. sha1)
                                                    params_json     jsonb       NOT NULL,        -- konfigurasi indikator lengkap
                                                    start_ts        timestamptz NOT NULL,        -- cakupan awal data fitur
                                                    end_ts          timestamptz NOT NULL,        -- cakupan akhir data fitur
                                                    n_rows          integer     NOT NULL,        -- jumlah bar yang dicakup
                                                    path            text        NULL,            -- lokasi file (parquet/npz) di disk/object store
                                                    etag            text        NULL,            -- checksum untuk verifikasi isi file
                                                    metrics_json    jsonb       NULL,            -- ringkasan (mis. min/max RSI/ADX, dsb)
                                                    preview_json    jsonb       NULL,            -- cuplikan kecil (opsional)
                                                    updated_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (symbol, interval, params_hash, start_ts, end_ts)
    );

-- Untuk lookup cepat berdasarkan simbol & interval
CREATE INDEX IF NOT EXISTS feature_cache_symbol_iv_idx
    ON public.feature_cache (symbol, interval);

-- Untuk mencari berdasarkan rentang waktu (optional)
CREATE INDEX IF NOT EXISTS feature_cache_time_idx
    ON public.feature_cache (start_ts, end_ts);

-- Query param canggih (contains, path ops)
CREATE INDEX IF NOT EXISTS feature_cache_params_gin
    ON public.feature_cache USING GIN (params_json);

-- Jika perlu cari berdasarkan etag/path
CREATE INDEX IF NOT EXISTS feature_cache_path_idx
    ON public.feature_cache (path);

ALTER TABLE signals
    ADD CONSTRAINT signals_symbol_ts_mode_iv_unique
        UNIQUE (symbol, ts_signal, mode, interval);

-- 1) Tambahkan kolom stats_json
ALTER TABLE signal_outcomes
    ADD COLUMN IF NOT EXISTS stats_json JSONB NOT NULL DEFAULT '{}'::jsonb;

-- (opsional tapi direkomendasikan) buat index GIN kalau nanti sering query by key di stats_json
CREATE INDEX IF NOT EXISTS idx_signal_outcomes_stats_json
    ON signal_outcomes
    USING GIN (stats_json);

-- (opsional, tapi bagus untuk menjaga kekonsistenan hasil per horizon evaluasi)
-- pastikan hanya satu outcome per (signal_id, eval_window)
ALTER TABLE signal_outcomes
    ADD CONSTRAINT IF NOT EXISTS uq_signal_outcomes_signal_window
    UNIQUE (signal_id, eval_window);

ALTER TABLE features_at_signal
    ADD CONSTRAINT features_at_signal_signal_id_key UNIQUE (signal_id);

-- Table: feature_cache
CREATE TABLE IF NOT EXISTS feature_cache (
                                             symbol              TEXT        NOT NULL,
                                             interval            TEXT        NOT NULL,
                                             params_hash         TEXT        NOT NULL,
                                             params_json         JSONB       NOT NULL DEFAULT '{}',
                                             start_ts            TIMESTAMPTZ NOT NULL,
                                             end_ts              TIMESTAMPTZ NOT NULL,
                                             n_rows              INTEGER     NOT NULL,
                                             path                TEXT        NOT NULL,
                                             etag                TEXT,
                                             metrics_json        JSONB       NOT NULL DEFAULT '{}',
                                             preview_json        JSONB,
    -- PR-05 additions (for incremental & integrity)
                                             last_index_ns       BIGINT,                          -- nanoseconds epoch of last bar in NPZ
                                             supports_incremental BOOLEAN    NOT NULL DEFAULT FALSE,
                                             checksum            TEXT,                            -- sha1 of payload for integrity
                                             catalog_version     INTEGER     NOT NULL DEFAULT 1,  -- bump when indicator definitions change
                                             updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT pk_feature_cache PRIMARY KEY (symbol, interval, params_hash, start_ts, end_ts)
    );

-- Helpful indexes
CREATE INDEX IF NOT EXISTS idx_feature_cache_pair
    ON feature_cache (symbol, interval);

CREATE INDEX IF NOT EXISTS idx_feature_cache_params
    ON feature_cache (symbol, interval, params_hash);

CREATE INDEX IF NOT EXISTS idx_feature_cache_lastidx
    ON feature_cache (symbol, interval, params_hash, last_index_ns);

CREATE INDEX IF NOT EXISTS idx_feature_cache_updated_at
    ON feature_cache (updated_at DESC);

-- Query-by-params convenience (optional; requires GIN)
CREATE INDEX IF NOT EXISTS gin_feature_cache_params_json
    ON feature_cache USING gin (params_json);

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_indexes
    WHERE schemaname = 'public'
      AND indexname = 'pk_feature_cache'
  ) THEN
BEGIN
ALTER TABLE feature_cache
    ADD CONSTRAINT pk_feature_cache
        PRIMARY KEY (symbol, interval, params_hash, start_ts, end_ts);
EXCEPTION WHEN duplicate_table THEN
      -- constraint already exists
      NULL;
END;
END IF;
END$$;

-- Tambah kolom di indicator_presets_current
ALTER TABLE public.indicator_presets_current
    ADD COLUMN IF NOT EXISTS choices_json jsonb DEFAULT '{}'::jsonb;

-- Tambah kolom di indicator_presets_versions
ALTER TABLE public.indicator_presets_versions
    ADD COLUMN IF NOT EXISTS choices_json jsonb DEFAULT '{}'::jsonb;

-- (opsional) indeks GIN untuk query cepat berdasarkan isi choices_json
CREATE INDEX IF NOT EXISTS idx_indicator_presets_current_choices_gin
    ON public.indicator_presets_current
    USING gin (choices_json jsonb_path_ops);

CREATE INDEX IF NOT EXISTS idx_indicator_presets_versions_choices_gin
    ON public.indicator_presets_versions
    USING gin (choices_json jsonb_path_ops);

-- Tambahkan kolom untuk menyimpan pilihan indikator per grup (audit/UI)
ALTER TABLE public.opt_runs
    ADD COLUMN IF NOT EXISTS selected_groups_json jsonb DEFAULT '{}'::jsonb;

-- (opsional, supaya query cepat)
CREATE INDEX IF NOT EXISTS idx_opt_runs_selected_groups_gin
    ON public.opt_runs
    USING gin (selected_groups_json jsonb_path_ops);

-- 1) Store UI grouping selections (audit) on each run header
ALTER TABLE opt_runs
    ADD COLUMN IF NOT EXISTS selected_groups_json JSONB
    DEFAULT '{}'::jsonb
    NOT NULL;

-- (optional but recommended) index for JSON lookups
CREATE INDEX IF NOT EXISTS idx_opt_runs_selected_groups_gin
    ON opt_runs USING gin (selected_groups_json jsonb_path_ops);

-- 2) Store per-pair best choices (human & machine readable) per fold
ALTER TABLE opt_results
    ADD COLUMN IF NOT EXISTS choices_json JSONB
    DEFAULT '{}'::jsonb
    NOT NULL,
    ADD COLUMN IF NOT EXISTS choice_str TEXT;

-- (optional) index for JSON lookups
CREATE INDEX IF NOT EXISTS idx_opt_results_choices_gin
    ON opt_results USING gin (choices_json jsonb_path_ops);

-- ================================
-- 001_add_preset_columns.sql
-- Tambah kolom opsional & indeks
-- ================================

-- ================================
-- 001_add_preset_columns.sql
-- Tambah kolom opsional & indeks
-- ================================

-- 1) Tabel CURRENT
ALTER TABLE IF EXISTS indicator_presets_current
    ADD COLUMN IF NOT EXISTS group_choices_json JSONB,
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ;

-- Unique index (seharusnya sudah ada; ini aman untuk idempotent)
CREATE UNIQUE INDEX IF NOT EXISTS uq_ipc_preset_sym_itv
    ON indicator_presets_current (preset_name, symbol, interval);

-- Indeks bantu lookup preset efektif
CREATE INDEX IF NOT EXISTS idx_ipc_preset_sym
    ON indicator_presets_current (preset_name, symbol);

CREATE INDEX IF NOT EXISTS idx_ipc_preset_itv
    ON indicator_presets_current (preset_name, interval);

-- Indeks GIN untuk query by JSON (opsional, useful kalau sering filter by choices)
CREATE INDEX IF NOT EXISTS idx_ipc_group_choices_gin
    ON indicator_presets_current
    USING gin (group_choices_json);

-- Timestamps indexes (opsional)
CREATE INDEX IF NOT EXISTS idx_ipc_created_at ON indicator_presets_current (created_at);
CREATE INDEX IF NOT EXISTS idx_ipc_updated_at ON indicator_presets_current (updated_at);

-- 2) Tabel VERSION (audit trail)
ALTER TABLE IF EXISTS indicator_presets_versions
    ADD COLUMN IF NOT EXISTS group_choices_json JSONB,
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ;

-- Indeks bantu audit
create  INDEX IF NOT EXISTS idx_ipv_preset_sym_itv
    ON indicator_presets_versions (preset_name, symbol, interval);

CREATE INDEX IF NOT EXISTS idx_ipv_created_at
    ON indicator_presets_versions (created_at);

CREATE INDEX IF NOT EXISTS idx_ipv_group_choices_gin
    ON indicator_presets_versions
    USING gin (group_choices_json);

-- 1) Tambah/rapikan default timestamp WIB di CURRENT
ALTER TABLE indicator_presets_current
    ALTER COLUMN created_at SET DEFAULT timezone('Asia/Jakarta', now()),
ALTER COLUMN updated_at SET DEFAULT timezone('Asia/Jakarta', now());

-- Backfill created_at yang masih NULL
UPDATE indicator_presets_current
SET created_at = timezone('Asia/Jakarta', now())
WHERE created_at IS NULL;

-- Trigger agar updated_at auto-terisi tiap UPDATE
CREATE OR REPLACE FUNCTION set_updated_at_wib() RETURNS trigger AS $$
BEGIN
  NEW.updated_at := timezone('Asia/Jakarta', now());
RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_indicator_presets_current_updated_at ON indicator_presets_current;
CREATE TRIGGER trg_indicator_presets_current_updated_at
    BEFORE UPDATE ON indicator_presets_current
    FOR EACH ROW EXECUTE FUNCTION set_updated_at_wib();

-- 2) Tambah/rapikan default di VERSIONS
ALTER TABLE indicator_presets_versions
    ALTER COLUMN created_at SET DEFAULT timezone('Asia/Jakarta', now()),
ALTER COLUMN choices_json SET DEFAULT '{}'::jsonb,
  ALTER COLUMN group_choices_json DROP DEFAULT;  -- biarkan NULL kalau tidak ada pilihan grup

-- (opsional) Backfill created_at lama yang NULL di versions
UPDATE indicator_presets_versions
SET created_at = timezone('Asia/Jakarta', now())
WHERE created_at IS NULL;

