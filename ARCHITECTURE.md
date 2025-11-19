Stock Screener — Architecture (DB-first Presets)

Status: up to date (2025-09-14, Asia/Jakarta)
Stack: Python 3.11+ · FastAPI · SQLAlchemy · PostgreSQL · Pandas/NumPy · Optuna(TPE+ASHA) · Celery · Redis (broker & SSE) · Streamlit (frontend)

Dokumen ini adalah Single Source of Truth. Setiap perubahan kontrak API / arsitektur wajib meng-update dokumen ini di hari yang sama.

1) Folder Structure (Final, tanpa ambiguitas)
screenerApp/
├─ backend/
│  ├─ service.py                # FastAPI entrypoint (app & router mount)
│  │
│  ├─ routes/                   # HTTP layer (stateless; tipis)
│  │  ├─ __init__.py
│  │  ├─ api.py                 # symbols, prices, preview backtest (ringan)
│  │  ├─ bulk.py                # bulk fetch/resample, bulk learning (opsional publish)
│  │  ├─ backtest.py            # adapter evaluasi WFO
│  │  ├─ regimes.py             # regime detection endpoints
│  │  ├─ presets.py             # CRUD preset (DB-first)
│  │  ├─ presets_publish.py     # publish preset utility endpoints
│  │  └─ opt.py                 # WFO orchestration (enqueue Celery; SSE; resume; cancel)
│  │
│  ├─ screener/                 # Domain logic (library murni)
│  │  ├─ __init__.py
│  │  ├─ engine.py              # screening rules, preset application, features join
│  │  ├─ analyzer.py            # feature orchestration helpers
│  │  ├─ indicators.py          # indicator CATALOG + REGISTRY + builders
│  │
│  ├─ fetcher/
│  │  ├─ __init__.py
│  │  ├─ resample.py            # resample OHLCV (1h→4h, 5m→10m, dst.)
│  │  └─ yf_client.py           # Yahoo Finance client (ensure cache)
│  │
│  ├─ db/
│  │  ├─ __init__.py
│  │  ├─ session.py             # engine, SessionLocal factory
│  │  ├─ models.py              # SQLAlchemy models (tabel: prices, presets, regimes, opt_*)
│  │  └─ presets_dao.py         # transactional DAO (current + versions)
│  │
│  ├─ opt/
│  │  ├─ __init__.py
│  │  └─ core.py                # (BARU) WFO core library (optuna study, folds, scoring)
│  │
│  ├─ tasks.py                  # Celery app + parent task_start_wfo (pakai opt/core)
│  └─ utils/
│     ├─ __init__.py
│     ├─ excel_symbols.py
│     └─ symbol_resolver.py
│
├─ frontend/
│  ├─ streamlit_app.py
│  ├─ components/
│  │  └─ api.py                 # HTTP wrapper to backend
│  └─ pages/
│     ├─ 1_Screener.py
│     ├─ 2_Analisa_Saham.py
│     ├─ 3_Analisa_Indikator.py
│     └─ 4_Data_Learning.py
│
├─ docs/
│  └─ ARCHITECTURE.md           # (dokumen ini)
│
├─ .cache/
│  ├─ feature_cache/            # NPZ fitur per symbol/interval/params
│  └─ optuna/                   # SQLite per run_id (resume-able)
│
├─ .env
├─ docker-compose.yml           # api, worker, beat, flower, redis, db
└─ backend.Dockerfile


Relasi kunci:

routes/ memanggil screener/ (domain) + opt/core.py (WFO core).

tasks.py memanggil opt/core.py untuk menjalankan WFO di worker Celery.

routes/opt.py hanya meng-enqueue, menyimpan body run ke Redis (resume), mem-publish SSE, dan menangani cancel.

2) Data Flow & Komponen

High-level:

Frontend (Streamlit) → REST ke FastAPI (routes/*)

routes → domain logic (screener/*) & DAO (db/*)

Untuk WFO: routes/opt.py → enqueue tasks.task_start_wfo (Celery) → opt/core.py (Optuna loop)

Worker mem-publish event progres ke Redis (SSE channel) → Frontend subscribe.

Screening & Preset:

engine.apply_indicator_preset membaca preset DB-first dan menerapkannya ke config indikator.

engine.compute_indicators memanggil indicators.build_features sesuai config.

Backtest (vectorized):

screener/backtest.py menyediakan evaluator vectorized (TP/SL/time exit) + helper sinyal sederhana; dipakai oleh adaptor route backtest/WFO. (Anda sudah memasang _eval_trade_vectorized* & _generate_signals_simple.)

WFO (Optuna):

opt/core.py (baru) menyatukan: pembuatan folds, objective (memanggil evaluator riil), scoring composite, dan pengembalian best per pair; tanpa FastAPI.

tasks.py adalah orchestrator Celery untuk multi-pair (symbols×intervals), persist ke DB (opt_runs, opt_results) & SSE progress.

3) Service Specifications (HTTP API)

Base path: /api/v1 (kecuali dinyatakan lain)

3.1 Prices & Bulk

POST /prices/bulk_fetch
Request:

{
  "symbols":["BBCA","BBRI"],
  "intervals":["1d","1h"],
  "start":"2024-01-01",
  "end":"2025-09-14",
  "max_workers": 4
}


Response:

{
  "ok": true,
  "summary": {
    "tasks": 8, "inserted": 12345, "skipped": 678, "errors": 0
  },
  "details": [
    {"symbol":"BBCA","interval":"1h","inserted":..., "skipped":..., "effective_start":"...","effective_end":"..."}
  ]
}

3.2 Indicators Catalog

GET /indicators
Response:

{
  "version":"2025.09.04",
  "generated_at":"<iso>",
  "groups":["trend","momentum", "..."],
  "items":[{"name":"EMA","group":"trend","params":{"fast":{"type":"int","default":20,...},"slow":...},"description":"..."}]
}

3.3 Regime Detection

POST /regimes/detect
Request:

{
  "symbols":["BBCA"],
  "intervals":["1d","1h"],
  "start":"2024-01-01",
  "end":"2025-09-14",
  "window":50,
  "thresholds":{"atr_q_hi":0.8,"atr_q_lo":0.2,"adx_hi":25,"adx_lo":15},
  "return_segments_limit":50,
  "allow_fetch": false
}


Response (ringkas):

{
  "ok": true,
  "updated": {"inserts": 5, "extends": 2},
  "items": [
    {
      "symbol":"BBCA","interval":"1h",
      "effective_start":"...","effective_end":"...",
      "current":{"label":"TREND","metrics":{"atr_pct":..., "adx":...}},
      "segments":[{"label":"TREND","ts_start":"...","ts_end":"...","metrics":{...}}]
    }
  ]
}

3.4 Presets (DB-first)

GET /presets?name=PresetA&symbol=BBCA&interval=1h → baca effective preset
POST /presets → upsert current & append versions
GET /presets/versions?name=PresetA → histori

Payload params_json mengikuti struktur indikator di engine._config_to_params() (EMA/RSI/ADX/ATR/BB/EXTRAS).

3.5 Screening & Backtest (preview)

POST /screen/backtest
Request:

{
  "symbols":["BBCA","BBRI"],
  "intervals":["1h","4h"],
  "mode":"long",
  "date":"2025-09-12",
  "min_rr":1.0,
  "lookback_bars": 600,
  "preset_name":"PresetA",        // optional
  "use_preset": true,             // if true -> ignore override_params
  "override_params": null         // or {"EMA.fast":12,"RSI.window_low":40,...}
}


Response:

{
  "ok": true,
  "summary":{"symbols":2,"intervals":2,"signals":5,"date":"2025-09-12","preset":"PresetA","use_preset":true,"has_override":false},
  "by_interval":{"1h":[...], "4h":[...]},
  "signals":[{"symbol":"BBCA","interval":"1h","entry":..., "tp1":..., "cl":..., "rr_ratio":..., "rank":1, "top_pick":true, ...}]
}


Pemeringkatan & payload sinyal disusun oleh engine.api_screen_run(); dia memanggil compute & preset yang sama seperti screening harian.

3.6 Optimizer / WFO

POST /opt/wfo/start
Request (V2, multi-pair):

{
  "symbols":["BBCA","BBRI"],
  "intervals":["1d","1h"],
  "mode":"swing",
  "start": null, "end": "2025-09-14",
  "cv":{"scheme":"rolling","folds":4,"step_days":20,"window_days":null},
  "search":{"type":"adaptive","n_trials":120,"seed":42},
  "objective":{"weights":{"avg_rr":0.5,"winrate":0.4,"stability":0.1},"dd_penalty": null},
  "publish":{"preset_name":"MyPreset","per_regime": false},
  "runtime":{"ensure_fetch_before_wfo":true,"feature_cache_dir":".cache/feature_cache","max_workers":1},
  "incremental":{"enabled":true,"allow_backfill_days":90,"hard_rebuild_if_catalog_major_changed":true},
  "indicators": ["EMA","RSI","ADX","ATR","BB"]   // optional → auto build search space
}


Response:

{"run_id":"<uuid>","status":"queued","via":"celery(core)"}


GET (SSE) /opt/runs/{run_id}/events
Aliran event (JSON per baris), contoh:

{"type":"status","status":"started","run_id":"<uuid>"}
{"type":"pair_start","pair":{"symbol":"BBCA","interval":"1h"},"idx":1,"total":4}
{"type":"trial_update","pair":{"symbol":"BBCA","interval":"1h"},"trial":7,"value":0.123,"params":{...}}
{"type":"best_update","pair":{"symbol":"BBCA","interval":"1h"},"best":{"score":0.45,"params":{...},"folds":[...]}}
{"type":"status","status":"done","run_id":"<uuid>"}


POST /opt/runs/{run_id}/resume → enqueue ulang body yang sama (resume via Optuna storage).
POST /opt/runs/{run_id}/cancel → set cancel-flag + (best-effort) revoke Celery task.

Router /opt mengelola normalisasi payload (legacy→V2 di-hapus pada versi clean), enqueue Celery, SSE, resume/cancel.

4) Modul & Fungsi Kunci
4.1 screener/engine.py

apply_indicator_preset(db, symbol, interval, preset_name) → IndicatorConfig: baca preset DB-first, support preset regime-aware Base@REG-<label>.

compute_indicators(df, icfg) → DataFrame: join fitur (EMA/RSI/ADX/ATR/BB + extras → indicators.build_features).

run_screening_real(...) → List[signals]: generate sinyal rule-based + score + RR + rekomendasi TP/CL.

api_screen_run(...) → {summary, by_interval, signals}: endpoint-friendly runner + persist signals/features/stats.

4.2 screener/indicators.py

CATALOG & REGISTRY: SoT parameter indikator + builder fungsi compute_*.

build_features(df, indicator_cfg_map) → DataFrame: eksekusi kumpulan indikator sesuai cfg_map (aman NaN/Inf).

4.3 screener/backtest.py

_eval_trade_vectorized / _eval_trade_vectorized_details: evaluator TP/SL/time exit (vectorized).

_generate_signals_simple: helper sinyal BUY sederhana (optional untuk baseline).

4.4 routes/opt.py

POST /opt/wfo/start: validasi, build search-space otomatis (dari daftar indikator), enqueue tasks.task_start_wfo, simpan body ke Redis (resume), publish event pertama.

resume/cancel/events: pengelolaan run_id & SSE.

4.5 opt/core.py (baru, library murni)

make_folds(...) → List[(start,end)]

suggest_params(trial, space_meta) → dict (dotted keys; auto clamp/ordering RSI.low≤high)

evaluate_pair(db, symbol, interval, params, start, end) → metrics (memanggil screener/backtest)

objective(...): hitung skor komposit lintas folds (avg_rr, winrate, stability, penalti drawdown, bonus PF).

run_pair_study(...) → best {params, folds, score} (Optuna storage per run_id, resume-able)

Catatan: opt/core.py tidak menyentuh FastAPI / SSE; itu tugas tasks.py.

4.6 tasks.py (Celery)

task_start_wfo(run_id, body_v2): parent task multi-pair:

tulis header opt_runs (status: running),

loop pair → panggil opt/core.run_pair_study, proyeksikan event SSE (trial_update/best_update),

persist opt_results (per fold), update progress,

finalize header (status: done/failed/aborted).

revoke_run(run_id, terminate=True): best-effort revoke + set cancel-flag (melalui Redis).

Soft/hard time limit Celery sudah diset untuk keamanan eksekusi panjang.

# 13) Database Schema & DDL (PostgreSQL)

Di bawah ini adalah **tabel-tabel yang dipakai**, fungsinya dalam sistem, serta **DDL referensi** (PostgreSQL).  
Semua DDL bersifat _idempotent_ (`IF NOT EXISTS`) dan selaras dengan model di `backend/db/models.py` (kecuali dinyatakan sebaliknya).

> Catatan umum:
> - Tipe waktu: gunakan **UTC**. Pada beberapa tabel historis lama masih disimpan sebagai `timestamp without time zone` (naive-UTC).
> - JSONB: semua payload JSON menggunakan `jsonb` agar dapat diindeks bila diperlukan.
> - `updated_at` dengan _server default_ `now()` berarti nilai awal diisi Postgres; pembaruan berikutnya dilakukan oleh aplikasi.
> - Index tambahan boleh disesuaikan berdasarkan profil query di produksi (lihat `EXPLAIN ANALYZE`).

---

## 13.1 OHLCV & Fetching

### stock_prices — cache harga per bar
Fungsi: Menyimpan OHLCV per `(symbol, ts, interval)` sebagai **sumber kebenaran** untuk semua fitur turunannya.

```sql
CREATE TABLE public.stock_prices (
	symbol text NOT NULL,
	ts timestamptz NOT NULL,
	"interval" text NOT NULL,
	"open" float8 NULL,
	high float8 NULL,
	low float8 NULL,
	"close" float8 NULL,
	volume float8 NULL,
	CONSTRAINT stock_prices_pkey PRIMARY KEY (symbol, ts, "interval")
);
-- indeks bantuan (opsional; PK sudah komposit)
CREATE INDEX IF NOT EXISTS ix_stock_prices_symbol   ON stock_prices(symbol);
CREATE INDEX IF NOT EXISTS ix_stock_prices_ts       ON stock_prices(ts);
CREATE INDEX IF NOT EXISTS ix_stock_prices_interval ON stock_prices(interval);
```

### fetch_log — audit fetch/resample
Fungsi: Log setiap proses fetch/resample (audit & troubleshooting).

```sql
CREATE TABLE public.fetch_log (
	id bigserial NOT NULL,
	symbol text NOT NULL,
	"interval" text NOT NULL,
	started_at timestamptz DEFAULT now() NOT NULL,
	ended_at timestamptz NULL,
	inserted int4 NULL,
	skipped int4 NULL,
	error text NULL,
	CONSTRAINT fetch_log_pkey PRIMARY KEY (id)
);
```

### price_gaps — cache rentang tanggal yang kosong
Fungsi: Menandai rentang _gap_ harga (membantu strategi fetch/resample & validasi).

```sql
CREATE TABLE public.price_gaps (
	id bigserial NOT NULL,
	symbol varchar(64) NOT NULL,
	"interval" varchar(16) NOT NULL,
	start_date date NOT NULL,
	end_date date NOT NULL,
	created_at timestamptz DEFAULT now() NOT NULL,
	updated_at timestamptz DEFAULT now() NOT NULL,
	CONSTRAINT price_gaps_pkey PRIMARY KEY (id)
);
CREATE INDEX ix_price_gaps_sym_iv ON public.price_gaps USING btree (symbol, "interval");
CREATE UNIQUE INDEX uq_price_gaps_symbol_iv_range ON public.price_gaps USING btree (symbol, "interval", start_date, end_date);
```

---

## 13.2 Signals, Features, Outcomes

### signals — sinyal entry (rule-based)
Fungsi: Menyimpan sinyal (hasil screening) per bar.

```sql
CREATE TABLE public.signals (
	id bigserial NOT NULL,
	symbol text NOT NULL,
	ts_signal timestamptz NOT NULL,
	"interval" text NOT NULL,
	"mode" text NULL,
	reason text NULL,
	entry float8 NULL,
	tp1 float8 NULL,
	tp2 float8 NULL,
	cl float8 NULL,
	rr_ratio float8 NULL,
	trend text NULL,
	volume_valid bool NULL,
	created_at timestamptz DEFAULT now() NULL,
	CONSTRAINT signals_pkey PRIMARY KEY (id),
	CONSTRAINT signals_symbol_ts_mode_iv_unique UNIQUE (symbol, ts_signal, mode, "interval")
);
```

### features_at_signal — snapshot fitur di bar sinyal
Fungsi: Menyimpan **snapshot** fitur (non-OHLCV) saat sinyal tercipta.

```sql
CREATE TABLE IF NOT EXISTS features_at_signal (
  signal_id     integer  PRIMARY KEY REFERENCES signals(id) ON DELETE CASCADE,
  features_json jsonb    NOT NULL,
  params_json   jsonb,
  created_at    timestamptz NOT NULL DEFAULT now()
);
```

### signal_outcomes — hasil evaluasi sinyal
Fungsi: Menyimpan outcome TP1/TP2/CL/TIMEOUT, RR aktual, dst.

```sql
CREATE TABLE public.signal_outcomes (
	signal_id int8 NOT NULL,
	outcome text NOT NULL,
	rr_real float8 NULL,
	days_to_outcome int4 NULL,
	ts_hit timestamptz NULL,
	eval_window int4 NULL,
	stats_json jsonb DEFAULT '{}'::jsonb NOT NULL,
	CONSTRAINT signal_outcomes_pkey PRIMARY KEY (signal_id),
	CONSTRAINT uq_signal_outcomes_signal_window UNIQUE (signal_id, eval_window),
	CONSTRAINT signal_outcomes_signal_id_fkey FOREIGN KEY (signal_id) REFERENCES public.signals(id) ON DELETE CASCADE
);
CREATE INDEX idx_signal_outcomes_stats_json ON public.signal_outcomes USING gin (stats_json);
```

---

## 13.3 Learning & Profiles

### indicator_stats — statistik per indikator
Fungsi: Ringkasan statistik tiap indikator untuk `(symbol, interval)` tertentu.

```sql
CREATE TABLE public.indicator_stats (
	symbol text NOT NULL,
	"interval" text NOT NULL,
	"indicator" text NOT NULL,
	params_json jsonb NULL,
	metrics_json jsonb NULL,
	updated_at timestamptz DEFAULT now() NOT NULL,
	CONSTRAINT indicator_stats_pkey PRIMARY KEY (symbol, "interval", indicator)
);
```

### symbol_profiles — hasil learning per pasangan
Fungsi: Menyimpan profil & **suggested parameters** hasil _bulk learning_.

```sql
CREATE TABLE public.symbol_profiles (
	symbol text NOT NULL,
	"interval" text NOT NULL,
	metrics_json jsonb NULL,
	suggested_json jsonb NULL,
	updated_at timestamptz DEFAULT now() NOT NULL,
	CONSTRAINT symbol_profiles_pkey PRIMARY KEY (symbol, "interval")
);
```

### score_models — rekap model/learning run (opsional)
Fungsi: Metadata model/versi/metrics agregat.

```sql
CREATE TABLE public.score_models (
	model_id text NOT NULL,
	"name" text NOT NULL,
	"version" text NOT NULL,
	trained_at timestamptz DEFAULT now() NOT NULL,
	params_json jsonb DEFAULT '{}'::jsonb NOT NULL,
	metrics_json jsonb DEFAULT '{}'::jsonb NOT NULL,
	"path" text NULL,
	active bool DEFAULT true NOT NULL,
	CONSTRAINT score_models_name_version_key UNIQUE (name, version),
	CONSTRAINT score_models_pkey PRIMARY KEY (model_id)
);
CREATE INDEX score_models_active_idx ON public.score_models USING btree (active);
CREATE INDEX score_models_metrics_json_gin ON public.score_models USING gin (metrics_json);
CREATE INDEX score_models_name_active_trained_idx ON public.score_models USING btree (name, active, trained_at DESC);
CREATE INDEX score_models_params_json_gin ON public.score_models USING gin (params_json);
```

---

## 13.4 Presets (DB‑first)

### indicator_presets_current — preset aktif
Fungsi: Menyimpan parameter indikator aktif untuk `(preset_name, symbol, interval)`.

> **Catatan**: Model saat ini mengizinkan `symbol`/`interval` _nullable_ di ORM, tetapi **Primary Key** pada Postgres **tidak menerima NULL**. Untuk preset global/wildcard, gunakan nilai khusus (mis. `'*'`).

```sql
CREATE TABLE public.indicator_presets_current (
	preset_name text NOT NULL,
	symbol text NOT NULL,
	"interval" text NOT NULL,
	params_json jsonb NOT NULL,
	"source" text NULL,
	updated_at timestamptz DEFAULT now() NOT NULL,
	CONSTRAINT indicator_presets_current_pkey PRIMARY KEY (preset_name, symbol, "interval")
);
CREATE INDEX idx_indicator_presets_current_gin ON public.indicator_presets_current USING gin (params_json);
```

### indicator_presets_versions — histori preset
Fungsi: Append‑only histori tiap perubahan preset.

```sql
CREATE TABLE public.indicator_presets_versions (
	id bigserial NOT NULL,
	preset_name text NOT NULL,
	symbol text NULL,
	"interval" text NULL,
	params_json jsonb NOT NULL,
	"source" text NULL,
	created_at timestamptz DEFAULT now() NOT NULL,
	author text NULL,
	CONSTRAINT indicator_presets_versions_pkey PRIMARY KEY (id)
);
CREATE INDEX idx_indicator_presets_versions_gin ON public.indicator_presets_versions USING gin (params_json);
```

---

## 13.5 Regimes (ATR%/ADX)

### symbol_regimes — segmen historis
Fungsi: Menyimpan segmen label `TREND|RANGE|VOLATILE` beserta metrik rata-rata per segmen.

```sql
CREATE TABLE public.symbol_regimes (
	id bigserial NOT NULL,
	symbol text NOT NULL,
	"interval" text NOT NULL,
	ts_start timestamptz NOT NULL,
	ts_end timestamptz NOT NULL,
	"label" text NOT NULL,
	metrics_json jsonb NOT NULL,
	created_at timestamptz DEFAULT now() NOT NULL,
	CONSTRAINT symbol_regimes_pkey PRIMARY KEY (id)
);
CREATE INDEX idx_symbol_regimes_si ON public.symbol_regimes USING btree (symbol, "interval");
```

### symbol_regimes_current — snapshot terkini
Fungsi: Label terakhir + metrik cepat untuk konsumsi UI/engine.

```sql
CREATE TABLE public.symbol_regimes_current (
	symbol text NOT NULL,
	"interval" text NOT NULL,
	"label" text NOT NULL,
	metrics_json jsonb NOT NULL,
	updated_at timestamptz DEFAULT now() NOT NULL,
	CONSTRAINT symbol_regimes_current_pkey PRIMARY KEY (symbol, "interval")
);
```

---

## 13.6 Optimizer / WFO

### opt_runs — header run (resume‑able)
Fungsi: Menyimpan konfigurasi & metrik ringkasan tiap run WFO.

```sql
CREATE TABLE public.opt_runs (
	run_id text NOT NULL,
	created_at timestamptz DEFAULT now() NOT NULL,
	"mode" text NOT NULL,
	intervals jsonb NOT NULL,
	symbols_count int4 NOT NULL,
	params_json jsonb NOT NULL,
	metrics_json jsonb NOT NULL,
	status text DEFAULT 'done'::text NOT NULL,
	updated_at timestamptz DEFAULT now() NOT NULL,
	aborted_at timestamptz NULL,
	started_at timestamptz NULL,
	ended_at timestamptz NULL,
	CONSTRAINT opt_runs_pkey PRIMARY KEY (run_id)
);
CREATE INDEX idx_opt_run_created_at ON public.opt_runs USING btree (created_at DESC);
CREATE INDEX idx_opt_run_mode ON public.opt_runs USING btree (mode);
CREATE INDEX idx_opt_run_status ON public.opt_runs USING btree (status);
CREATE INDEX idx_opt_runs_metrics_gin ON public.opt_runs USING gin (metrics_json);
CREATE INDEX idx_opt_runs_params_gin ON public.opt_runs USING gin (params_json);
```

### opt_results — skor per fold (best params per pair)
Fungsi: Menyimpan hasil per‑fold untuk **best params** per `(symbol, interval)` pada suatu run.

```sql
CREATE TABLE IF NOT EXISTS opt_results (
  run_id      text    NOT NULL REFERENCES opt_runs(run_id) ON DELETE CASCADE,
  symbol      text    NOT NULL,
  interval    text    NOT NULL,
  fold        integer NOT NULL,
  params_json  jsonb NOT NULL DEFAULT '{}'::jsonb,
  metrics_json jsonb NOT NULL DEFAULT '{}'::jsonb,
  CONSTRAINT opt_results_pkey PRIMARY KEY (run_id, symbol, "interval", fold),
  CONSTRAINT opt_results_run_id_fkey FOREIGN KEY (run_id) REFERENCES public.opt_runs(run_id) ON DELETE CASCADE
);
```

### (Opsional) opt_trial_log — log granular trial Optuna
Fungsi: Diagnostik/performance per‑trial (memudahkan _resume_ & audit).  
Status: **sudah dibuat** terpisah via PR‑05; skema di bawah adalah **referensi** umum (boleh beda tipis di instalasi Anda).

```sql
CREATE TABLE public.opt_trial_log (
	run_id text NOT NULL,
	symbol text NOT NULL,
	"interval" text NOT NULL,
	params_hash text NOT NULL,
	params_json jsonb NOT NULL,
	fold_scores jsonb NULL,
	objective float8 NULL,
	state text NOT NULL,
	error_text text NULL,
	created_at timestamptz DEFAULT now() NULL,
	updated_at timestamptz DEFAULT now() NULL,
	CONSTRAINT opt_trial_log_pkey PRIMARY KEY (run_id, symbol, "interval", params_hash)
);
CREATE INDEX idx_opt_trial_log_pair ON public.opt_trial_log USING btree (symbol, "interval");
```

---

## 13.7 Feature Cache (on‑disk + DB)

### feature_cache — metadata file NPZ fitur
Fungsi: Metadata cache fitur per `(symbol, interval, params_hash, start_ts, end_ts)` untuk menghindari komputasi ulang.

```sql
CREATE TABLE public.feature_cache (
	symbol text NOT NULL,
	"interval" text NOT NULL,
	params_hash text NOT NULL,
	params_json jsonb DEFAULT '{}'::jsonb NOT NULL,
	start_ts timestamptz NOT NULL,
	end_ts timestamptz NOT NULL,
	n_rows int4 NOT NULL,
	"path" text NOT NULL,
	etag text NULL,
	metrics_json jsonb DEFAULT '{}'::jsonb NOT NULL,
	preview_json jsonb NULL,
	last_index_ns int8 NULL,
	supports_incremental bool DEFAULT false NOT NULL,
	checksum text NULL,
	catalog_version int4 DEFAULT 1 NOT NULL,
	updated_at timestamptz DEFAULT now() NOT NULL,
	CONSTRAINT pk_feature_cache PRIMARY KEY (symbol, "interval", params_hash, start_ts, end_ts)
);
CREATE INDEX gin_feature_cache_params_json ON public.feature_cache USING gin (params_json);
CREATE INDEX idx_feature_cache_lastidx ON public.feature_cache USING btree (symbol, "interval", params_hash, last_index_ns);
CREATE INDEX idx_feature_cache_pair ON public.feature_cache USING btree (symbol, "interval");
CREATE INDEX idx_feature_cache_params ON public.feature_cache USING btree (symbol, "interval", params_hash);
CREATE INDEX idx_feature_cache_updated_at ON public.feature_cache USING btree (updated_at DESC);
```

---

## 13.8 Relasi Utama (ringkas)

- `opt_results.run_id  → opt_runs.run_id` (CASCADE DELETE)
- `features_at_signal.signal_id  → signals.id` (CASCADE DELETE)
- `signal_outcomes.signal_id     → signals.id` (CASCADE DELETE)

6) Scoring & Search Space

Search space otomatis: Router opt akan membangun space_meta dari daftar indikator yang dikirim UI (body.indicators) bila space_meta kosong; baseline: EMA/RSI/ADX/ATR/BB + trade evaluator params (tp_atr, sl_atr, max_hold).

Skor komposit: 0.5*avg_rr + 0.4*winrate + 0.1*stability − (dd_penalty*max_dd) + 0.05*max(0,pf−1) (angka dapat diubah lewat body).

7) Kontrak SSE (Events)

status — queued|started|aborting|aborted|failed|done

pair_start — indeks pair berjalan + total

trial_update — nomor trial, nilai objektif, params

best_update — best untuk pair (score/params/folds)

progress — ringkasan pair_done/pair_total

error — error singkat saat gagal

8) Performa & Keandalan

Vectorized evaluator; windowed indices untuk TP/SL/time-exit.

Cache harga: ensure+resample → UPSERT kembali agar panggilan berikutnya murah.

Optuna storage per run_id (.cache/optuna/<run>) → resume-able, tahan restart.

SSE memakai Redis pub/sub; cancel-flag dicek berkala oleh worker.

9) Dependency Graph (ringkas)
frontend → routes/* → screener/engine.py → screener/indicators.py
                       └→ fetcher/resample.py + db/session.py + db/models.py

/opt/wfo (routes/opt.py) → Celery(tasks.task_start_wfo) → opt/core.py
                                                └→ screener/backtest.py (eval)
                                                └→ db/session.py + db/models.py
                                                └→ Redis (SSE events)


— Referensi implementasi preset & screening ada di engine.py, termasuk preset regime-aware dan penyusunan payload screening untuk API.
— Jalur enqueue, SSE, resume/cancel untuk WFO ada di routes/opt.py.

10) Hal-hal yang Sudah Dilakukan

DB-first preset (current + versions) terintegrasi ke engine & screening.

Evaluator vectorized (TP/SL/time) siap pakai (screener/backtest.py).

WFO Celery parent task (tasks.py) lengkap: store header, progress, persist best per fold, SSE.

Auto search-space builder dari indicators ketika space_meta kosong.

Regime detection & preset regime-aware (Preset@REG-<label>).

Resume WFO via Optuna storage (per-run SQLite).

11) TODO / Next

opt/core.py (finalize)

Satukan helper folds, objective, scorer, dan adapter evaluator (panggil screener/backtest).

Ekspor fungsi: run_pair_study, suggest_params, make_folds, evaluate_pair.

Observability Optuna

(Opsional) opt_trial_log untuk rekam granular trial (params_hash, fold_scores).

Telemetry: pruned counts, time per stage.

Feature Cache metadata (DB)

Tambahkan write feature_cache (opsional) saat best params dipilih.

Front-end polish

Event SSE: indikator progress per pair (bar progress) + tombol cancel yang memanggil /opt/runs/{id}/cancel.

Hardening & Tests

Unit test untuk _broadcast_indices (evaluator) & preset overrides.

Integration test WFO minimal (2 symbols × 1 interval × 2 folds × 5 trials).

12) Change Log (singkat)

2025-09-14: Dokumen dirapikan (folder final), jelaskan relasi /opt/core ↔ tasks.py, tambah service specs request/response, dan dependency graph terbaru.

2025-09-09: Resume WFO via Optuna storage; SSE progress; regime delta.

2025-09-04: One-Click Optimize (Learning → Publish → Auto Regime); backtest_range lite.