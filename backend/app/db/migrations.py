"""Idempotent SQLite schema migrations for Colab Model Studio."""

from __future__ import annotations

import json

import aiosqlite

_ACTIVE_STATUSES = "('provisioning','bootstrapping','ready','stopping')"

DDL_STATEMENTS: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE, display_name TEXT,
        password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'operator',
        permissions_json TEXT NOT NULL DEFAULT '[]', is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_login_at TEXT);""",
    """CREATE TABLE IF NOT EXISTS custom_models (
        id TEXT PRIMARY KEY, spec_json TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'custom', updated_at TEXT NOT NULL);""",
    """CREATE TABLE IF NOT EXISTS admin_sessions (
        id TEXT PRIMARY KEY, token_hash TEXT NOT NULL UNIQUE, username TEXT NOT NULL,
        user_id TEXT, ip_address TEXT, user_agent TEXT,
        created_at TEXT NOT NULL, expires_at TEXT NOT NULL, revoked_at TEXT);""",
    "CREATE INDEX IF NOT EXISTS idx_admin_sessions_token_active "
    "ON admin_sessions (token_hash) WHERE revoked_at IS NULL;",
    """CREATE TABLE IF NOT EXISTS api_keys (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, key_prefix TEXT NOT NULL,
        key_hash TEXT NOT NULL UNIQUE, rpm_limit INTEGER NOT NULL DEFAULT 60,
        created_at TEXT NOT NULL, last_used_at TEXT, expires_at TEXT, revoked_at TEXT,
        allowed_runtime_ids_json TEXT, allowed_models_json TEXT, allowed_workflows_json TEXT);""",
    "CREATE INDEX IF NOT EXISTS idx_api_keys_hash_active "
    "ON api_keys (key_hash) WHERE revoked_at IS NULL;",
    "CREATE TABLE IF NOT EXISTS settings_kv ("
    "key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_at TEXT NOT NULL);",
    """CREATE TABLE IF NOT EXISTS runtimes (
        id TEXT PRIMARY KEY, label TEXT, gpu_type TEXT NOT NULL, requested_gpu_type TEXT,
        high_mem INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL,
        models_json TEXT NOT NULL DEFAULT '[]', endpoint_id TEXT,
        comfy_local_port INTEGER, tts_local_port INTEGER, llm_local_port INTEGER,
        idle_timeout_sec INTEGER NOT NULL DEFAULT 1800,
        hard_ceiling_sec INTEGER NOT NULL DEFAULT 14400,
        last_activity_at TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        stopped_at TEXT, error_message TEXT, generation INTEGER NOT NULL DEFAULT 1,
        cu_per_hour REAL NOT NULL DEFAULT 0.0, vram_used_gb REAL NOT NULL DEFAULT 0.0,
        vram_total_gb REAL NOT NULL DEFAULT 0.0,
        keep_alive_policy TEXT NOT NULL DEFAULT 'idle_reap',
        warmup_models INTEGER NOT NULL DEFAULT 1, respawn_count INTEGER NOT NULL DEFAULT 0,
        consecutive_failures INTEGER NOT NULL DEFAULT 0,
        max_daily_respawns INTEGER NOT NULL DEFAULT 3,
        min_balance_cu_floor REAL NOT NULL DEFAULT 200.0,
        instance_mode TEXT NOT NULL DEFAULT 'single', respawn_window_started_at TEXT,
        provision_retry_mode TEXT NOT NULL DEFAULT 'fixed_count',
        provision_max_retries INTEGER NOT NULL DEFAULT 10,
        provision_retry_interval_sec INTEGER NOT NULL DEFAULT 15,
        ready_at TEXT,
        launch_mode TEXT NOT NULL DEFAULT 'standard',
        notebook_id TEXT,
        notebook_cells_json TEXT NOT NULL DEFAULT '[]',
        gdrive_enabled INTEGER NOT NULL DEFAULT 0,
        gdrive_folder TEXT NOT NULL DEFAULT 'ColabStudio',
        gdrive_sync_dirs_json TEXT NOT NULL DEFAULT
            '["outputs","workspace","comfy_user","models","hf_cache","custom_nodes"]',
        sync_outputs_to_vps INTEGER NOT NULL DEFAULT 1,
        drive_mount_status TEXT NOT NULL DEFAULT 'disabled',
        ssh_available INTEGER NOT NULL DEFAULT 1,
        gpu_variant TEXT,
        gpu_model_name TEXT);""",
    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_runtimes_active_comfy_port "
    f"ON runtimes (comfy_local_port) "
    f"WHERE comfy_local_port IS NOT NULL AND status IN {_ACTIVE_STATUSES};",
    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_runtimes_active_tts_port "
    f"ON runtimes (tts_local_port) "
    f"WHERE tts_local_port IS NOT NULL AND status IN {_ACTIVE_STATUSES};",
    "CREATE INDEX IF NOT EXISTS idx_runtimes_status ON runtimes (status);",
    "CREATE INDEX IF NOT EXISTS idx_runtimes_endpoint_id ON runtimes (endpoint_id);",
    """CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, model_id TEXT NOT NULL,
        runtime_id TEXT REFERENCES runtimes(id) ON DELETE SET NULL,
        api_key_id TEXT REFERENCES api_keys(id) ON DELETE SET NULL,
        status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0.0,
        prompt TEXT NOT NULL DEFAULT '', params_json TEXT NOT NULL DEFAULT '{}',
        artifact_id TEXT, error_code TEXT, error_message TEXT,
        created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT);""",
    "CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs (status, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_jobs_runtime_id ON jobs (runtime_id);",
    """CREATE TABLE IF NOT EXISTS artifacts (
        id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
        filename TEXT NOT NULL, mime_type TEXT NOT NULL, size_bytes INTEGER NOT NULL,
        sha256 TEXT NOT NULL, storage_path TEXT NOT NULL,
        created_at TEXT NOT NULL, expires_at TEXT NOT NULL);""",
    "CREATE INDEX IF NOT EXISTS idx_artifacts_expires_at ON artifacts (expires_at);",
    """CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL,
        runtime_id TEXT, job_id TEXT,
        payload_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL);""",
    "CREATE INDEX IF NOT EXISTS idx_events_created_at ON events (created_at);",
    """CREATE TABLE IF NOT EXISTS workflows (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
        category TEXT NOT NULL DEFAULT 'general', version INTEGER NOT NULL DEFAULT 1,
        is_builtin INTEGER NOT NULL DEFAULT 0, is_published INTEGER NOT NULL DEFAULT 0,
        is_hidden INTEGER NOT NULL DEFAULT 0, owner_user_id TEXT,
        owner_username TEXT NOT NULL DEFAULT 'system', spec_json TEXT NOT NULL,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL);""",
    "CREATE INDEX IF NOT EXISTS idx_workflows_category_updated "
    "ON workflows (category, updated_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_workflows_published "
    "ON workflows (is_published, updated_at DESC);",
    """CREATE TABLE IF NOT EXISTS workflow_runs (
        id TEXT PRIMARY KEY,
        workflow_id TEXT NOT NULL REFERENCES workflows(id) ON DELETE CASCADE,
        workflow_name TEXT NOT NULL, workflow_version INTEGER NOT NULL DEFAULT 1,
        triggered_by_kind TEXT NOT NULL DEFAULT 'admin',
        triggered_by_subject TEXT NOT NULL DEFAULT 'admin',
        owner_user_id TEXT, api_key_id TEXT REFERENCES api_keys(id) ON DELETE SET NULL,
        status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0.0,
        inputs_json TEXT NOT NULL DEFAULT '{}', spec_snapshot_json TEXT NOT NULL,
        steps_json TEXT NOT NULL DEFAULT '[]', output_asset_ids_json TEXT NOT NULL DEFAULT '[]',
        error_code TEXT, error_message TEXT,
        created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT);""",
    "CREATE INDEX IF NOT EXISTS idx_workflow_runs_workflow_created "
    "ON workflow_runs (workflow_id, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_workflow_runs_status_created "
    "ON workflow_runs (status, created_at DESC);",
    """CREATE TABLE IF NOT EXISTS studio_assets (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'upload',
        title TEXT NOT NULL DEFAULT '', filename TEXT NOT NULL, mime_type TEXT NOT NULL,
        size_bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, storage_path TEXT NOT NULL,
        width INTEGER, height INTEGER, duration_sec REAL,
        pinned INTEGER NOT NULL DEFAULT 0, category TEXT NOT NULL DEFAULT 'uncategorized',
        is_nsfw INTEGER NOT NULL DEFAULT 0, tags_json TEXT NOT NULL DEFAULT '[]',
        metadata_json TEXT NOT NULL DEFAULT '{}', workflow_id TEXT, workflow_run_id TEXT,
        step_id TEXT, owner_user_id TEXT, owner_username TEXT NOT NULL DEFAULT 'admin',
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, expires_at TEXT, job_id TEXT);""",
    "CREATE INDEX IF NOT EXISTS idx_studio_assets_kind_created "
    "ON studio_assets (kind, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_assets_owner_created "
    "ON studio_assets (owner_user_id, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_assets_run_id ON studio_assets (workflow_run_id);",
    "CREATE INDEX IF NOT EXISTS idx_studio_assets_pinned "
    "ON studio_assets (pinned, created_at DESC);",
    """CREATE TABLE IF NOT EXISTS runtime_notebooks (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        is_builtin INTEGER NOT NULL DEFAULT 0,
        gdrive_enabled INTEGER NOT NULL DEFAULT 1,
        gdrive_folder TEXT NOT NULL DEFAULT 'ColabStudio',
        gdrive_sync_dirs_json TEXT NOT NULL DEFAULT
            '["outputs","workspace","comfy_user","models","hf_cache","custom_nodes"]',
        sync_outputs_to_vps INTEGER NOT NULL DEFAULT 1,
        cells_json TEXT NOT NULL DEFAULT '[]',
        owner_user_id TEXT,
        owner_username TEXT NOT NULL DEFAULT 'system',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL);""",
    "CREATE INDEX IF NOT EXISTS idx_runtime_notebooks_updated "
    "ON runtime_notebooks (updated_at DESC);",
    """CREATE TABLE IF NOT EXISTS notebook_cell_runs (
        id TEXT PRIMARY KEY,
        runtime_id TEXT NOT NULL REFERENCES runtimes(id) ON DELETE CASCADE,
        cell_id TEXT NOT NULL,
        cell_title TEXT NOT NULL DEFAULT '',
        cell_kind TEXT NOT NULL DEFAULT 'custom',
        status TEXT NOT NULL,
        code_snapshot TEXT NOT NULL DEFAULT '',
        outputs_json TEXT NOT NULL DEFAULT '[]',
        error_message TEXT,
        started_at TEXT NOT NULL,
        finished_at TEXT);""",
    "CREATE INDEX IF NOT EXISTS idx_notebook_cell_runs_runtime "
    "ON notebook_cell_runs (runtime_id, started_at DESC);",
    """CREATE TABLE IF NOT EXISTS tracker_feed_items (
        id TEXT PRIMARY KEY,
        report_date TEXT NOT NULL,
        display_name TEXT NOT NULL,
        hf_repo TEXT,
        repo_url TEXT,
        kind TEXT NOT NULL,
        engine TEXT NOT NULL,
        precision TEXT NOT NULL,
        vram_gb REAL NOT NULL,
        license_name TEXT NOT NULL,
        license_tier TEXT NOT NULL DEFAULT 'permissive',
        license_warning TEXT,
        readiness TEXT NOT NULL DEFAULT 'unknown',
        highlights TEXT NOT NULL DEFAULT '',
        spec_json TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'new',
        first_seen_at TEXT NOT NULL,
        last_seen_at TEXT NOT NULL,
        imported_at TEXT);""",
    "CREATE INDEX IF NOT EXISTS idx_tracker_feed_date_status "
    "ON tracker_feed_items (report_date DESC, status, id);",
    """CREATE TABLE IF NOT EXISTS runtime_synced_outputs (
        scope_key TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        mtime_sec INTEGER NOT NULL,
        runtime_id TEXT,
        rel_path TEXT NOT NULL,
        gdrive_path TEXT,
        sha256 TEXT,
        asset_id TEXT,
        status TEXT NOT NULL DEFAULT 'synced',
        created_at TEXT NOT NULL,
        PRIMARY KEY (scope_key, size_bytes, mtime_sec));""",
    "CREATE INDEX IF NOT EXISTS idx_runtime_synced_outputs_runtime "
    "ON runtime_synced_outputs (runtime_id, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_runtime_synced_outputs_sha256 "
    "ON runtime_synced_outputs (sha256) WHERE sha256 IS NOT NULL;",
    """CREATE TABLE IF NOT EXISTS studio_voices (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        voice_type TEXT NOT NULL DEFAULT 'cloned',
        model_id TEXT NOT NULL DEFAULT 'qwen3-tts',
        base_voice TEXT,
        language TEXT NOT NULL DEFAULT 'auto',
        languages_json TEXT NOT NULL DEFAULT '[]',
        reference_asset_id TEXT,
        reference_text TEXT,
        design_prompt TEXT,
        default_params_json TEXT NOT NULL DEFAULT '{}',
        lora_storage_path TEXT,
        lora_gdrive_relpath TEXT,
        lora_size_bytes INTEGER NOT NULL DEFAULT 0,
        lora_status TEXT NOT NULL DEFAULT 'none',
        preview_asset_id TEXT,
        tags_json TEXT NOT NULL DEFAULT '[]',
        owner_user_id TEXT,
        owner_username TEXT NOT NULL DEFAULT 'admin',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL);""",
    "CREATE INDEX IF NOT EXISTS idx_studio_voices_updated "
    "ON studio_voices (updated_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_voices_model "
    "ON studio_voices (model_id, updated_at DESC);",
    """CREATE TABLE IF NOT EXISTS voice_finetune_jobs (
        id TEXT PRIMARY KEY,
        voice_id TEXT NOT NULL REFERENCES studio_voices(id) ON DELETE CASCADE,
        voice_name TEXT NOT NULL DEFAULT '',
        model_id TEXT NOT NULL,
        runtime_id TEXT REFERENCES runtimes(id) ON DELETE SET NULL,
        remote_job_id TEXT,
        status TEXT NOT NULL,
        progress REAL NOT NULL DEFAULT 0.0,
        current_step INTEGER NOT NULL DEFAULT 0,
        total_steps INTEGER NOT NULL DEFAULT 0,
        loss REAL,
        dataset_json TEXT NOT NULL DEFAULT '[]',
        hyperparams_json TEXT NOT NULL DEFAULT '{}',
        logs_tail TEXT NOT NULL DEFAULT '',
        adapter_size_bytes INTEGER NOT NULL DEFAULT 0,
        error_message TEXT,
        owner_user_id TEXT,
        owner_username TEXT NOT NULL DEFAULT 'admin',
        created_at TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT,
        updated_at TEXT NOT NULL);""",
    "CREATE INDEX IF NOT EXISTS idx_voice_finetune_jobs_voice "
    "ON voice_finetune_jobs (voice_id, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_voice_finetune_jobs_status "
    "ON voice_finetune_jobs (status, created_at DESC);",
    """CREATE TABLE IF NOT EXISTS voice_extract_jobs (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL DEFAULT '',
        source_kind TEXT NOT NULL DEFAULT 'upload',
        source_label TEXT NOT NULL DEFAULT '',
        source_asset_id TEXT,
        gdrive_relpath TEXT,
        separation_mode TEXT NOT NULL DEFAULT 'studio',
        dereverb INTEGER NOT NULL DEFAULT 1,
        language TEXT NOT NULL DEFAULT 'auto',
        detected_language TEXT,
        num_speakers INTEGER NOT NULL DEFAULT 0,
        start_sec REAL,
        end_sec REAL,
        anchor_voice_id TEXT,
        runtime_id TEXT REFERENCES runtimes(id) ON DELETE SET NULL,
        remote_job_id TEXT,
        status TEXT NOT NULL,
        progress REAL NOT NULL DEFAULT 0.0,
        duration_sec REAL NOT NULL DEFAULT 0.0,
        separation_engine TEXT NOT NULL DEFAULT '',
        embedding_engine TEXT NOT NULL DEFAULT '',
        has_anchor INTEGER NOT NULL DEFAULT 0,
        speakers_json TEXT NOT NULL DEFAULT '[]',
        segments_json TEXT NOT NULL DEFAULT '[]',
        embeddings_json TEXT NOT NULL DEFAULT '{}',
        vocals_ready INTEGER NOT NULL DEFAULT 0,
        logs_tail TEXT NOT NULL DEFAULT '',
        error_message TEXT,
        owner_user_id TEXT,
        owner_username TEXT NOT NULL DEFAULT 'admin',
        created_at TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT,
        updated_at TEXT NOT NULL);""",
    "CREATE INDEX IF NOT EXISTS idx_voice_extract_jobs_created "
    "ON voice_extract_jobs (created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_voice_extract_jobs_status "
    "ON voice_extract_jobs (status, created_at DESC);",
)


_POST_MIGRATION_INDEXES: tuple[str, ...] = (
    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_runtimes_active_llm_port "
    f"ON runtimes (llm_local_port) "
    f"WHERE llm_local_port IS NOT NULL AND status IN {_ACTIVE_STATUSES};",
    "CREATE INDEX IF NOT EXISTS idx_studio_assets_nsfw_cat_created "
    "ON studio_assets (is_nsfw, category, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_assets_source_sha256 "
    "ON studio_assets (source, sha256);",
)

_DROP_TRIGGER_STATEMENTS: tuple[str, ...] = (
    "DROP TRIGGER IF EXISTS trg_runtimes_port_excl_ins;",
    "DROP TRIGGER IF EXISTS trg_runtimes_port_excl_upd;",
)


def _port_collision_trigger(name: str, event: str) -> str:
    return (
        f"CREATE TRIGGER IF NOT EXISTS {name} BEFORE {event} ON runtimes FOR EACH ROW "
        f"WHEN NEW.status IN {_ACTIVE_STATUSES} AND ("
        "(NEW.comfy_local_port IS NOT NULL AND NEW.tts_local_port IS NOT NULL "
        "AND NEW.comfy_local_port = NEW.tts_local_port) "
        "OR (NEW.comfy_local_port IS NOT NULL AND NEW.llm_local_port IS NOT NULL "
        "AND NEW.comfy_local_port = NEW.llm_local_port) "
        "OR (NEW.tts_local_port IS NOT NULL AND NEW.llm_local_port IS NOT NULL "
        "AND NEW.tts_local_port = NEW.llm_local_port) "
        f"OR (NEW.comfy_local_port IS NOT NULL AND EXISTS (SELECT 1 FROM runtimes r "
        f"WHERE r.id != NEW.id AND r.status IN {_ACTIVE_STATUSES} "
        "AND (r.tts_local_port = NEW.comfy_local_port "
        "OR r.llm_local_port = NEW.comfy_local_port))) "
        f"OR (NEW.tts_local_port IS NOT NULL AND EXISTS (SELECT 1 FROM runtimes r "
        f"WHERE r.id != NEW.id AND r.status IN {_ACTIVE_STATUSES} "
        "AND (r.comfy_local_port = NEW.tts_local_port "
        "OR r.llm_local_port = NEW.tts_local_port))) "
        f"OR (NEW.llm_local_port IS NOT NULL AND EXISTS (SELECT 1 FROM runtimes r "
        f"WHERE r.id != NEW.id AND r.status IN {_ACTIVE_STATUSES} "
        "AND (r.comfy_local_port = NEW.llm_local_port "
        "OR r.tts_local_port = NEW.llm_local_port)))) "
        "BEGIN SELECT RAISE(ABORT, "
        "'active port collision across comfy_local_port, tts_local_port, and llm_local_port'); END;"
    )


_TRIGGER_STATEMENTS: tuple[str, ...] = (
    _port_collision_trigger("trg_runtimes_port_excl_ins", "INSERT"),
    _port_collision_trigger("trg_runtimes_port_excl_upd", "UPDATE"),
)

_COLUMN_MIGRATIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("runtimes", (
        ("llm_local_port", "INTEGER"),
        ("keep_alive_policy", "TEXT NOT NULL DEFAULT 'idle_reap'"),
        ("warmup_models", "INTEGER NOT NULL DEFAULT 1"),
        ("respawn_count", "INTEGER NOT NULL DEFAULT 0"),
        ("consecutive_failures", "INTEGER NOT NULL DEFAULT 0"),
        ("max_daily_respawns", "INTEGER NOT NULL DEFAULT 3"),
        ("min_balance_cu_floor", "REAL NOT NULL DEFAULT 200.0"),
        ("instance_mode", "TEXT NOT NULL DEFAULT 'single'"),
        ("respawn_window_started_at", "TEXT"),
        ("provision_retry_mode", "TEXT NOT NULL DEFAULT 'fixed_count'"),
        ("provision_max_retries", "INTEGER NOT NULL DEFAULT 10"),
        ("provision_retry_interval_sec", "INTEGER NOT NULL DEFAULT 15"),
        ("ready_at", "TEXT"),
        ("launch_mode", "TEXT NOT NULL DEFAULT 'standard'"),
        ("notebook_id", "TEXT"),
        ("notebook_cells_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("gdrive_enabled", "INTEGER NOT NULL DEFAULT 0"),
        ("gdrive_folder", "TEXT NOT NULL DEFAULT 'ColabStudio'"),
        (
            "gdrive_sync_dirs_json",
            "TEXT NOT NULL DEFAULT "
            "'[\"outputs\",\"workspace\",\"comfy_user\",\"models\",\"hf_cache\",\"custom_nodes\"]'",
        ),
        ("sync_outputs_to_vps", "INTEGER NOT NULL DEFAULT 1"),
        ("drive_mount_status", "TEXT NOT NULL DEFAULT 'disabled'"),
        ("ssh_available", "INTEGER NOT NULL DEFAULT 1"),
        ("gpu_variant", "TEXT"),
        ("gpu_model_name", "TEXT"),
    )),
    ("admin_sessions", (("user_id", "TEXT"),)),
    ("api_keys", (
        ("expires_at", "TEXT"),
        ("allowed_runtime_ids_json", "TEXT"),
        ("allowed_models_json", "TEXT"),
        ("allowed_workflows_json", "TEXT"),
    )),
    ("workflows", (("is_hidden", "INTEGER NOT NULL DEFAULT 0"),)),
    ("studio_assets", (
        ("expires_at", "TEXT"),
        ("job_id", "TEXT"),
        ("category", "TEXT NOT NULL DEFAULT 'uncategorized'"),
        ("is_nsfw", "INTEGER NOT NULL DEFAULT 0"),
    )),
)


async def _apply_missing_columns(
    conn: aiosqlite.Connection,
    table_name: str,
    columns: tuple[tuple[str, str], ...],
) -> None:
    cursor = await conn.execute(f"PRAGMA table_info({table_name})")
    rows = await cursor.fetchall()
    await cursor.close()
    existing_cols = {str(row[1]) for row in rows}
    for col_name, col_def in columns:
        if col_name not in existing_cols:
            await conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")


async def _migrate_legacy_a100_gpu_rate(conn: aiosqlite.Connection) -> None:
    """Split legacy bare `A100` override in settings_kv into A100-40GB / A100-80GB idempotently."""
    cur = await conn.execute(
        "SELECT value_json, updated_at FROM settings_kv WHERE key = 'gpu_cu_rates_v1' LIMIT 1"
    )
    row = await cur.fetchone()
    await cur.close()
    if row is None or not row[0]:
        return
    try:
        data = json.loads(str(row[0]))
    except (ValueError, TypeError):
        return
    if not isinstance(data, dict) or "A100" not in data:
        return
    legacy = data.pop("A100", None)
    if isinstance(legacy, dict):
        try:
            rate = float(legacy.get("cu_per_hour", 0.0))
        except (TypeError, ValueError):
            rate = 0.0
        src = str(legacy.get("source") or "calibrated")
        if 0.01 <= rate <= 500.0:
            target_key = "A100-80GB" if (src == "calibrated" and rate >= 8.2) else "A100-40GB"
            if target_key not in data:
                data[target_key] = legacy
    payload = json.dumps(data, separators=(",", ":"))
    await conn.execute(
        "UPDATE settings_kv SET value_json = ? WHERE key = 'gpu_cu_rates_v1'",
        (payload,),
    )


async def run_migrations(conn: aiosqlite.Connection) -> None:
    """Apply all schema DDL statements, triggers, and additive column migrations idempotently."""
    for statement in DDL_STATEMENTS:
        await conn.execute(statement)
    for table_name, cols in _COLUMN_MIGRATIONS:
        await _apply_missing_columns(conn, table_name, cols)
    for index_sql in _POST_MIGRATION_INDEXES:
        await conn.execute(index_sql)
    for drop_sql in _DROP_TRIGGER_STATEMENTS:
        await conn.execute(drop_sql)
    for trigger_sql in _TRIGGER_STATEMENTS:
        await conn.execute(trigger_sql)
    await _migrate_legacy_a100_gpu_rate(conn)
