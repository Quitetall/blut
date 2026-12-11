PRAGMA user_version=5;
CREATE TABLE artifacts (
    job_id        TEXT NOT NULL,
    stage_idx     INTEGER NOT NULL,
    stage_name    TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    kind          TEXT NOT NULL,
    schema_ver    INTEGER NOT NULL,
    sidecar_path  TEXT,
    produced_unix INTEGER,
    -- 1 when this job served the artifact from cache instead of producing it.
    reused        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (job_id, stage_idx)
);
CREATE TABLE gauges (
    job_id            TEXT NOT NULL,
    node_idx          INTEGER NOT NULL,
    wall_unix         INTEGER NOT NULL,
    gpu_util          REAL,
    gpu_mem_mib       REAL,
    gpu_temp_c        REAL,
    gpu_power_w       REAL,
    host_ram_mib      REAL,
    host_disk_free_mib REAL,
    PRIMARY KEY (job_id, node_idx, wall_unix)
);
CREATE TABLE lineage_edges (
    job_id      TEXT NOT NULL,
    to_idx      INTEGER NOT NULL,
    input_hash  TEXT NOT NULL,
    output_hash TEXT NOT NULL,
    PRIMARY KEY (job_id, to_idx, input_hash)
);
CREATE TABLE metrics (
    job_id    TEXT NOT NULL,
    node_idx  INTEGER NOT NULL,
    step      INTEGER NOT NULL,
    metric    TEXT NOT NULL,
    value     REAL NOT NULL,
    wall_unix INTEGER,
    PRIMARY KEY (job_id, node_idx, step, metric)
);
CREATE TABLE partition_status (
    tenant             TEXT NOT NULL,
    recipe             TEXT NOT NULL,
    partition_set      TEXT NOT NULL,
    partition_key      TEXT NOT NULL,
    job_id              TEXT NOT NULL,
    outcome             TEXT NOT NULL,
    resolved_args_json  TEXT NOT NULL,
    input_fingerprint   TEXT NOT NULL,
    recorded_unix       INTEGER NOT NULL,
    PRIMARY KEY (tenant, recipe, partition_set, partition_key)
);
CREATE TABLE runs (
    job_id             TEXT PRIMARY KEY,
    recipe             TEXT NOT NULL,
    config_fingerprint TEXT,
    git_sha            TEXT,
    started_unix       INTEGER,
    ended_unix         INTEGER,
    outcome            TEXT,
    host               TEXT,
    gpu_name           TEXT,
    ram_gib            INTEGER,
    vram_mib           INTEGER,
    -- ADR 0096: the owning tenant. `default` = the flat/pre-tenancy namespace.
    -- A `clinical`/`restricted` tenant's rows are fail-closed excluded from any
    -- exported graph/card (ADR 0061/0099).
    tenant             TEXT NOT NULL DEFAULT 'default',
    -- Explicit experiment/campaign grouping. NULL legacy rows fall back to the
    -- recipe name in experiment queries.
    experiment         TEXT,
    -- ADR 0090: canonical recipe args persisted at <job>/args.json. Nullable
    -- for legacy/imported runs whose source file predates this index column.
    args_json          TEXT
);
CREATE INDEX idx_artifacts_hash ON artifacts(content_hash);
CREATE INDEX idx_edges_output ON lineage_edges(output_hash);
CREATE INDEX idx_metrics_metric_val ON metrics(metric, value);
CREATE INDEX idx_partition_status_job ON partition_status(job_id);
INSERT INTO "artifacts" VALUES('gold-job',0,'gen','aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa','eeg',1,NULL,1700000000,0);
INSERT INTO "artifacts" VALUES('gold-job',1,'train','bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb','eeg',1,NULL,1700000001,0);
INSERT INTO "lineage_edges" VALUES('gold-job',1,'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa','bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb');
INSERT INTO "metrics" VALUES('gold-job',1,1,'loss',1.25,1700000050);
INSERT INTO "runs" VALUES('gold-job','toy_recipe','cfg-aaaa','abc1234',1700000000,1700000100,'completed','gold-host',NULL,NULL,NULL,'toy','E-GOLD','{"epochs":1}');
