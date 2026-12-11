PRAGMA user_version=0;
CREATE TABLE model_pointer_history (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant       TEXT NOT NULL,
    name         TEXT NOT NULL,
    alias        TEXT NOT NULL,
    model_hash   TEXT NOT NULL,
    moved_at     INTEGER NOT NULL,
    kind         TEXT NOT NULL DEFAULT 'promote'
);
CREATE TABLE model_pointers (
    tenant       TEXT NOT NULL,
    name         TEXT NOT NULL,
    alias        TEXT NOT NULL,
    model_hash   TEXT NOT NULL,
    updated_at   INTEGER NOT NULL,
    PRIMARY KEY (tenant, name, alias)
);
CREATE TABLE models (
    model_hash   TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    tenant       TEXT NOT NULL,
    source       TEXT,
    created_at   INTEGER NOT NULL
);
CREATE INDEX idx_model_history_ptr
    ON model_pointer_history(tenant, name, alias, seq);
CREATE INDEX idx_models_name ON models(name, tenant);
INSERT INTO "model_pointer_history" VALUES(1,'default','gold-model','candidate','1111111111111111111111111111111111111111111111111111111111111111',1796949228,'promote');
INSERT INTO "model_pointer_history" VALUES(2,'default','gold-model','candidate','2222222222222222222222222222222222222222222222222222222222222222',1796949228,'promote');
INSERT INTO "model_pointer_history" VALUES(3,'default','gold-model','candidate','1111111111111111111111111111111111111111111111111111111111111111',1796949228,'rollback');
INSERT INTO "model_pointers" VALUES('default','gold-model','candidate','1111111111111111111111111111111111111111111111111111111111111111',1796949228);
INSERT INTO "models" VALUES('1111111111111111111111111111111111111111111111111111111111111111','gold-model','default','gold one',1796949228);
INSERT INTO "models" VALUES('2222222222222222222222222222222222222222222222222222222222222222','gold-model','default','gold two',1796949228);
