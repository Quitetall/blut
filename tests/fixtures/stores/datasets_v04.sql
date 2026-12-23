PRAGMA user_version=0;
CREATE TABLE datasets (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    kind         TEXT NOT NULL,
    source_path  TEXT NOT NULL,
    sha256       TEXT NOT NULL,
    n_examples   INTEGER NOT NULL,
    n_tokens     INTEGER,
    created_at   INTEGER NOT NULL,
    metadata     TEXT
);
CREATE INDEX idx_datasets_created_at ON datasets(created_at);
CREATE INDEX idx_datasets_name ON datasets(name);
CREATE INDEX idx_datasets_sha256 ON datasets(sha256);
INSERT INTO "datasets" VALUES('d-open','tinyclf-train','jsonl','/srv/open/tinyclf.jsonl','aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',10,NULL,1796949228,'{"sources":[{"id":"tinyclf","licence":"MIT"}]}');
INSERT INTO "datasets" VALUES('d-ward','ward7','edf','/srv/clinical/ward7.edf','bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',3,NULL,1796949229,'{"clinical":true}');
