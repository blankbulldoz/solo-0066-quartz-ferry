"""SQLite state layout, shared by readers and atomic publication writers."""
SCHEMA = '''
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS objects (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS objects_kind ON objects(kind);
CREATE TABLE IF NOT EXISTS berths (
  name TEXT PRIMARY KEY, signature TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS berth_versions (
  name TEXT NOT NULL REFERENCES berths(name),
  revision INTEGER NOT NULL,
  qualification TEXT NOT NULL REFERENCES objects(id),
  restored_from INTEGER,
  PRIMARY KEY(name, revision)
);
CREATE TABLE IF NOT EXISTS trial_batches (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL REFERENCES berths(name),
  control_revision INTEGER NOT NULL,
  control_qualification TEXT NOT NULL REFERENCES objects(id),
  candidate_revision INTEGER NOT NULL,
  candidate_qualification TEXT NOT NULL REFERENCES objects(id),
  ratio REAL NOT NULL,
  created_at REAL NOT NULL,
  ends_at REAL NOT NULL,
  state TEXT NOT NULL,
  withdrawn_at REAL,
  recovery_revision INTEGER,
  recovery_qualification TEXT REFERENCES objects(id)
);
CREATE INDEX IF NOT EXISTS trial_batches_name ON trial_batches(name);
CREATE TABLE IF NOT EXISTS trial_exposures (
  batch_id TEXT NOT NULL REFERENCES trial_batches(id),
  request_key TEXT NOT NULL,
  arm TEXT NOT NULL,
  qualification TEXT NOT NULL REFERENCES objects(id),
  plan TEXT NOT NULL REFERENCES objects(id),
  revision INTEGER NOT NULL,
  features_hash TEXT NOT NULL,
  served_at REAL NOT NULL,
  PRIMARY KEY(batch_id, request_key)
);
'''
