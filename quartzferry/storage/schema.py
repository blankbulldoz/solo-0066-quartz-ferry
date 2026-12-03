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
'''
