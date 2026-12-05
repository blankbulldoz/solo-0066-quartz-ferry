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
CREATE TABLE IF NOT EXISTS incremental_shards (
  graph TEXT NOT NULL,
  shard TEXT NOT NULL,
  digest TEXT NOT NULL,
  body TEXT NOT NULL,
  PRIMARY KEY(graph, shard)
);
CREATE TABLE IF NOT EXISTS incremental_rows (
  graph TEXT NOT NULL,
  row_id TEXT NOT NULL,
  digest TEXT NOT NULL,
  body TEXT NOT NULL,
  PRIMARY KEY(graph, row_id)
);
CREATE TABLE IF NOT EXISTS incremental_shard_rows (
  graph TEXT NOT NULL,
  shard TEXT NOT NULL,
  row_id TEXT NOT NULL,
  PRIMARY KEY(graph, shard, row_id)
);
CREATE INDEX IF NOT EXISTS incremental_shard_rows_row
  ON incremental_shard_rows(graph, row_id);
CREATE TABLE IF NOT EXISTS incremental_observations (
  graph TEXT NOT NULL,
  row_id TEXT NOT NULL,
  tensor TEXT NOT NULL,
  value REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS incremental_observations_rank
  ON incremental_observations(graph, tensor, value);
CREATE INDEX IF NOT EXISTS incremental_observations_row
  ON incremental_observations(graph, row_id);
'''
