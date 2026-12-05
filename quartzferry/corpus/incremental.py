"""Incremental fit corpus assembled from addressed shards with stable row identities."""
import hashlib
import json

from quartzferry.graph.floating import walk
from quartzferry.precision import snapshot
from quartzferry.storage.encoding import encode
from quartzferry.values import Rejected, integer, key, mapping, sequence, vector


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def normalize_rows(graph, body):
    rows = []
    seen = set()
    for raw in sequence(body.get('rows'), '分片行', 1, 512):
        mapping(raw, '分片行')
        row_id = key(raw.get('id'), '样本 ID')
        if row_id in seen:
            raise Rejected(f'样本 ID 重复：{row_id}')
        seen.add(row_id)
        rows.append({'id': row_id, 'cohort': key(raw.get('cohort'), '群体'),
                     'features': vector(raw.get('features'), graph['input_width'])})
    rows.sort(key=lambda row: row['id'])
    return rows


class IncrementalCorpus:
    """Shard membership, row identity and reference counts; all state lives on disk."""

    def __init__(self, database):
        self.database = database

    def register(self, graph, graph_id, body):
        mapping(body, '分片')
        shard_id = key(body.get('shard'), '分片 ID')
        replace = body.get('replace', False)
        if type(replace) is not bool:
            raise Rejected('replace 须为布尔值')
        rows = normalize_rows(graph, body)
        content = digest(rows)
        with self.database.session(write=True) as sql:
            existing = sql.execute(
                'SELECT digest FROM incremental_shards WHERE graph = ? AND shard = ?',
                (graph_id, shard_id)).fetchone()
            if existing is not None and existing['digest'] == content:
                return self._result(graph_id, shard_id, len(rows), idempotent=True)
            if existing is not None and not replace:
                raise Rejected('分片已存在且内容不同，需显式替换')
            old_rows = {row['row_id'] for row in sql.execute(
                'SELECT row_id FROM incremental_shard_rows WHERE graph = ? AND shard = ?',
                (graph_id, shard_id))}
            new_ids = {row['id'] for row in rows}
            conflicts = [row['id'] for row in rows if row['id'] not in old_rows
                         and self._conflicting(sql, graph_id, row)]
            if conflicts and not replace:
                raise Rejected(f'行内容冲突，需显式替换：{", ".join(sorted(conflicts)[:6])}')
            for row_id in old_rows - new_ids:
                self._unreference(sql, graph_id, shard_id, row_id)
            walked = reused = replaced = 0
            for row in rows:
                outcome = self._reference(sql, graph, graph_id, shard_id, row, row['id'] in old_rows)
                walked += outcome == 'walked'
                reused += outcome == 'reused'
                replaced += outcome == 'replaced'
            sql.execute(
                'INSERT OR REPLACE INTO incremental_shards (graph, shard, digest, body) VALUES (?, ?, ?, ?)',
                (graph_id, shard_id, content, encode(rows)))
            return self._result(graph_id, shard_id, len(rows), idempotent=False,
                                walked=walked, reused=reused, replaced=replaced)

    def withdraw(self, graph_id, shard_id):
        shard_id = key(shard_id, '分片 ID')
        with self.database.session(write=True) as sql:
            existing = sql.execute(
                'SELECT 1 FROM incremental_shards WHERE graph = ? AND shard = ?',
                (graph_id, shard_id)).fetchone()
            if existing is None:
                raise Rejected('未找到分片', 404)
            row_ids = [row['row_id'] for row in sql.execute(
                'SELECT row_id FROM incremental_shard_rows WHERE graph = ? AND shard = ?',
                (graph_id, shard_id))]
            dropped = sum(self._unreference(sql, graph_id, shard_id, row_id) for row_id in row_ids)
            sql.execute('DELETE FROM incremental_shards WHERE graph = ? AND shard = ?', (graph_id, shard_id))
            return {'graph': graph_id, 'shard': shard_id, 'rows': len(row_ids),
                    'kept': len(row_ids) - dropped, 'dropped': dropped}

    def shards(self, graph_id):
        with self.database.session() as sql:
            rows = sql.execute(
                'SELECT shard, digest, body FROM incremental_shards WHERE graph = ? ORDER BY shard',
                (graph_id,)).fetchall()
        return [{'shard': row['shard'], 'digest': row['digest'], 'rows': len(json.loads(row['body']))}
                for row in rows]

    def snapshot(self, graph, graph_id, percentile):
        percentile = integer(percentile, '分位百分数', 1, 100)
        tensors = ('in', *(node['key'] for node in graph['nodes']))
        with self.database.session() as sql:
            stored = sql.execute(
                'SELECT body FROM incremental_rows WHERE graph = ? ORDER BY row_id', (graph_id,)).fetchall()
            if not stored:
                raise Rejected('没有有效分片，无法生成快照')
            rows = [json.loads(row['body']) for row in stored]
            fitted = snapshot.ranges(sql, graph_id, tensors, percentile)
            shard_ids = [row['shard'] for row in sql.execute(
                'SELECT shard FROM incremental_shards WHERE graph = ? ORDER BY shard', (graph_id,))]
        return {'percentile': percentile, 'rows': rows, 'ranges': fitted, 'shards': shard_ids}

    def _reference(self, sql, graph, graph_id, shard_id, row, already_linked):
        row_digest = digest(row)
        stored = self._stored(sql, graph_id, row['id'])
        if stored is None:
            tensors = walk(graph, row['features'])
            sql.execute(
                'INSERT INTO incremental_rows (graph, row_id, digest, body) VALUES (?, ?, ?, ?)',
                (graph_id, row['id'], row_digest, encode(row)))
            snapshot.observe(sql, graph_id, row['id'], tensors)
            self._link(sql, graph_id, shard_id, row['id'])
            return 'walked'
        if stored['digest'] == row_digest:
            if not already_linked:
                self._link(sql, graph_id, shard_id, row['id'])
            return 'reused'
        sql.execute(
            'UPDATE incremental_rows SET digest = ?, body = ? WHERE graph = ? AND row_id = ?',
            (row_digest, encode(row), graph_id, row['id']))
        if json.loads(stored['body'])['features'] != row['features']:
            snapshot.forget(sql, graph_id, row['id'])
            snapshot.observe(sql, graph_id, row['id'], walk(graph, row['features']))
        if not already_linked:
            self._link(sql, graph_id, shard_id, row['id'])
        return 'replaced'

    def _unreference(self, sql, graph_id, shard_id, row_id):
        sql.execute(
            'DELETE FROM incremental_shard_rows WHERE graph = ? AND shard = ? AND row_id = ?',
            (graph_id, shard_id, row_id))
        refs = sql.execute(
            'SELECT COUNT(*) AS n FROM incremental_shard_rows WHERE graph = ? AND row_id = ?',
            (graph_id, row_id)).fetchone()['n']
        if refs:
            return 0
        sql.execute('DELETE FROM incremental_rows WHERE graph = ? AND row_id = ?', (graph_id, row_id))
        snapshot.forget(sql, graph_id, row_id)
        return 1

    @staticmethod
    def _link(sql, graph_id, shard_id, row_id):
        sql.execute(
            'INSERT INTO incremental_shard_rows (graph, shard, row_id) VALUES (?, ?, ?)',
            (graph_id, shard_id, row_id))

    @staticmethod
    def _stored(sql, graph_id, row_id):
        return sql.execute(
            'SELECT digest, body FROM incremental_rows WHERE graph = ? AND row_id = ?',
            (graph_id, row_id)).fetchone()

    def _conflicting(self, sql, graph_id, row):
        stored = self._stored(sql, graph_id, row['id'])
        return stored is not None and stored['digest'] != digest(row)

    @staticmethod
    def _result(graph_id, shard_id, count, idempotent, walked=0, reused=0, replaced=0):
        return {'graph': graph_id, 'shard': shard_id, 'rows': count, 'idempotent': idempotent,
                'walked': walked, 'reused': reused, 'replaced': replaced}
