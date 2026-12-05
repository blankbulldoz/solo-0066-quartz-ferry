"""Typed immutable artifacts used for all cross-workflow handoffs."""
import json

from quartzferry.storage.encoding import encode, identity
from quartzferry.values import Rejected


KINDS = ('graph', 'corpus', 'fit', 'plan', 'study', 'qualification',
         'target_release', 'target_study', 'target_qualification')


class Objects:
    def __init__(self, database):
        self.database = database

    def put(self, kind, body):
        record_id = identity(kind, body)
        with self.database.session(write=True) as sql:
            sql.execute('INSERT OR IGNORE INTO objects VALUES (?, ?, ?)', (record_id, kind, encode(body)))
        return {'id': record_id, **body}

    def get(self, kind, record_id):
        if not isinstance(record_id, str) or len(record_id) != len(kind) + 65:
            raise Rejected(f'{kind} 缺少有效内容身份', 404)
        with self.database.session() as sql:
            row = sql.execute('SELECT body FROM objects WHERE id = ? AND kind = ?', (record_id, kind)).fetchone()
        if row is None:
            raise Rejected(f'未找到 {kind} 对象', 404)
        return json.loads(row['body'])

    def shelf(self, kind):
        with self.database.session() as sql:
            rows = sql.execute('SELECT id, body FROM objects WHERE kind = ? ORDER BY rowid DESC LIMIT 80', (kind,)).fetchall()
        return [{'id': row['id'], **describe(kind, json.loads(row['body']))} for row in rows]


def describe(kind, value):
    fields = {'graph': ('title', 'input_width', 'labels'), 'corpus': ('title', 'role', 'width'),
              'fit': ('graph', 'corpus', 'percentile'), 'plan': ('graph', 'fit', 'abi'),
              'study': ('plan', 'holdout', 'overall'), 'qualification': ('study', 'plan', 'status'),
              'target_release': ('target', 'abi', 'lineage'),
              'target_study': ('target', 'release', 'holdout', 'overall'),
              'target_qualification': ('target', 'release', 'study', 'status')}
    return {field: value[field] for field in fields[kind]}
