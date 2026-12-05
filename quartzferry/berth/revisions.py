"""An append-only publication history with optimistic revision checks."""
import json

from quartzferry.storage.encoding import encode
from quartzferry.values import Rejected


class Revisions:
    def __init__(self, db):
        self.db = db

    def history(self, name):
        with self.db.session() as sql:
            rows = sql.execute('SELECT * FROM berth_versions WHERE name = ? ORDER BY revision DESC', (name,)).fetchall()
        return [dict(row) for row in rows]

    def names(self):
        with self.db.session() as sql:
            rows = sql.execute('SELECT name, MAX(revision) AS revision FROM berth_versions GROUP BY name ORDER BY name').fetchall()
        return [dict(row) for row in rows]

    def current(self, name):
        with self.db.session() as sql:
            row = latest(sql, name)
        if row is None:
            raise Rejected('该通道尚未启用', 404)
        return dict(row)

    def append(self, name, expected, qualification=None, signature=None, restore=None, guard=None):
        with self.db.session(write=True) as sql:
            if guard is not None:
                guard(sql, name)
            return self.appending(sql, name, expected, qualification, signature, restore)

    def appending(self, sql, name, expected, qualification=None, signature=None, restore=None):
        current = latest(sql, name)
        version = current['revision'] if current else 0
        if expected != version:
            raise Rejected(f'当前通道版本为 {version}，请刷新后重试', 409)
        if restore is not None:
            previous = sql.execute('SELECT qualification FROM berth_versions WHERE name = ? AND revision = ?', (name, restore)).fetchone()
            if previous is None or restore >= version:
                raise Rejected('只能恢复同一通道早于当前的版本')
            qualification = previous['qualification']
        elif current is None:
            sql.execute('INSERT INTO berths VALUES (?, ?)', (name, encode(signature)))
        else:
            saved = sql.execute('SELECT signature FROM berths WHERE name = ?', (name,)).fetchone()
            if signature != json.loads(saved['signature']):
                raise Rejected('输入宽度或有序分类名与通道契约不兼容')
        sql.execute('INSERT INTO berth_versions VALUES (?, ?, ?, ?)', (name, version + 1, qualification, restore))
        return {'name': name, 'revision': version + 1, 'qualification': qualification, 'restored_from': restore}


def latest(sql, name):
    return sql.execute('SELECT * FROM berth_versions WHERE name = ? ORDER BY revision DESC LIMIT 1', (name,)).fetchone()
