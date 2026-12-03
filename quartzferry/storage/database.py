"""One connection per operation; writer serialization is process-independent."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from quartzferry.storage.schema import SCHEMA


class Database:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.session() as sql:
            sql.executescript(SCHEMA)

    @contextmanager
    def session(self, write=False):
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute('PRAGMA foreign_keys = ON')
            if write:
                connection.execute('BEGIN IMMEDIATE')
            with connection:
                yield connection
        finally:
            connection.close()
