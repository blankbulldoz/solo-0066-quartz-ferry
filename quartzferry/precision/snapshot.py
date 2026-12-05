"""Disk-resident tensor observations and nearest-rank range queries."""
from math import ceil

from quartzferry.precision.units import scale


def observe(sql, graph_id, row_id, tensors):
    sql.executemany(
        'INSERT INTO incremental_observations (graph, row_id, tensor, value) VALUES (?, ?, ?, ?)',
        [(graph_id, row_id, name, float(abs(value))) for name, tensor in tensors.items() for value in tensor])


def forget(sql, graph_id, row_id):
    sql.execute('DELETE FROM incremental_observations WHERE graph = ? AND row_id = ?', (graph_id, row_id))


def ranges(sql, graph_id, tensors, percentile):
    fitted = {}
    for name in tensors:
        row = sql.execute(
            'SELECT COUNT(*) AS n, MAX(value) AS peak FROM incremental_observations'
            ' WHERE graph = ? AND tensor = ?', (graph_id, name)).fetchone()
        count = row['n']
        rank = ceil(count * percentile / 100)
        edge = sql.execute(
            'SELECT value FROM incremental_observations WHERE graph = ? AND tensor = ?'
            ' ORDER BY value LIMIT 1 OFFSET ?', (graph_id, name, rank - 1)).fetchone()['value']
        edge = float(edge)
        fitted[name] = {'range': edge, 'scale': scale(edge), 'observations': count,
                        'max': float(row['peak']), 'rank': rank}
    return fitted
