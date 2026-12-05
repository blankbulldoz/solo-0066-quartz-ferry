"""Re-open one target-study sample with ordered target tensors."""
from quartzferry.graph.floating import walk
from quartzferry.values import Rejected
from quartzferry.targets.study import sample_target


def probe(graph, release, holdout, row_id, release_id=None):
    row = next((row for row in holdout['rows'] if row['id'] == row_id), None)
    if row is None:
        raise Rejected('目标试验中没有该样本', 404)
    evidence, _floats, executed = sample_target(graph, release, row)
    floats = walk(graph, row['features'])
    tensors = []
    for name, item in executed['trace'].items():
        tensors.append({'key': name, 'float': floats.get(name), **item})
    return {'sample': evidence, 'features': row['features'], 'target': release['target'],
            'release': release_id, 'tensors': tensors}
