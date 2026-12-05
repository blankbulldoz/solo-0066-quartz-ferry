"""Fit activation ranges from floating tensor observations."""
from math import ceil

from quartzferry.corpus.isolation import check_role
from quartzferry.graph.floating import walk
from quartzferry.precision.units import scale
from quartzferry.values import integer


def fit(graph, corpus, percentile):
    check_role(graph, corpus, 'fit')
    percentile = integer(percentile, '分位百分数', 1, 100)
    observations = {key: [] for key in ('in', *(node['key'] for node in graph['nodes']))}
    for row in corpus['rows']:
        for name, tensor in walk(graph, row['features']).items():
            observations[name].extend(map(abs, tensor))
    ranges = {}
    for name, values in observations.items():
        ordered = sorted(values)
        rank = ceil(len(ordered) * percentile / 100)
        edge = ordered[rank - 1]
        ranges[name] = {'range': edge, 'scale': scale(edge), 'observations': len(ordered),
                        'max': ordered[-1], 'rank': rank}
    return ranges
