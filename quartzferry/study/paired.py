"""Pair the two execution paths on exactly the same holdout vector."""
from quartzferry.graph import floating
from quartzferry.precision import execute


def sample(graph, plan, row):
    floats = floating.walk(graph, row['features'])
    quantized = execute.walk(plan, row['features'])
    expected = floats[graph['output']]
    observed = quantized[plan['output']]['values']
    expected_class = graph['labels'][floating.winner(expected)]
    observed_class = graph['labels'][floating.winner(observed)]
    evidence = {'id': row['id'], 'cohort': row['cohort'], 'float': expected, 'int8': observed,
                'float_class': expected_class, 'int8_class': observed_class,
                'flipped': expected_class != observed_class,
                'max_abs': max(abs(a - b) for a, b in zip(expected, observed)),
                'clipped': {key: datum['clipped'] for key, datum in quantized.items()}}
    return evidence, floats, quantized
