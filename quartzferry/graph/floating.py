"""Floating interpreter used by fitting and paired verification."""
from math import fsum

from quartzferry.values import Rejected, vector


MAX_ACTIVATION = 1e9


def walk(graph, features):
    tensors = {'in': vector(features, graph['input_width'])}
    for node in graph['nodes']:
        inputs = [tensors[name] for name in node['inputs']]
        left = inputs[0]
        kind = node['op']
        if kind == 'dense':
            result = [fsum(a * b for a, b in zip(weights, left)) + bias
                      for weights, bias in zip(node['weights'], node['bias'])]
        elif kind == 'relu':
            result = [max(0.0, value) for value in left]
        elif kind == 'add':
            result = [a + b for a, b in zip(left, inputs[1])]
        else:
            result = [value for source in inputs for value in source]
        if any(abs(value) > MAX_ACTIVATION for value in result):
            raise Rejected(f'{node["key"]} 超过可验收数值范围')
        tensors[node['key']] = result
    return tensors


def winner(row):
    return max(range(len(row)), key=row.__getitem__)
