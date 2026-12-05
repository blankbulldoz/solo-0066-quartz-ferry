"""Execute a hybrid plan where each operator natively runs FP32 or INT8.

Buffers keep the numeric values of the representation an operator actually produced.
Converted copies are built lazily and cached per (tensor, target representation),
matching the single-charge rule in the structural layout bill.
"""
from math import fsum

from quartzferry.graph.floating import MAX_ACTIVATION
from quartzferry.precision.kernel import apply as integer_apply
from quartzferry.precision.units import encode
from quartzferry.precision.weights import lower
from quartzferry.values import Rejected, vector


def compile_mixed(graph, chosen, scales):
    """Pre-lower Dense weights for the operators assigned to INT8."""
    instructions = []
    for node in graph['nodes']:
        instruction = {name: node[name] for name in ('key', 'op', 'inputs', 'width')}
        instruction['representation'] = chosen[node['key']]
        if node['op'] == 'dense' and chosen[node['key']] == 'int8':
            instruction.update(lower(node, scales[node['inputs'][0]]))
        instructions.append(instruction)
    return instructions


def _float_node(node, inputs):
    kind = node['op']
    left = inputs[0]
    if kind == 'dense':
        return [fsum(a * b for a, b in zip(weights, left)) + bias
                for weights, bias in zip(node['weights'], node['bias'])]
    if kind == 'relu':
        return [max(0.0, value) for value in left]
    if kind == 'add':
        return [a + b for a, b in zip(left, inputs[1])]
    return [value for source in inputs for value in source]


def run(graph, instructions, scales, features):
    """Walk one row and return native buffers, cached conversions and clip evidence."""
    features = vector(features, graph['input_width'])
    native = {'in': {'representation': 'fp32', 'values': features, 'clipped': 0, 'scale': None}}
    cache = {}
    conversions = []

    def converted(name, target):
        source = native[name]
        if source['representation'] == target:
            return source['values'], source['scale']
        key = (name, target)
        if key in cache:
            return cache[key]
        unit = scales[name]
        if target == 'int8':
            values, clipped = encode(source['values'], unit)
            scale = unit
        else:
            # INT8 native tensor dequantized once into a shared FP32 copy.
            values = [item * source['scale'] for item in source['values']]
            clipped, scale = 0, None
        cache[key] = (values, scale)
        conversions.append({'key': name, 'from': source['representation'], 'to': target,
                            'clipped': clipped, 'scale': unit if target == 'int8' else None})
        return values, scale

    for node, instruction in zip(graph['nodes'], instructions):
        names = instruction['inputs']
        if instruction['representation'] == 'int8':
            integer_inputs, input_units = [], []
            for name in names:
                values, unit = converted(name, 'int8')
                integer_inputs.append(values)
                input_units.append(unit)
            out, clipped = integer_apply(instruction, integer_inputs, input_units,
                                         scales[instruction['key']])
            native[instruction['key']] = {'representation': 'int8', 'values': out,
                                          'clipped': clipped, 'scale': scales[instruction['key']]}
        else:
            float_inputs = []
            for name in names:
                values, _ = converted(name, 'fp32')
                float_inputs.append(values)
            result = _float_node(node, float_inputs)
            if any(abs(value) > MAX_ACTIVATION for value in result):
                raise Rejected(f'{node["key"]} 超过可验收数值范围')
            native[instruction['key']] = {'representation': 'fp32', 'values': result,
                                          'clipped': 0, 'scale': None}
    return {'native': native, 'conversions': conversions}


def output_view(trace, key):
    """Dequantized float view of the output tensor for comparison with the reference."""
    buffer = trace['native'][key]
    if buffer['representation'] == 'int8':
        return [item * buffer['scale'] for item in buffer['values']]
    return list(buffer['values'])


def clipped_counts(trace):
    counts = {name: buffer['clipped'] for name, buffer in trace['native'].items()}
    for item in trace['conversions']:
        counts[item['key']] = counts.get(item['key'], 0) + item['clipped']
    return counts
