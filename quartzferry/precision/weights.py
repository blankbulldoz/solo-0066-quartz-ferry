"""Lower Dense matrices to per-output-axis INT8 weights and INT32 biases."""
from quartzferry.precision.units import LIMIT, encode, rounded, scale
from quartzferry.values import Rejected


MAX_ACCUMULATOR = 2**31 - 1


def lower(node, input_unit):
    weights, accumulation_units, biases = [], [], []
    for row, bias in zip(node['weights'], node['bias']):
        weight_unit = scale(max(map(abs, row)))
        encoded, _ = encode(row, weight_unit)
        accumulator_unit = input_unit * weight_unit
        # Extremely small positive scales can underflow when multiplied.
        if accumulator_unit < 1e-200:
            raise Rejected(f'{node["key"]} 的累加尺度低于支持范围')
        offset = rounded(bias / accumulator_unit)
        if abs(offset) + LIMIT * sum(map(abs, encoded)) > MAX_ACCUMULATOR:
            raise Rejected(f'{node["key"]} 的整型累加可能溢出 INT32')
        weights.append(encoded)
        accumulation_units.append(accumulator_unit)
        biases.append(offset)
    return {'weights': weights, 'accumulation_units': accumulation_units, 'biases': biases}
