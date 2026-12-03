"""Integer arithmetic followed by a single destination requantization."""
from quartzferry.precision.units import encode


def apply(instruction, inputs, input_units, output_unit):
    left = inputs[0]
    kind = instruction['op']
    if kind == 'dense':
        numerators = [sum(a * b for a, b in zip(weights, left)) + bias
                      for weights, bias in zip(instruction['weights'], instruction['biases'])]
        real = [value * unit for value, unit in zip(numerators, instruction['accumulation_units'])]
    elif kind == 'add':
        real = [a * input_units[0] + b * input_units[1] for a, b in zip(left, inputs[1])]
    elif kind == 'relu':
        real = [max(0, a) * input_units[0] for a in left]
    else:
        real = [a * unit for tensor, unit in zip(inputs, input_units) for a in tensor]
    return encode(real, output_unit)
