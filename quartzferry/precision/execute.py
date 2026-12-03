"""Walk a compiled plan and keep the numeric evidence used by probes."""
from quartzferry.precision.kernel import apply
from quartzferry.precision.plan import ABI
from quartzferry.precision.units import encode
from quartzferry.values import Rejected, vector


def walk(plan, features):
    if plan.get('abi') != ABI:
        raise Rejected('计划 ABI 不受支持')
    scales = plan['scales']
    integers, clipped = encode(vector(features, plan['input_width']), scales['in'])
    trace = {'in': evidence(integers, clipped, scales['in'])}
    for instruction in plan['instructions']:
        names = instruction['inputs']
        unit = scales[instruction['key']]
        out, clipped = apply(instruction, [trace[name]['integers'] for name in names],
                             [scales[name] for name in names], unit)
        trace[instruction['key']] = evidence(out, clipped, unit)
    return trace


def evidence(integers, clipped, unit):
    return {'integers': integers, 'values': [item * unit for item in integers], 'clipped': clipped, 'scale': unit}
