"""Execute a deterministic target release artifact with pure integer operators.

The runtime is the reference model of the no-float-fallback edge runners:
Dense accumulation is INT32-bounded Python integer arithmetic, every
requantization uses the target's declared rounding on exact rational scale
ratios, and clipping is counted per tensor exactly like the probe contract.
"""
from fractions import Fraction

from quartzferry.graph.floating import winner
from quartzferry.targets.rounding import (
    clamp_int8,
    as_fraction,
    encode_features,
    round_ratio,
)
from quartzferry.values import vector

RUNTIME_ID = 'quartzferry.targets.runtime:run_release/v1'
RELEASE_ABI = 'qf-target-release-v1'


def _requant(codes, from_scale, to_scale, mode):
    """Round integer codes from one scale unit to another and clip to INT8."""
    source = as_fraction(from_scale)
    destination = as_fraction(to_scale)
    converted = [round_ratio(Fraction(code) * source / destination, mode) for code in codes]
    return clamp_int8(converted)



def _evidence(codes, clipped, scale):
    return {'integers': codes, 'values': [code * scale for code in codes],
            'clipped': clipped, 'scale': scale}


def run_release(release, features):
    """Run one raw feature vector through a stored release artifact.

    Returns ``{'trace': {key: tensor_evidence}, 'output_key', 'logits',
    'class_index', 'clipped_total', 'accumulators'}``.
    """
    if release.get('abi') != RELEASE_ABI:
        raise ValueError(f'发布件 ABI 不受支持：{release.get("abi")}')
    target = release['target']
    mode = release['rounding']
    width = release['contract']['input_width']
    raw = vector(features, width, '输入向量')

    codes, input_clipped = encode_features(raw, release['scales']['in'], mode)
    trace = {'in': _evidence(codes, input_clipped, release['scales']['in'])}
    accumulators = {}
    clipped_total = input_clipped

    for step in release['instructions']:
        op = step['op']
        names = step['inputs']
        inputs = [trace[name]['integers'] for name in names]
        if op == 'dense':
            left = inputs[0]
            rows = []
            acc_values = []
            for j, weights in enumerate(step['weights']):
                acc = step['bias'][j] + sum(w * x for w, x in zip(weights, left))
                acc_values.append(acc)
                if target == 'jingdu-a':
                    ratio_unit = as_fraction(step['acc_scales'][j])
                else:
                    ratio_unit = as_fraction(step['input_scale']) * as_fraction(step['weight_scale'])
                q = round_ratio(Fraction(acc) * ratio_unit / as_fraction(step['output_scale']), mode)
                rows.append(q)
            codes, clipped = clamp_int8(rows)
            accumulators[step['key']] = acc_values
        elif op == 'relu':
            positive = [max(0, value) for value in inputs[0]]
            codes, clipped = _requant(positive, step['in_scales'][0], step['output_scale'], mode)
        elif op == 'add':
            left, right = inputs
            if step.get('rule') == 'split_round_then_add_clip':
                # Target B: round each side to the output scale first, then add and clip.
                left_q = [round_ratio(Fraction(a) * as_fraction(step['in_scales'][0])
                                      / as_fraction(step['output_scale']), mode) for a in left]
                right_q = [round_ratio(Fraction(b) * as_fraction(step['in_scales'][1])
                                       / as_fraction(step['output_scale']), mode) for b in right]
                summed = [a + b for a, b in zip(left_q, right_q)]
                codes, clipped = clamp_int8(summed)
            else:
                # Target A / canonical junction: align both sides, sum, round once.
                aligned = [Fraction(a) * as_fraction(step['in_scales'][0])
                           + Fraction(b) * as_fraction(step['in_scales'][1])
                           for a, b in zip(left, right)]
                codes, clipped = clamp_int8(
                    [round_ratio(value / as_fraction(step['output_scale']), mode) for value in aligned])
        elif op == 'concat':
            converted = []
            for tensor, scale in zip(inputs, step['in_scales']):
                converted.extend(
                    round_ratio(Fraction(a) * as_fraction(scale)
                                / as_fraction(step['output_scale']), mode) for a in tensor)
            codes, clipped = clamp_int8(converted)
        elif op == 'requant':
            codes, clipped = _requant(inputs[0], step['from_scale'], step['to_scale'], mode)
        else:
            raise ValueError(f'发布件包含不支持的算子：{op}')
        trace[step['key']] = _evidence(codes, clipped, step['output_scale'])
        clipped_total += clipped

    output_key = release['contract']['output']
    output = trace[output_key]
    logits = output['values']
    return {'trace': trace, 'output_key': output_key, 'logits': logits,
            'class_index': winner(logits), 'clipped_total': clipped_total,
            'clipped_by_tensor': {key: item['clipped'] for key, item in trace.items()},
            'accumulators': accumulators, 'executor': RUNTIME_ID}


def run_artifact_file(path, features):
    """Load a release JSON file and execute it (CLI / standalone entry)."""
    import json
    from pathlib import Path
    release = json.loads(Path(path).read_text(encoding='utf-8'))
    return run_release(release, features), release
