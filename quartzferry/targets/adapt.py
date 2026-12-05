"""Adapt one canonical INT8 plan to a certified edge-runner target.

Target A reuses the plan's per-output-channel Dense lowering (half-away
unified Add rounding). Target B re-lowers every Dense to a single
per-layer weight scale, re-quantizes biases into signed INT16 with
half-to-even rounding, proves INT32 accumulation and emits the two-sided
Add rule. B may receive explicit scale re-selection or an inserted input
requant boundary; hard constraint violations are returned as structured
blockers instead of producing an unrunnable artifact.
"""
import math

from quartzferry.precision.units import scale as fit_scale
from quartzferry.targets.rounding import (
    INT16_MAX,
    INT16_MIN,
    INT32_MAX,
    ROUND_EVEN,
    clamp_int8,
    as_fraction,
    round_ratio,
)
from quartzferry.targets.runtime import RELEASE_ABI
from quartzferry.targets.specs import TARGET_B, get_spec
from quartzferry.values import Rejected, key

ADAPT_ABI = RELEASE_ABI


def _positive_scale(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0 or value > 1e9:
        raise Rejected(f'{field} 必须是 (0, 1e9] 内的有限尺度')
    return float(value)


def parse_options(options, spec):
    options = options or {}
    if not isinstance(options, dict):
        raise Rejected('目标适配选项必须为对象')
    weight_scales = options.get('weight_scales', {}) or {}
    input_overrides = options.get('input_scale_overrides', {}) or {}
    if not isinstance(weight_scales, dict) or not isinstance(input_overrides, dict):
        raise Rejected('尺度覆盖必须是按算子名映射的对象')
    weight_scales = {key(name, '权重尺度算子'): _positive_scale(value, f'权重尺度/{name}')
                     for name, value in weight_scales.items()}
    input_overrides = {key(name, '输入尺度边界算子'): _positive_scale(value, f'输入尺度覆盖/{name}')
                       for name, value in input_overrides.items()}
    unknown = set(weight_scales) | set(input_overrides)
    if unknown and spec.weight_scale == 'per_output_channel':
        raise Rejected(f'目标 {spec.id} 已支持逐通道尺度，不接受整层尺度改写：{sorted(unknown)}')
    return {'weight_scales': weight_scales, 'input_scale_overrides': input_overrides}


def _layer_weight_scale(node):
    peak = max(abs(value) for row in node['weights'] for value in row)
    return fit_scale(peak)


def _int32_proof(bias_codes, weight_rows):
    """Worst-case |accumulator| given INT8 inputs and the stored weights/bias."""
    bound = 0
    for bias, weights in zip(bias_codes, weight_rows):
        bound = max(bound, abs(bias) + 127 * sum(abs(w) for w in weights))
    return {'bound': bound, 'limit': INT32_MAX, 'ok': bound <= INT32_MAX}


def _lower_a(graph, plan, spec):
    scales = plan['scales']
    steps, checks = [], []
    for instruction in plan['instructions']:
        step = {name: instruction[name] for name in ('key', 'op', 'inputs', 'width')}
        step['rounding'] = spec.requant_rounding
        step['output_scale'] = scales[instruction['key']]
        if instruction['op'] == 'dense':
            input_scale = scales[instruction['inputs'][0]]
            step['weight_scale_mode'] = 'per_output_channel'
            step['input_scale'] = input_scale
            step['weight_scales'] = [unit / input_scale for unit in instruction['accumulation_units']]
            step['acc_scales'] = list(instruction['accumulation_units'])
            step['weights'] = [list(row) for row in instruction['weights']]
            step['bias'] = list(instruction['biases'])
            proof = _int32_proof(step['bias'], step['weights'])
            checks.append({'name': f'{instruction["key"]}:int32_accumulator', **proof})
            if not proof['ok']:
                raise Rejected(f'{instruction["key"]} 的整型累加可能溢出 INT32')
        elif instruction['op'] == 'add':
            step['rule'] = spec.add_rule
            step['in_scales'] = [scales[name] for name in instruction['inputs']]
        elif instruction['op'] in ('relu', 'concat'):
            step['in_scales'] = [scales[name] for name in instruction['inputs']]
        steps.append(step)
    return steps, checks


def _lower_b_dense(node, plan, options, spec, blockers, warnings, checks):
    scales = plan['scales']
    key_name = node['key']
    input_ref = node['inputs'][0]
    base_input_scale = scales[input_ref]
    override = options['input_scale_overrides'].get(key_name)
    input_scale = override if override is not None else base_input_scale

    boundary_steps = []
    effective_input = input_ref
    if override is not None and override != base_input_scale:
        boundary_key = f'{key_name}__input_requant'
        boundary_steps.append({
            'key': boundary_key, 'op': 'requant', 'inputs': [input_ref],
            'from_scale': base_input_scale, 'to_scale': override,
            'output_scale': override, 'rounding': ROUND_EVEN,
            'boundary_rewrite': 'insert_input_requant',
        })
        effective_input = boundary_key

    layer_scale = options['weight_scales'].get(key_name) or _layer_weight_scale(node)
    mode = ROUND_EVEN
    sx = as_fraction(input_scale)
    sw = as_fraction(layer_scale)

    weight_rows, weight_raw_max, weight_clips = [], 0, 0
    for row in node['weights']:
        encoded = []
        for value in row:
            code = round_ratio(as_fraction(value) / sw, mode)
            weight_raw_max = max(weight_raw_max, abs(code))
            encoded.append(code)
        clipped_row, clips = clamp_int8(encoded)
        weight_clips += clips
        weight_rows.append(clipped_row)

    bias_codes = []
    for channel, bias_value in enumerate(node['bias']):
        code = round_ratio(as_fraction(bias_value) / (sx * sw), mode)
        bias_codes.append(code)
        if code < spec.bias_min or code > spec.bias_max:
            blockers.append({
                'code': 'bias_int16_range',
                'severity': 'hard_operator_constraint',
                'target': TARGET_B,
                'node': key_name,
                'channel': channel,
                'field': 'bias',
                'message': (f'B 目标 Dense {key_name} 第 {channel} 个偏置按整层尺度量化为 {code}，'
                            f'超出有符号 16 位范围 [{spec.bias_min}, {spec.bias_max}]'),
                'details': {'bias_float': bias_value, 'bias_int': code,
                            'bias_limit': spec.bias_max if code > spec.bias_max else spec.bias_min,
                            'input_scale': input_scale, 'weight_scale': layer_scale,
                            'accumulator_unit': float(input_scale * layer_scale)},
                'remediation': '为该层重新选择更大的整层权重尺度（options.weight_scales），'
                               '或改写 Dense 输入边界（options.input_scale_overrides）后重新适配',
            })

    proof = _int32_proof(bias_codes, weight_rows)
    checks.append({'name': f'{key_name}:int32_accumulator', **proof})
    if not proof['ok']:
        blockers.append({
            'code': 'int32_overflow', 'severity': 'hard_operator_constraint',
            'target': TARGET_B, 'node': key_name,
            'message': f'{key_name} 的 INT32 累加上界 {proof["bound"]} 超过 {proof["limit"]}',
            'details': proof, 'remediation': '减小宽度或尺度后重新编译计划',
        })
    if weight_clips:
        warnings.append({'code': 'weight_int8_clipping', 'node': key_name, 'clipped_values': weight_clips,
                         'raw_encoded_peak': weight_raw_max,
                         'message': f'{key_name} 权重量化有 {weight_clips} 个值被裁剪到 INT8'})

    step = {'key': key_name, 'op': 'dense', 'inputs': [effective_input], 'width': node['width'],
            'weight_scale_mode': 'per_layer', 'input_scale': input_scale,
            'weight_scale': layer_scale, 'weights': weight_rows, 'bias': bias_codes,
            'output_scale': scales[key_name], 'rounding': mode,
            'bias_storage': spec.bias_storage}
    if override is not None:
        step['input_boundary_rewrite'] = {'from_scale': base_input_scale, 'to_scale': override}
    return boundary_steps, step


def _lower_b(graph, plan, spec, options):
    nodes_by_key = {node['key']: node for node in graph['nodes']}
    scales = plan['scales']
    steps, blockers, warnings, checks = [], [], [], []
    for instruction in plan['instructions']:
        kind = instruction['op']
        if kind == 'dense':
            boundary, step = _lower_b_dense(nodes_by_key[instruction['key']], plan, options,
                                            spec, blockers, warnings, checks)
            steps.extend(boundary)
            steps.append(step)
        else:
            step = {name: instruction[name] for name in ('key', 'op', 'inputs', 'width')}
            step['rounding'] = spec.requant_rounding
            step['output_scale'] = scales[instruction['key']]
            step['in_scales'] = [scales[name] for name in instruction['inputs']]
            if kind == 'add':
                step['rule'] = spec.add_rule
            steps.append(step)
    return steps, blockers, warnings, checks


def suggest_b_remediation(graph, plan):
    """Suggest scale rewrites that bring every B bias inside signed INT16.

    Returns two alternative levers per offending Dense: a larger per-layer
    weight scale (``weight_scales``) or a coarser input boundary scale with an
    inserted requant (``input_scale_overrides``). Suggestions use 2x headroom
    over the exact rounding boundary for stability under half-to-even ties;
    the caller still has to prove release quality on the fixed holdout.
    """
    scales = plan['scales']
    weight_scales, input_overrides = {}, {}
    for node in graph['nodes']:
        if node['op'] != 'dense':
            continue
        sx = scales[node['inputs'][0]]
        peak_bias = max(abs(value) for value in node['bias'])
        if peak_bias == 0:
            continue
        default_layer = _layer_weight_scale(node)
        # Smallest layer weight scale with bias codes around <= INT16_MAX/2.
        needed_weight = peak_bias / (sx * (INT16_MAX / 2))
        if needed_weight > default_layer:
            weight_scales[node['key']] = float(needed_weight)
        # Alternatively coarsen the Dense input boundary at the default layer scale.
        needed_input = peak_bias / (default_layer * (INT16_MAX / 2))
        if needed_input > sx:
            input_overrides[node['key']] = float(needed_input)
    return {'weight_scales': weight_scales, 'input_scale_overrides': input_overrides,
            'note': '建议尺度以偏置 INT16 容纳为目标，可能显著降低分辨率，须经留出资格核验'}


def adapt_target(graph, plan, target_id, options=None, lineage=None):
    """Build a target release artifact or a structured constraint-block report."""
    spec = get_spec(target_id)
    opts = parse_options(options, spec)
    lineage = lineage or {}

    if spec.weight_scale == 'per_output_channel':
        if opts['weight_scales'] or opts['input_scale_overrides']:
            raise Rejected('目标 A 原生支持逐输出通道尺度，无需尺度改写选项')
        steps, checks = _lower_a(graph, plan, spec)
        report = {'target': target_id, 'outcome': 'release',
                  'scale_policy': 'per_output_channel', 'rounding': spec.requant_rounding,
                  'add_rule': spec.add_rule, 'checks': checks, 'warnings': []}
    else:
        steps, blockers, warnings, checks = _lower_b(graph, plan, spec, opts)
        report = {'target': target_id, 'outcome': 'blocked' if blockers else 'release',
                  'scale_policy': 'per_layer', 'rounding': spec.requant_rounding,
                  'add_rule': spec.add_rule,
                  'options_applied': opts, 'checks': checks, 'warnings': warnings,
                  'blockers': blockers}
        if blockers:
            return {'outcome': 'blocked', 'target': target_id, 'report': report,
                    'blockers': blockers}

    artifact = {
        'abi': ADAPT_ABI,
        'target': target_id,
        'target_name': spec.name,
        'runner': spec.runner,
        'rounding': spec.requant_rounding,
        'add_rule': spec.add_rule,
        'weight_scale_policy': spec.weight_scale,
        'bias_storage': spec.bias_storage,
        'accumulator_bits': spec.accumulator_bits,
        'lineage': {'graph': lineage.get('graph'), 'fit': lineage.get('fit'),
                    'plan': lineage.get('plan')},
        'contract': {'input_width': graph['input_width'], 'output': graph['output'],
                     'labels': list(graph['labels'])},
        'scales': dict(plan['scales']),
        'instructions': steps,
        'adaptation': {k: v for k, v in report.items() if k in
                       ('scale_policy', 'options_applied', 'checks', 'warnings')},
        'executor': 'quartzferry.targets.runtime:run_release/v1',
    }
    return {'outcome': 'release', 'target': target_id, 'release': artifact, 'report': report}
