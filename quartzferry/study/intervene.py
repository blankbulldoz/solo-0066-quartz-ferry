"""Intervene on a pinned plan to localize paired error contributions.

A cut pair names one Add junction and one upstream tensor per junction edge.
The float reference tensor from the same input is requantized into the fixed
plan's own scale, the cut tensor is substituted, and every INT8 instruction that
depends on it is recomputed in topological order. Tensors that do not depend on
either cut keep the baseline execution's integers. Prefix reuse is decided by
dependency, never by a value match, so an unchanged cache cannot hide a change.

Each cut reports the original, left-only, right-only and joint routes to the
final logits and class, their per-tensor effects, the interaction residual, the
naive sum of single-side effects, which downstream consumers changed, and a
verdict separating single-side recovery, joint-only recovery, and cancellation
at the junction.
"""
from quartzferry.graph import floating
from quartzferry.precision.execute import evidence, walk
from quartzferry.precision.kernel import apply
from quartzferry.precision.units import encode
from quartzferry.values import Rejected, key, mapping, sequence

VERDICTS = {
    'left_only': '左侧单独可恢复',
    'right_only': '右侧单独可恢复',
    'either_side': '任一侧单独可恢复',
    'joint_required': '需要两侧联合干预',
    'single_but_joint_perturbed': '单侧可恢复但联合干预扰动',
    'compensating': '两侧偏差在汇合处抵消',
    'perturbed': '联合干预仍扰动类别',
    'unresolved': '干预未能恢复类别',
    'stable': '干预不改变类别',
}


def lineage(graph):
    parents = {'in': ()}
    for node in graph['nodes']:
        parents[node['key']] = tuple(node['inputs'])
    return parents


def ancestry(parents, name):
    seen = set()
    pending = [name]
    while pending:
        for parent in parents[pending.pop()]:
            if parent not in seen:
                seen.add(parent)
                pending.append(parent)
    return seen


def context(graph):
    parents = lineage(graph)
    return parents, {name: ancestry(parents, name) for name in parents}


def normalize_cut(graph, raw, parents, ancestors):
    mapping(raw, '切入点')
    junction = key(raw.get('junction'), '汇合点')
    node = next((item for item in graph['nodes'] if item['key'] == junction), None)
    if node is None:
        raise Rejected(f'{junction} 不是该计算图中的张量')
    if node['op'] != 'add':
        raise Rejected(f'{junction} 是 {node["op"]}，只有 Add 汇合点可以选取')
    left = key(raw.get('left'), '左侧张量')
    right = key(raw.get('right'), '右侧张量')
    if left == right:
        raise Rejected(f'{left} 被两侧同时选取，切入点有祖先关系，无法独立干预')
    first, second = node['inputs']
    known = {'in', *(item['key'] for item in graph['nodes'])}
    edges = {}
    for name in (left, right):
        if name not in known:
            raise Rejected(f'{name} 不在 {junction} 的上游')
        on_first = name == first or name in ancestors[first]
        on_second = name == second or name in ancestors[second]
        if on_first and on_second:
            raise Rejected(f'{name} 同时位于 {junction} 的两条上游，跨越了指定的汇合边界')
        if not on_first and not on_second:
            raise Rejected(f'{name} 不在 {junction} 的上游')
        edges[name] = 'first' if on_first else 'second'
    if edges[left] == edges[right]:
        raise Rejected(f'{left} 与 {right} 属于同一条上游，无法覆盖 {junction} 的两侧')
    if right in ancestors[left] or left in ancestors[right]:
        raise Rejected(f'{left} 与 {right} 有祖先关系，干预会互相覆盖，无法独立归因')
    if edges[left] == 'second':
        left, right = right, left
    return {'junction': junction, 'left': left, 'right': right}


def rerun(plan, baseline, replacements):
    """Recompute only tensors that depend on a replacement; keep the rest."""
    trace = dict(baseline)
    scales = plan['scales']
    placed = {}
    for name, values in replacements.items():
        integers, clipped = encode(values, scales[name])
        placed[name] = evidence(integers, clipped, scales[name])
        trace[name] = placed[name]
    propagated = set(replacements)
    reused, recomputed = [], []
    for instruction in plan['instructions']:
        name = instruction['key']
        if name in replacements:
            recomputed.append(name)
            continue
        names = instruction['inputs']
        if any(source in propagated for source in names):
            integers, clipped = apply(instruction, [trace[source]['integers'] for source in names],
                                      [scales[source] for source in names], scales[name])
            trace[name] = evidence(integers, clipped, scales[name])
            propagated.add(name)
            recomputed.append(name)
        else:
            reused.append(name)
    return trace, {'reused': reused, 'recomputed': recomputed,
                   'replaced': {name: {'integers': placed[name]['integers'],
                                       'clipped': placed[name]['clipped'],
                                       'identical': placed[name]['integers'] == baseline[name]['integers']}
                                for name in replacements}}


def changed(baseline, trace, replaced):
    return [name for name in trace
            if name not in replaced and trace[name]['integers'] != baseline[name]['integers']]


def route(plan, trace, reference, junction):
    logits = trace[plan['output']]['values']
    expected = reference[plan['output']]
    expected_junction = reference[junction]
    junction_values = trace[junction]['values']
    return {'logits': logits, 'class': plan['labels'][floating.winner(logits)],
            'max_abs': max(abs(a - b) for a, b in zip(expected, logits)),
            'junction': {'values': junction_values,
                         'max_abs': max(abs(a - b) for a, b in zip(expected_junction, junction_values))},
            'clipped': {name: datum['clipped'] for name, datum in trace.items() if datum['clipped']}}


def effect(route_values, original_values):
    return [value - base for value, base in zip(route_values, original_values)]


def verdict(reference_class, original_class, left_class, right_class, joint_class):
    if original_class != reference_class:
        if joint_class == reference_class:
            if left_class == reference_class and right_class == reference_class:
                return 'either_side'
            if left_class == reference_class:
                return 'left_only'
            if right_class == reference_class:
                return 'right_only'
            return 'joint_required'
        if left_class == reference_class or right_class == reference_class:
            return 'single_but_joint_perturbed'
        return 'unresolved' if joint_class == original_class else 'perturbed'
    if joint_class != reference_class:
        return 'perturbed'
    if left_class != reference_class and right_class != reference_class:
        return 'compensating'
    return 'stable'


def consumers(plan, name):
    return [instruction['key'] for instruction in plan['instructions'] if name in instruction['inputs']]


def account(plan, baseline, trace, replacement, junction, reuse):
    other = [name for name in consumers(plan, replacement) if name != junction]
    return {'replaced': replacement,
            'other_consumers': other,
            'downstream_changed': sorted(changed(baseline, trace, {replacement})),
            'reused': reuse['reused'],
            'recomputed': reuse['recomputed'],
            'placement': reuse['replaced'][replacement]}


def tensor_error(reference, trace, name):
    return max(abs(a - b) for a, b in zip(reference[name], trace[name]['values']))


def analyze_cut(graph, plan, trace_baseline, reference, cut, reference_class):
    junction = cut['junction']
    runs = {'original': (trace_baseline, {'reused': [], 'recomputed': [], 'replaced': {}})}
    for side in ('left', 'right'):
        runs[side] = rerun(plan, trace_baseline, {cut[side]: reference[cut[side]]})
    runs['joint'] = rerun(plan, trace_baseline,
                          {cut['left']: reference[cut['left']], cut['right']: reference[cut['right']]})
    routes = {name: route(plan, trace, reference, junction) for name, (trace, _) in runs.items()}
    original = routes['original']
    effects = {name: effect(routes[name]['logits'], original['logits'])
               for name in ('left', 'right', 'joint')}
    joint_effect = effects['joint']
    interaction = [joint - left - right
                   for joint, left, right in zip(joint_effect, effects['left'], effects['right'])]
    additive = [base + left + right
                for base, left, right in zip(original['logits'], effects['left'], effects['right'])]
    additive_class = plan['labels'][floating.winner(additive)]
    junction_effects = {name: effect(routes[name]['junction']['values'], original['junction']['values'])
                        for name in ('left', 'right', 'joint')}
    junction_effects['interaction'] = [joint - left - right for joint, left, right in
                                       zip(junction_effects['joint'], junction_effects['left'],
                                           junction_effects['right'])]
    errors = {'left': tensor_error(reference, trace_baseline, cut['left']),
              'right': tensor_error(reference, trace_baseline, cut['right'])}
    verdict_key = verdict(reference_class, original['class'], routes['left']['class'],
                          routes['right']['class'], routes['joint']['class'])
    larger = 'left' if errors['left'] >= errors['right'] else 'right'
    recovering = [side for side in ('left', 'right') if routes[side]['class'] == reference_class]
    return {
        'junction': junction, 'left': cut['left'], 'right': cut['right'],
        'routes': routes,
        'effects': {'left': effects['left'], 'right': effects['right'], 'joint': joint_effect,
                    'interaction': interaction, 'additive': additive,
                    'additive_class': additive_class,
                    'additive_matches_joint': additive == routes['joint']['logits'],
                    'junction': junction_effects},
        'probe_errors': {'left': errors['left'], 'right': errors['right'],
                         'larger_side': larger, 'recovering_sides': recovering,
                         'larger_side_recovers': larger in recovering,
                         'probe_ranking_misleads': bool(recovering) and larger not in recovering},
        'accounting': {
            'left': account(plan, trace_baseline, runs['left'][0], cut['left'], junction, runs['left'][1]),
            'right': account(plan, trace_baseline, runs['right'][0], cut['right'], junction, runs['right'][1]),
            'joint': {'replaced': [cut['left'], cut['right']],
                      'other_consumers': sorted({name for side in ('left', 'right')
                                                 for name in consumers(plan, cut[side]) if name != junction}),
                      'downstream_changed': sorted(changed(trace_baseline, runs['joint'][0],
                                                           {cut['left'], cut['right']})),
                      'reused': runs['joint'][1]['reused'],
                      'recomputed': runs['joint'][1]['recomputed'],
                      'placement': runs['joint'][1]['replaced'],
                      'identical': {name: datum['identical']
                                    for name, datum in runs['joint'][1]['replaced'].items()}},
        },
        'classification': {'reference': reference_class, 'original': original['class'],
                           'left': routes['left']['class'], 'right': routes['right']['class'],
                           'joint': routes['joint']['class'],
                           'verdict': verdict_key, 'label': VERDICTS[verdict_key]},
    }


def report(graph, plan, holdout, row_id, raw_cuts):
    row = next((item for item in holdout['rows'] if item['id'] == row_id), None)
    if row is None:
        raise Rejected('试验中没有该样本', 404)
    parents, ancestors = context(graph)
    cuts = [normalize_cut(graph, item, parents, ancestors)
            for item in sequence(raw_cuts, '切入点', 1, 16)]
    seen = set()
    for cut in cuts:
        key_ = (cut['junction'], cut['left'], cut['right'])
        if key_ in seen:
            raise Rejected(f'切入点 {cut["junction"]}:{cut["left"]}/{cut["right"]} 重复提交')
        seen.add(key_)
    reference = floating.walk(graph, row['features'])
    baseline = walk(plan, row['features'])
    reference_class = plan['labels'][floating.winner(reference[plan['output']])]
    original_class = plan['labels'][floating.winner(baseline[plan['output']]['values'])]
    ranking = sorted(({'tensor': name,
                       'max_abs': tensor_error(reference, baseline, name)}
                      for name in baseline), key=lambda item: (-item['max_abs'], item['tensor']))
    details = [analyze_cut(graph, plan, baseline, reference, cut, reference_class) for cut in cuts]
    return {
        'sample': {'id': row['id'], 'cohort': row['cohort'],
                   'flipped': original_class != reference_class,
                   'reference_logits': reference[plan['output']], 'reference_class': reference_class,
                   'original_logits': baseline[plan['output']]['values'], 'original_class': original_class},
        'tensor_ranking': ranking,
        'verdicts': [{'junction': item['junction'], 'left': item['left'], 'right': item['right'],
                      'verdict': item['classification']['verdict'],
                      'label': item['classification']['label'],
                      'larger_probe_side': item['probe_errors']['larger_side'],
                      'larger_probe_side_recovers': item['probe_errors']['larger_side_recovers'],
                      'naive_sum_class': item['effects']['additive_class'],
                      'naive_sum_matches_joint': item['effects']['additive_matches_joint']}
                     for item in details],
        'reuse': ('仅复用与两个切入点无依赖关系的张量；其余按固定计划重算并保留回量化、舍入和裁剪'),
        'cuts': details,
    }
