"""Structural layout bill: native tensor bytes plus deduplicated conversion products.

Every operator produces exactly one native representation. When several downstream
operators consume the same tensor in a representation it was not natively produced
in, the converted copy is produced once and shared, so it is billed only once.
FP32 costs four bytes per element and INT8 one byte per element.
"""
from quartzferry.values import Rejected

FP32 = 'fp32'
INT8 = 'int8'
COST = {FP32: 4, INT8: 1}


def normalize_optional(graph, optional):
    if not isinstance(optional, list) or not 1 <= len(optional) <= len(graph['nodes']):
        raise Rejected('可选择算子须是非空列表，且不超过算子总数')
    keys = [node['key'] for node in graph['nodes']]
    chosen = []
    for name in optional:
        if not isinstance(name, str) or name not in keys or name in chosen:
            raise Rejected('可选择算子须引用图中存在且不重复的算子')
        chosen.append(name)
    return chosen


def assignment(graph, optional, code):
    """Map every node key to a representation; non-optional nodes stay FP32."""
    bits = {}
    for index, name in enumerate(optional):
        bits[name] = INT8 if (code >> index) & 1 else FP32
    return {node['key']: bits.get(node['key'], FP32) for node in graph['nodes']}


def bill(graph, chosen, fit_scales):
    """Return the auditable layout bill for a complete node representation map."""
    native = {'in': FP32, **chosen}
    width = {'in': graph['input_width'], **{node['key']: node['width'] for node in graph['nodes']}}
    tensors, conversions = [], []
    seen = set()
    for name in ('in', *(node['key'] for node in graph['nodes'])):
        tensors.append({'key': name, 'representation': native[name], 'elements': width[name],
                        'bytes': width[name] * COST[native[name]]})
    for node in graph['nodes']:
        # An INT8 operator reads INT8 inputs; an FP32 operator reads FP32 inputs.
        wanted = INT8 if native[node['key']] == INT8 else FP32
        for source in node['inputs']:
            if wanted == native[source]:
                continue
            label = (source, native[source], wanted)
            if label in seen:
                # Fan-out: the same converted tensor is reused, bill it only once.
                for item in conversions:
                    if item['key'] == source and item['from'] == native[source] and item['to'] == wanted:
                        item['consumers'].append(node['key'])
                        break
                continue
            seen.add(label)
            conversions.append({'key': source, 'from': native[source], 'to': wanted,
                                'elements': width[source], 'bytes': width[source] * COST[wanted],
                                'scale': fit_scales[source], 'consumers': [node['key']]})
    tensor_bytes = sum(item['bytes'] for item in tensors)
    conversion_bytes = sum(item['bytes'] for item in conversions)
    return {'native': tensors, 'conversions': conversions,
            'tensor_bytes': tensor_bytes, 'conversion_bytes': conversion_bytes,
            'total_bytes': tensor_bytes + conversion_bytes,
            'reused_conversions': sum(1 for item in conversions if len(item['consumers']) > 1)}


def audit(graph, chosen, fit_scales, declared):
    """Recompute the bill independently and check a stored declaration matches it."""
    fresh = bill(graph, chosen, fit_scales)
    if declared['total_bytes'] != fresh['total_bytes']:
        raise Rejected('布局账单复核失败：总字节不一致')
    if declared['tensor_bytes'] != fresh['tensor_bytes'] or \
            declared['conversion_bytes'] != fresh['conversion_bytes']:
        raise Rejected('布局账单复核失败：原生或转换字节不一致')
    if [(item['key'], item['from'], item['to']) for item in declared['conversions']] != \
            [(item['key'], item['from'], item['to']) for item in fresh['conversions']]:
        raise Rejected('布局账单复核失败：转换产物清单不一致')
    declared_width = {item['key']: item['elements'] for item in declared['native']}
    if declared_width != {item['key']: item['elements'] for item in fresh['native']}:
        raise Rejected('布局账单复核失败：张量宽度清单不一致')
    return fresh
