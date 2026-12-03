"""Shape inference and normalized operator contracts."""
from quartzferry.values import Rejected, integer, key, mapping, sequence, vector


def operator(raw, widths):
    mapping(raw, '算子')
    name = key(raw.get('key'), '算子名')
    kind = raw.get('op')
    arity = {'dense': (1, 1), 'relu': (1, 1), 'add': (2, 2), 'concat': (2, 4)}
    if not isinstance(kind, str) or kind not in arity or name in widths:
        raise Rejected('算子类型未知，或张量名冲突')
    inputs = [key(ref, '前驱') for ref in sequence(raw.get('inputs'), '前驱', *arity[kind])]
    if any(ref not in widths for ref in inputs):
        raise Rejected(f'{name} 的前驱须已在上游定义')
    width = widths[inputs[0]]
    normalized = {'key': name, 'op': kind, 'inputs': inputs}
    if kind == 'dense':
        rows = sequence(raw.get('weights'), 'Dense 权重', 1, 32)
        normalized['weights'] = [vector(row, width, 'Dense 权重') for row in rows]
        width = len(rows)
        normalized['bias'] = vector(raw.get('bias'), width, 'Dense 偏置')
    elif kind == 'concat':
        width = integer(sum(widths[ref] for ref in inputs), '拼接宽度', 1, 32)
    elif kind == 'add' and width != widths[inputs[1]]:
        raise Rejected(f'{name} 的两条加法边宽度不同')
    return {**normalized, 'width': width}
