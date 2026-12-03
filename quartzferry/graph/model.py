"""Canonical static inference graphs; prune unreachable input contracts by rejection."""
from quartzferry.graph.shapes import operator
from quartzferry.values import Rejected, integer, key, mapping, sequence, title


def normalize(body):
    mapping(body, '模型图')
    input_width = integer(body.get('input_width'), '输入宽度', 1, 32)
    widths = {'in': input_width}
    nodes = []
    for raw in sequence(body.get('nodes'), '节点', 1, 24):
        node = operator(raw, widths)
        widths[node['key']] = node['width']
        nodes.append(node)
    output = key(body.get('output'), '输出张量')
    if output != nodes[-1]['key']:
        raise Rejected('最后节点必须是输出')
    reachable = {output}
    for node in reversed(nodes):
        if node['key'] not in reachable:
            raise Rejected(f'{node["key"]} 未参与输出')
        reachable.update(node['inputs'])
    labels = [title(item, '类别') for item in sequence(body.get('labels'), '类别', widths[output], widths[output])]
    if len(set(labels)) != len(labels):
        raise Rejected('类别有重复')
    return {'title': title(body.get('title'), '图名称'), 'input_width': input_width,
            'nodes': nodes, 'output': output, 'labels': labels}


def signature(graph):
    return {'input_width': graph['input_width'], 'labels': graph['labels']}
