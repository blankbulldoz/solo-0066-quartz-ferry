"""Build the immutable instruction and scale manifest for the CPU interpreter."""
from quartzferry.precision.weights import lower
from quartzferry.values import Rejected


ABI = 'qf-int8-symmetric-v1'


def compile_plan(graph, graph_id, fit_record, fit_id):
    if fit_record['graph'] != graph_id:
        raise Rejected('尺度表与计算图实例不匹配')
    units = {name: datum['scale'] for name, datum in fit_record['ranges'].items()}
    instructions = []
    for node in graph['nodes']:
        instruction = {name: node[name] for name in ('key', 'op', 'inputs', 'width')}
        if node['op'] == 'dense':
            instruction.update(lower(node, units[node['inputs'][0]]))
        instructions.append(instruction)
    return {'abi': ABI, 'graph': graph_id, 'fit': fit_id, 'scales': units, 'instructions': instructions,
            'input_width': graph['input_width'], 'output': graph['output'], 'labels': graph['labels']}
