"""Freeze a selected hybrid assignment into an executable, content-addressed plan."""
from quartzferry.mixed import engine, layout
from quartzferry.values import Rejected

MIXED_ABI = 'qf-mixed-fp32-int8-v1'


def build_manifest(graph, graph_id, fit_id, scales, result, request):
    if result['status'] not in ('selected', 'truncated'):
        raise Rejected('只有已选出的计划才能冻结，当前搜索状态为 ' + result['status'])
    best = result['best']
    chosen = best['chosen']
    claim = layout.audit(graph, chosen, scales, best['bill'])
    instructions = engine.compile_mixed(graph, chosen, scales)
    return {
        'abi': MIXED_ABI, 'graph': graph_id, 'fit': fit_id,
        'input_width': graph['input_width'], 'output': graph['output'], 'labels': graph['labels'],
        'scales': scales, 'optional': result['optional'], 'assignment': chosen,
        'precision_sequence': best['sequence'], 'byte_budget': request['budget'],
        'bill': claim, 'instructions': instructions,
        'selection': {'status': result['status'], 'exhaustive': result['exhaustive'],
                      'optimal': result['exhaustive'],
                      'space': result['space'], 'examined': result['examined'],
                      'over_budget': result['over_budget'], 'failed_policy': result['failed_policy'],
                      'max_abs': best['max_abs']},
    }


def recheck_bill(graph, manifest):
    """Independent bill re-check used before the runner touches a stored plan."""
    if manifest.get('abi') != MIXED_ABI:
        raise Rejected('混合计划 ABI 不受支持')
    return layout.audit(graph, manifest['assignment'], manifest['scales'], manifest['bill'])


def execute(graph, manifest, features):
    recheck_bill(graph, manifest)
    # Re-lower the integer instructions from the graph and assignment rather than
    # trusting the stored instruction payload to match the frozen representation.
    instructions = engine.compile_mixed(graph, manifest['assignment'], manifest['scales'])
    trace = engine.run(graph, instructions, manifest['scales'], features)
    key = manifest['output']
    logits = engine.output_view(trace, key)
    buffer = trace['native'][key]
    return {'logits': logits, 'clipped': engine.clipped_counts(trace),
            'output_clipped': buffer['clipped'],
            'representation': {name: item['representation'] for name, item in trace['native'].items()},
            'conversion_cache': [(item['key'], item['from'], item['to']) for item in trace['conversions']],
            'bill_total_bytes': manifest['bill']['total_bytes'],
            'within_budget': manifest['bill']['total_bytes'] <= manifest['byte_budget']}
