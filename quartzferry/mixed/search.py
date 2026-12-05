"""Exhaustive hybrid plan search over a fixed holdout set and fixed thresholds.

Candidates are enumerated in bit order where the lowest bit selects INT8 first,
which reproduces the required tie-break: when bytes and the worst logit error are
equal, the topology-order precision sequence preferring INT8 at the first differing
operator wins. A capped search distinguishes a proven in-budget miss from an
unfinished search.
"""
from decimal import Decimal

from quartzferry.corpus.isolation import check_role, independent
from quartzferry.graph.floating import walk as float_walk, winner
from quartzferry.mixed import engine, layout
from quartzferry.study.policy import limits
from quartzferry.study.rollup import by_cohort, summary
from quartzferry.values import Rejected, integer, mapping, sequence

DEFAULT_CAP = 4096
MAX_CAP = 100_000


def parse_request(graph, fit_corpus, holdout, body):
    mapping(body, '混合精度请求')
    check_role(graph, holdout, 'holdout')
    independent(fit_corpus, holdout)
    budget = integer(body.get('byte_budget'), '字节预算', 1, 2**31 - 1)
    cap = integer(body.get('cap', DEFAULT_CAP), '搜索候选上限', 1, MAX_CAP)
    optional = layout.normalize_optional(graph, body.get('optional'))
    overall = limits(body.get('overall'))
    cohorts = [limits(item, True) for item in sequence(body.get('cohorts', []), '分群门槛', 0, 16)]
    if len({item['cohort'] for item in cohorts}) != len(cohorts):
        raise Rejected('分群门槛有重复')
    cohorts.sort(key=lambda item: item['cohort'])
    return {'budget': budget, 'cap': cap, 'optional': optional,
            'policy': {'overall': overall, 'cohorts': cohorts}}


def evaluate_row(graph, instructions, scales, row):
    floats = float_walk(graph, row['features'])
    trace = engine.run(graph, instructions, scales, row['features'])
    expected = floats[graph['output']]
    observed = engine.output_view(trace, graph['output'])
    expected_class = graph['labels'][winner(expected)]
    observed_class = graph['labels'][winner(observed)]
    return {'id': row['id'], 'cohort': row['cohort'], 'float': expected, 'mixed': observed,
            'float_class': expected_class, 'mixed_class': observed_class,
            'flipped': expected_class != observed_class,
            'max_abs': max(abs(a - b) for a, b in zip(expected, observed)),
            'clipped': engine.clipped_counts(trace)}


def passes(rows, policy):
    record = {'overall': summary(rows), 'cohorts': by_cohort(rows)}
    checks = [policy_check('overall', record['overall'], policy['overall'])]
    checks.extend(policy_check(item['cohort'], record['cohorts'].get(item['cohort']), item, True)
                  for item in policy['cohorts'])
    return all(check['ok'] for check in checks), record, checks


def policy_check(name, metrics, rule, cohort=False):
    if not metrics or metrics['count'] < rule['min_rows']:
        return {'scope': 'cohort' if cohort else 'overall', 'name': name, 'ok': False, 'reason': 'insufficient'}
    reasons = []
    if metrics['max_abs'] > rule['max_abs']:
        reasons.append('max_abs')
    if metrics['flips'] > Decimal(str(rule['flip_fraction'])) * metrics['count']:
        reasons.append('flip_fraction')
    return {'scope': 'cohort' if cohort else 'overall', 'name': name,
            'ok': not reasons, 'reason': '、'.join(reasons) or 'pass'}


def precision_sequence(graph, chosen):
    return [chosen[node['key']] for node in graph['nodes']]


def search(graph, holdout, scales, request):
    optional, budget, cap, policy = (request['optional'], request['budget'],
                                     request['cap'], request['policy'])
    total_space = 2 ** len(optional)
    examined, over_budget, failed_policy = 0, 0, 0
    best = None
    for code in range(min(total_space, cap)):
        examined += 1
        chosen = layout.assignment(graph, optional, code)
        claim = layout.bill(graph, chosen, scales)
        if claim['total_bytes'] > budget:
            over_budget += 1
            continue
        instructions = engine.compile_mixed(graph, chosen, scales)
        rows = [evaluate_row(graph, instructions, scales, row) for row in holdout['rows']]
        ok, record, checks = passes(rows, policy)
        if not ok:
            failed_policy += 1
            continue
        candidate = {'code': code, 'chosen': chosen, 'bill': claim,
                     'sequence': precision_sequence(graph, chosen),
                     'max_abs': record['overall']['max_abs'],
                     'overall': record['overall'], 'cohorts': record['cohorts'],
                     'rows': rows, 'checks': checks}
        if best is None or ranks_ahead(candidate, best):
            best = candidate
    exhaustive = examined >= total_space
    if best is None:
        # No qualifying plan was seen: only an exhausted space proves infeasibility.
        status = 'infeasible' if exhaustive else 'unfinished'
    else:
        # A plan exists; call it optimal only when the full space was covered.
        status = 'selected' if exhaustive else 'truncated'
    return {'status': status, 'exhaustive': exhaustive, 'space': total_space, 'examined': examined,
            'cap': cap, 'over_budget': over_budget, 'failed_policy': failed_policy,
            'optional': optional, 'budget': budget, 'policy': policy, 'best': best}


def ranks_ahead(candidate, best):
    """Byte-minimal first, then worst logit error, then INT8-first topology sequence."""
    if candidate['bill']['total_bytes'] != best['bill']['total_bytes']:
        return candidate['bill']['total_bytes'] < best['bill']['total_bytes']
    if candidate['max_abs'] != best['max_abs']:
        return candidate['max_abs'] < best['max_abs']
    order = {layout.INT8: 0, layout.FP32: 1}
    for a, b in zip(candidate['sequence'], best['sequence']):
        if a != b:
            return order[a] < order[b]
    return False
