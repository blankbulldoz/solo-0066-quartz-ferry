"""Evidence insufficiency and violated limits are distinct qualification outcomes."""
from decimal import Decimal

from quartzferry.study import noninferior
from quartzferry.values import Rejected, integer, key, mapping, number, sequence


def limits(raw, with_cohort=False):
    mapping(raw, '门槛')
    return {'max_abs': number(raw.get('max_abs'), '最大误差门槛', 0, 1e9),
            'flip_fraction': number(raw.get('flip_fraction'), '翻转比例门槛', 0, 1),
            'min_rows': integer(raw.get('min_rows'), '最少样本数', 1, 512),
            **({'cohort': key(raw.get('cohort'), '群体')} if with_cohort else {})}


def evaluate(study, study_id, body, objects=None):
    # Optional paired non-inferiority mode: same holdout batch, two plans,
    # caller-supplied device ids and device-equal-weighted one-sided bounds.
    ni_block = body.get('noninferiority')
    if not isinstance(ni_block, dict):
        ni_block = body.get('ni')
    if isinstance(ni_block, dict):
        if objects is None:
            raise Rejected('成对非劣模式需要对象存储以读取在用计划试验')
        return noninferior.evaluate(study, study_id, body, objects)

    overall = limits(body.get('overall'))
    cohorts = [limits(item, True) for item in sequence(body.get('cohorts', []), '分群门槛', 0, 16)]
    if len({item['cohort'] for item in cohorts}) != len(cohorts):
        raise Rejected('分群门槛有重复')
    cohorts.sort(key=lambda item: item['cohort'])
    findings = [check('overall', study['overall'], overall)]
    findings.extend(check(item['cohort'], study['cohorts'].get(item['cohort']), item, 'cohort') for item in cohorts)
    status = 'pass'
    if any(finding['insufficient'] for finding in findings):
        status = 'insufficient'
    if any(finding['breaches'] for finding in findings):
        status = 'rejected'
    return {'study': study_id, 'plan': study['plan'], 'limits': {'overall': overall, 'cohorts': cohorts},
            'findings': findings, 'status': status}


def check(name, metrics, policy, scope='overall'):
    breaches = []
    if metrics and metrics['max_abs'] > policy['max_abs']:
        breaches.append('max_abs')
    if metrics and metrics['flips'] > Decimal(str(policy['flip_fraction'])) * metrics['count']:
        breaches.append('flip_fraction')
    return {'scope': scope, 'name': name, 'count': metrics['count'] if metrics else 0,
            'insufficient': not metrics or metrics['count'] < policy['min_rows'], 'breaches': breaches}
