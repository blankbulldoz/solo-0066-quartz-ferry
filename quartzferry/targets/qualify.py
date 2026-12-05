"""Qualification policy for target releases; same evidence rules as the bench."""
from quartzferry.study.policy import check, limits
from quartzferry.values import Rejected, sequence


def evaluate(study, study_id, body):
    overall = limits(body.get('overall'))
    cohorts = [limits(item, True) for item in sequence(body.get('cohorts', []), '分群门槛', 0, 16)]
    if len({item['cohort'] for item in cohorts}) != len(cohorts):
        raise Rejected('分群门槛有重复')
    cohorts.sort(key=lambda item: item['cohort'])
    findings = [check('overall', study['overall'], overall)]
    findings.extend(check(item['cohort'], study['cohorts'].get(item['cohort']), item, 'cohort')
                    for item in cohorts)
    status = 'pass'
    if any(finding['insufficient'] for finding in findings):
        status = 'insufficient'
    if any(finding['breaches'] for finding in findings):
        status = 'rejected'
    return {'kind': 'target_qualification', 'target': study['target'], 'release': study['release'],
            'study': study_id, 'plan': study['plan'],
            'limits': {'overall': overall, 'cohorts': cohorts}, 'findings': findings, 'status': status}
