"""Create a paired study only after confirming holdout independence."""
from quartzferry.corpus.isolation import check_role, independent
from quartzferry.study.paired import sample
from quartzferry.study.rollup import by_cohort, summary


def build(graph, plan, fit_corpus, holdout, plan_id, holdout_id):
    check_role(graph, holdout, 'holdout')
    independent(fit_corpus, holdout)
    rows = [sample(graph, plan, row)[0] for row in holdout['rows']]
    return {'plan': plan_id, 'holdout': holdout_id, 'overall': summary(rows),
            'cohorts': by_cohort(rows), 'rows': rows}
