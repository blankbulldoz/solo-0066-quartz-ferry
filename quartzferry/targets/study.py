"""Fixed-holdout paired evidence produced by a target release executor."""
from quartzferry.corpus.isolation import check_role, independent
from quartzferry.graph import floating
from quartzferry.study.rollup import by_cohort, summary
from quartzferry.targets.runtime import run_release


def sample_target(graph, release, row):
    floats = floating.walk(graph, row['features'])
    executed = run_release(release, row['features'])
    expected = floats[graph['output']]
    observed = executed['logits']
    expected_class = graph['labels'][floating.winner(expected)]
    observed_class = graph['labels'][floating.winner(observed)]
    evidence = {'id': row['id'], 'cohort': row['cohort'], 'float': expected, 'int8': observed,
                'float_class': expected_class, 'int8_class': observed_class,
                'flipped': expected_class != observed_class,
                'max_abs': max(abs(a - b) for a, b in zip(expected, observed)),
                'clipped': executed['clipped_by_tensor'],
                'target': release['target']}
    return evidence, floats, executed


def build(graph, release, fit_corpus, holdout, release_id, holdout_id):
    check_role(graph, holdout, 'holdout')
    independent(fit_corpus, holdout)
    rows = [sample_target(graph, release, row)[0] for row in holdout['rows']]
    return {'kind': 'target_study', 'target': release['target'], 'release': release_id,
            'graph': release['lineage']['graph'], 'plan': release['lineage']['plan'],
            'holdout': holdout_id, 'executor': release['executor'],
            'overall': summary(rows), 'cohorts': by_cohort(rows), 'rows': rows}
