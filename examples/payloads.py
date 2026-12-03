"""Synthetic residual graph and disjoint numeric corpora used by the public demo."""


def demo():
    graph = {'title': '琥珀残差图', 'input_width': 3, 'output': 'logits', 'labels': ['透射', '散射'], 'nodes': [
        {'key': 'lens', 'op': 'dense', 'inputs': ['in'], 'weights': [[1.4, -1, .15], [.1, -.5, 1.2]], 'bias': [.1, -.06]},
        {'key': 'aperture', 'op': 'relu', 'inputs': ['lens']},
        {'key': 'return', 'op': 'dense', 'inputs': ['in'], 'weights': [[-.4, .6, -.3], [.2, .2, .5]], 'bias': [0, .1]},
        {'key': 'join', 'op': 'add', 'inputs': ['aperture', 'return']},
        {'key': 'lanes', 'op': 'concat', 'inputs': ['join', 'return']},
        {'key': 'logits', 'op': 'dense', 'inputs': ['lanes'], 'weights': [[1, .1, .28, -.08], [.1, 1, .12, -.16]], 'bias': [0, 0]},
    ]}
    fit_rows = [[.8, .2, .5], [.04, .9, .2], [1.6, 1.9, -.4], [.45, .15, .8], [.2, .8, .3], [1.4, .8, .18],
                [-.4, .15, .8], [.6, .18, -.4], [2.15, 1.4, -.53], [-1.75, .25, -1.2], [1.2, .5, 2.25], [3, -1, -2]]
    holdout_rows = [[.7, .2, .33], [.1, .7, .53], [.8, .75, -.3], [.25, .16, .1], [.15, .6, .3],
                    [1.28, .8, .25], [.58, .16, -.34], [.9, .4, .2], [1.6, -.53, -1.3],
                    [-1.55, .35, -.8], [.11, .8, 2.35], [.23, .27, .092]]
    return {'graph': graph, 'fit': corpus('棱晶标定', 'fit', 'fit', fit_rows),
            'holdout': corpus('光场留出', 'holdout', 'wire', holdout_rows),
            'policy': {'overall': {'max_abs': .8, 'flip_fraction': .25, 'min_rows': 8},
                       'cohorts': [{'cohort': 'edge', 'max_abs': .8, 'flip_fraction': .5, 'min_rows': 3}]},
            'features': [.7, .2, .33]}


def corpus(title, role, prefix, rows):
    return {'title': title, 'role': role, 'width': 3,
            'rows': [{'id': f'{prefix}-{i + 1:02}', 'cohort': 'common' if i < 8 else 'edge', 'features': row}
                     for i, row in enumerate(rows)]}
