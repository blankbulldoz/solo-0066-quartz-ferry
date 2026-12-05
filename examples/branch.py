"""Synthetic shared-prefix residual graph for the intervention walkthrough.

`cal` is calibration-only, `holdout` is the independent evidence set. The
`join` Add has two independently intervenable upstream tensors, `left` and
`right`. `left` also feeds `tag`, so substituting the left side must disclose
that `tag` and `mix` change as collateral consumers, while substituting the
right side reuses the shared `stem`/`trim` prefix and does not reach `tag`.

The holdout rows are reproducible category witnesses on the demo plan:
`branch-01` recovers the float class from the right side only, `branch-02`
recovers only when both sides are substituted, `branch-03` is correct in the
original route but either single substitution flips it, so the two branch
errors cancel at the junction, and `branch-04` is a stable control.
"""


def branch():
    graph = {'title': '支路对照图', 'input_width': 2, 'output': 'logits', 'labels': ['甲', '乙'], 'nodes': [
        {'key': 'stem', 'op': 'dense', 'inputs': ['in'], 'weights': [[-1.27, -1.49], [-1.0, 1.49]],
         'bias': [-.36, .18]},
        {'key': 'trim', 'op': 'relu', 'inputs': ['stem']},
        {'key': 'left', 'op': 'dense', 'inputs': ['trim'], 'weights': [[-2.0, -.25], [1.1, -1.62]],
         'bias': [.19, .14]},
        {'key': 'right', 'op': 'dense', 'inputs': ['trim'], 'weights': [[-1.34, .12], [1.68, -.94]],
         'bias': [.58, .35]},
        {'key': 'join', 'op': 'add', 'inputs': ['left', 'right']},
        {'key': 'tag', 'op': 'dense', 'inputs': ['left'], 'weights': [[1.48, -.92], [-1.29, -.58]],
         'bias': [.25, -.07]},
        {'key': 'mix', 'op': 'concat', 'inputs': ['join', 'tag']},
        {'key': 'logits', 'op': 'dense', 'inputs': ['mix'],
         'weights': [[1.08, -.73, 1.15, .34], [.68, -1.1, .67, -.83]], 'bias': [-.11, .34]},
    ]}
    fit_rows = [[.61, .56], [2.42, -.77], [.78, .71], [-3.05, 1.37], [-.27, .95], [-.91, -2.07],
                [-.26, -.73], [-1.32, -1.17], [-1.16, .06], [1.88, .51], [.4, .41], [.62, -2.1]]
    holdout_rows = [[-.25, -1.5], [-1.2, -1.05], [-.9, -.9], [-1.1, 2.05], [.95, -1.9], [-.45, -.4]]

    def rows(title, role, prefix, values, cohorts):
        return {'title': title, 'role': role, 'width': 2,
                'rows': [{'id': f'{prefix}-{index + 1:02}', 'cohort': cohorts(row), 'features': row}
                         for index, row in enumerate(values)]}

    return {'graph': graph,
            'fit': rows('棱晶标定', 'fit', 'cal', fit_rows, lambda row: 'common'),
            'holdout': rows('分路留出', 'holdout', 'branch', holdout_rows,
                            lambda row: 'edge' if abs(row[0]) <= 1.0 else 'common'),
            'cut': {'junction': 'join', 'left': 'left', 'right': 'right'},
            'witness': {'right_only': 'branch-01', 'joint_required': 'branch-02',
                        'compensating': 'branch-03', 'stable': 'branch-04'},
            'features': [-.25, -1.5]}
