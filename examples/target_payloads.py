"""Fixed acceptance scenarios for the Jingdu A/B dual-target adaptation.

The vectors below are the frozen acceptance evidence set: the same canonical
INT8 plan is adapted to ``jingdu-a`` (per-output-channel scales, half-away
unified Add) and ``jingdu-b`` (single per-layer scale, signed-16 bias,
half-to-even requant, split Add). Three independent scenarios cover the
required acceptance surface:

1. ``divergence`` — one fixed probe where A and B produce different logits
   (the Add junction codes differ) while both releases qualify on the fixed
   holdout and bind to recoverable channels.
2. ``bias_block`` — tiny calibration activations with a large Dense bias make
   B's signed-16 bias storage impossible under the compiler-selected layer
   scale; A has no such constraint and stays executable.
3. ``cohort_block`` — a frozen ``stress`` cohort whose rows B flips against
   the float reference while A stays correct; the cohort gate rejects B and
   the activation entry must refuse it.
"""

# ---------------------------------------------------------------------------
# Scenario 1: divergence graph (Dense + ReLU + Dense + Add + Concat + Dense)
# ---------------------------------------------------------------------------

DIVERGENCE_GRAPH = {
    'title': '双汇舍入分歧图', 'input_width': 3, 'output': 'logits',
    'labels': ['透射', '散射', '吸收'],
    'nodes': [
        {'key': 'branch_l', 'op': 'dense', 'inputs': ['in'],
         'weights': [[1.60, 0.10, -0.06], [0.05, -1.20, 0.08], [0.03, 0.04, 0.90]],
         'bias': [0.25, -0.20, 0.10]},
        {'key': 'relu_l', 'op': 'relu', 'inputs': ['branch_l']},
        {'key': 'branch_r', 'op': 'dense', 'inputs': ['in'],
         'weights': [[-0.70, 0.55, 0.20], [0.30, 0.60, -0.45], [0.15, -0.25, 0.80]],
         'bias': [0.10, 0.0, -0.15]},
        {'key': 'join', 'op': 'add', 'inputs': ['relu_l', 'branch_r']},
        {'key': 'lanes', 'op': 'concat', 'inputs': ['join', 'branch_r']},
        {'key': 'logits', 'op': 'dense', 'inputs': ['lanes'],
         'weights': [[0.90, 0.10, 0.05, 0.40, -0.20, 0.10],
                     [0.15, 1.00, -0.10, -0.30, 0.50, 0.20],
                     [-0.20, 0.10, 0.80, 0.10, 0.15, -0.50]],
         'bias': [0.05, -0.05, 0.0]},
    ],
}

DIVERGENCE_FIT_ROWS = [
    [-0.105, 0.131, 0.933], [-0.076, 0.017, 0.192], [-0.694, 0.026, 0.286],
    [0.645, -0.893, -0.433], [-0.901, 0.681, 0.426], [-1.008, 1.061, 1.022],
    [0.339, 0.254, -0.754], [-1.067, 0.062, -0.969], [-0.682, -0.568, -1.034],
    [-0.079, -0.131, 0.753], [0.042, 0.309, -0.0], [0.357, -0.094, -0.488],
    [1.095, 1.091, 0.748], [0.457, -0.406, -0.595], [-0.464, -0.946, 0.586],
    [-0.219, 0.762, -0.25], [1.008, 0.764, -1.099], [-0.639, 0.903, -0.066],
]

DIVERGENCE_COMMON_ROWS = [
    [0.916, -0.719, -0.953], [0.997, -0.631, -0.759], [0.303, -0.309, 0.779],
    [-0.537, 0.919, -0.361], [0.202, 0.864, 0.371], [0.848, 0.416, -0.903],
    [0.763, 0.179, -0.379], [-0.62, 0.7, 0.166], [0.876, 0.548, 0.922],
    [0.133, 0.397, 0.225], [-0.483, 0.913, -0.375], [0.562, 0.909, 0.302],
]

DIVERGENCE_EDGE_ROWS = [
    [0.225, 0.423, 1.014], [-0.713, 0.486, 1.251], [1.308, -1.003, 0.486],
    [0.375, 0.011, 1.492], [0.09, -0.175, 1.419], [0.434, -0.636, -0.61],
]

# The fixed acceptance input: A keeps the float winner 散射; B's split
# half-to-even Add resolves the class tie to the earliest label 透射.
DIVERGENCE_PROBE = [-0.6205, 0.4166, -1.0533]
DIVERGENCE_PROBE_ID = 'div-probe-01'

DIVERGENCE_POLICY = {
    'overall': {'max_abs': 0.5, 'flip_fraction': 0.25, 'min_rows': 12},
    'cohorts': [
        {'cohort': 'common', 'max_abs': 0.08, 'flip_fraction': 0.25, 'min_rows': 10},
        {'cohort': 'edge', 'max_abs': 0.5, 'flip_fraction': 0.5, 'min_rows': 6},
    ],
}

# Frozen stress cohort: every row is a B-vs-float flip while A matches float
# (verified against the target executors; see examples/target_acceptance.py).
STRESS_ROWS = [
    [-0.4452, -1.0137, 0.1858],
    [0.2794, -0.2474, 1.0073],
    [-0.1108, -0.7026, -0.0663],
    [0.3233, 0.9566, -0.2444],
    [0.4914, -0.411, 1.0779],
    [0.8365, 0.0474, -0.1709],
    [0.236, -0.3262, 0.8209],
    [0.5332, -0.7592, 0.534],
]

STRESS_POLICY = {
    'overall': {'max_abs': 0.2, 'flip_fraction': 0.25, 'min_rows': 8},
    'cohorts': [
        {'cohort': 'stress', 'max_abs': 0.2, 'flip_fraction': 0.25, 'min_rows': 8},
    ],
}

# ---------------------------------------------------------------------------
# Scenario 2: B signed-16 bias range trap
# ---------------------------------------------------------------------------

BIAS_GRAPH = {
    'title': 'B偏置范围陷阱图', 'input_width': 2, 'output': 'logits',
    'labels': ['甲类', '乙类'],
    'nodes': [
        {'key': 'tiny', 'op': 'dense', 'inputs': ['in'],
         'weights': [[0.020, -0.010], [0.010, 0.020]],
         'bias': [1.5, -1.2]},
        {'key': 'logits', 'op': 'relu', 'inputs': ['tiny']},
    ],
}

BIAS_FIT_ROWS = [
    [0.0034, 0.0068], [0.0083, 0.0124], [0.0067, 0.0118], [-0.0132, -0.001],
    [0.0124, 0.0042], [0.0112, -0.0108], [-0.0009, -0.0071], [0.0012, 0.0021],
    [-0.0136, -0.0079], [-0.0062, 0.0117], [0.0074, -0.0095], [0.0083, -0.0101],
]

BIAS_HOLD_ROWS = [
    [0.0117, 0.0129], [-0.0006, -0.0095], [-0.02, 0.0065], [-0.0012, 0.0104],
    [-0.0051, 0.0108], [-0.0091, 0.0121], [0.0092, -0.0034], [0.0015, 0.0073],
]

BIAS_A_POLICY = {
    'overall': {'max_abs': 0.05, 'flip_fraction': 0.5, 'min_rows': 8},
    'cohorts': [],
}

BIAS_REMEDIED_POLICY = {
    'overall': {'max_abs': 0.15, 'flip_fraction': 0.5, 'min_rows': 8},
    'cohorts': [],
}


def _corpus(title, role, width, rows, prefix, cohort='common'):
    return {
        'title': title, 'role': role, 'width': width,
        'rows': [{'id': f'{prefix}-{i + 1:02d}', 'cohort': cohort, 'features': row}
                 for i, row in enumerate(rows)],
    }


def divergence_fit_corpus():
    return _corpus('分歧图标定集', 'fit', 3, DIVERGENCE_FIT_ROWS, 'div-fit', cohort='cal')


def divergence_holdout_corpus():
    rows = ([{'id': f'common-{i + 1:02d}', 'cohort': 'common', 'features': row}
             for i, row in enumerate(DIVERGENCE_COMMON_ROWS)]
            + [{'id': f'edge-{i + 1:02d}', 'cohort': 'edge', 'features': row}
               for i, row in enumerate(DIVERGENCE_EDGE_ROWS)]
            + [{'id': DIVERGENCE_PROBE_ID, 'cohort': 'common', 'features': DIVERGENCE_PROBE}])
    return {'title': '分歧图固定留出集', 'role': 'holdout', 'width': 3, 'rows': rows}


def stress_holdout_corpus():
    return _corpus('B分群证据压力集', 'holdout', 3, STRESS_ROWS, 'stress', cohort='stress')


def bias_fit_corpus():
    return _corpus('偏置陷阱标定集', 'fit', 2, BIAS_FIT_ROWS, 'bias-fit', cohort='cal')


def bias_holdout_corpus():
    return _corpus('偏置陷阱留出具', 'holdout', 2, BIAS_HOLD_ROWS, 'bias-hold', cohort='common')
