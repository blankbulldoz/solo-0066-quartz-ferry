"""Constructed end-to-end demonstration for calibration row selection.

Run from the repository root::

    python3 -m examples.selection_demo

The scenario is deliberately hand-built around the Quartz Ferry numeric
contract (input width 4, every number within the JSON boundary, one fixed
floating graph).  It shows:

1. ``ember-01`` has ordinary input amplitude (max |input| = 0.5, and it does
   not reach the depth-2 positive tail of the ``in`` tensor), but the deep
   operator ``vein`` (a signed 4->1 dense accumulation after a ReLU gate)
   amplifies its aligned small signal to +8.0, the cohort's top positive tail.
2. Two rare cohorts, ``ember`` and ``tide``, each need 3 rows under their tail
   and per-group floors: 6 rows total against a 5-row budget -> a verifiable
   budget conflict; with a 6-row budget the lexicographically stable minimum
   set is returned and its ``vein`` peak drives the existing P100 fit scale.
3. Boundary ties are included (``ember-02``/``ember-03`` and
   ``tide-02``/``tide-03`` share the boundary score exactly thanks to
   binary-exact constructed values).
4. Held-out vectors are excluded by full-vector equality.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from quartzferry.graph.floating import walk
from quartzferry.graph.model import normalize as normalize_graph
from quartzferry.precision.fit import fit
from quartzferry.selection import evaluate_selection, rank_tail, select_calibration

# ---------------------------------------------------------------------------
# Constructed graph: identity projection -> ReLU gate -> selective signed
# deep accumulation (vein) -> ReLU -> ordered logits.
# ---------------------------------------------------------------------------

GRAPH = {
    'title': '深尾棱镜构造图',
    'input_width': 4,
    'output': 'logits',
    'labels': ['焰', '汐', '衡'],
    'nodes': [
        {'key': 'stem', 'op': 'dense', 'inputs': ['in'],
         'weights': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
         'bias': [0.0, 0.0, 0.0, 0.0]},
        {'key': 'spark', 'op': 'relu', 'inputs': ['stem']},
        # C = 8*(ReLU(x0) - ReLU(x1) + ReLU(x2) - ReLU(x3)); a small aligned
        # input can therefore become a large signed deep-tensor observation.
        {'key': 'vein', 'op': 'dense', 'inputs': ['spark'],
         'weights': [[8.0, -8.0, 8.0, -8.0]], 'bias': [0.0]},
        {'key': 'core', 'op': 'relu', 'inputs': ['vein']},
        {'key': 'logits', 'op': 'dense', 'inputs': ['core'],
         'weights': [[1.0], [0.0], [0.0]], 'bias': [0.0, 0.0, 0.0]},
    ],
}

# (id, cohort, features).  ember-01 / tide-01 are the ordinary-input deep-tail
# showcase rows; -02/-03 are exact boundary ties; -04 rows are loud but
# misaligned and never enter the targeted sign ranking.
CANDIDATE_ROWS = [
    ('ember-01', 'ember', [0.5, -0.25, 0.5, -0.25]),
    ('ember-02', 'ember', [0.25, -0.125, 0.25, -0.125]),
    ('ember-03', 'ember', [0.375, -0.125, 0.125, -0.125]),
    ('ember-04', 'ember', [-2.5, 2.5, -2.25, 2.25]),
    ('ember-05', 'ember', [0.5, 0.5, 0.5, 0.5]),
    ('ember-06', 'ember', [1.0, 0.5, -0.75, 0.25]),
    ('ember-07', 'ember', [0.875, -0.25, 0.375, 1.25]),
    ('ember-08', 'ember', [0.25, 0.25, 0.25, 0.25]),
    ('tide-01', 'tide', [-0.5, 0.5, -0.5, 0.5]),
    ('tide-02', 'tide', [-0.25, 0.5, -0.25, 0.25]),
    ('tide-03', 'tide', [-0.125, 0.375, -0.125, 0.375]),
    ('tide-04', 'tide', [2.5, -2.5, 2.25, -2.25]),
    ('tide-05', 'tide', [0.125, -0.25, 0.125, -0.25]),
    ('tide-06', 'tide', [0.875, -0.625, 1.125, 0.25]),
    ('tide-07', 'tide', [0.375, 0.25, 0.625, -0.375]),
    ('tide-08', 'tide', [0.125, 0.25, 0.125, 0.375]),
]

HOLDOUT_ROWS = [
    {'id': 'wire-01', 'cohort': 'wire', 'features': [0.5, 0.5, 0.5, 0.5]},
    {'id': 'wire-02', 'cohort': 'wire', 'features': [0.125, -0.25, 0.125, -0.25]},
    {'id': 'wire-03', 'cohort': 'wire', 'features': [0.0625, -0.0625, 0.08, -0.02]},
]

EXPECTED_SELECTED = ['ember-01', 'ember-02', 'ember-03',
                     'tide-01', 'tide-02', 'tide-03']


def candidate_corpus():
    return {'title': '晶渡候选标定池（构造）', 'role': 'fit', 'width': 4,
            'rows': [{'id': row_id, 'cohort': cohort, 'features': features}
                     for row_id, cohort, features in CANDIDATE_ROWS]}


def holdout_corpus():
    return {'title': '晶渡独立留出集（构造）', 'role': 'holdout', 'width': 4,
            'rows': HOLDOUT_ROWS}


def requirements(*, ember_floor=3, tide_floor=3, ember_hits=2, tide_hits=2):
    return [
        {'id': 'ember-vein-pos', 'cohort': 'ember', 'tensor': 'vein',
         'sign': 'positive', 'depth': 2, 'min_hits': ember_hits,
         'min_cohort_rows': ember_floor},
        {'id': 'ember-core-pos', 'cohort': 'ember', 'tensor': 'core',
         'sign': 'positive', 'depth': 1, 'min_hits': 1},
        {'id': 'tide-vein-neg', 'cohort': 'tide', 'tensor': 'vein',
         'sign': 'negative', 'depth': 2, 'min_hits': tide_hits,
         'min_cohort_rows': tide_floor},
    ]


def build_request(max_rows=6, **requirement_kwargs):
    return {'title': '晶渡小批标定挑选（构造）', 'graph': GRAPH,
            'candidates': candidate_corpus(), 'holdout': holdout_corpus(),
            'max_rows': max_rows, 'requirements': requirements(**requirement_kwargs)}


def _line(char='-', count=72):
    print(char * count)


def _print_ranking(analysis, title):
    print(f'  排名 {title}: 边界值={analysis["boundary_metric"]!r} '
          f'窗口={analysis["window_ids"]}'
          f'{"（边界同值已纳入，窗口超出深度）" if analysis["tie_expanded"] else ""}')
    for item in analysis['ranking']:
        mark = ' *' if item['in_window'] else '  '
        print(f'    {mark} rank={item["rank"]:<2} pos={item["position"]:<2} '
              f'{item["id"]:<10} score={item["metric"]!r}')


def show_deep_tail_evidence():
    """Print the contrast: ordinary input amplitude vs deep-operator tail."""
    graph = normalize_graph(GRAPH)
    observed = [{'id': row_id, 'cohort': cohort,
                 'tensors': walk(graph, features)}
                for row_id, cohort, features in CANDIDATE_ROWS]
    print('【证据】ember-01 的输入幅度平常，却在深层算子命中正尾')
    quiet = next(row for row in CANDIDATE_ROWS if row[0] == 'ember-01')
    loud = next(row for row in CANDIDATE_ROWS if row[0] == 'ember-04')
    print(f'  ember-01 输入={quiet[2]} 最大绝对幅度={max(abs(x) for x in quiet[2])}')
    print(f'  ember-04 输入={loud[2]} 最大绝对幅度={max(abs(x) for x in loud[2])}'
          '（输入更响，但符号与深层权重模式错配）')
    _print_ranking(rank_tail(observed, 'ember', 'in', 'positive', 2),
                   'ember / in / 正尾 depth=2（输入张量）')
    in_window = rank_tail(observed, 'ember', 'in', 'positive', 2)['window_ids']
    print(f'  -> ember-01 是否进入输入正尾窗口：{"ember-01" in in_window}（窗口 {in_window}）')
    _print_ranking(rank_tail(observed, 'ember', 'vein', 'positive', 2),
                   'ember / vein / 正尾 depth=2（深层算子）')
    _print_ranking(rank_tail(observed, 'tide', 'vein', 'negative', 2),
                   'tide / vein / 负尾 depth=2（深层算子）')


def run_demo():
    _line('=')
    print('晶渡 Quartz Ferry · 标定样本挑选构造演示')
    _line('=')
    show_deep_tail_evidence()

    # ---- 1) Feasible tight allocation under a 6-row budget ---------------
    print()
    print('【场景一】预算 6 行：两个群体各需 3 行（尾部命中 + 每群下限），恰好竞争满预算')
    success = select_calibration(build_request(max_rows=6))
    assert success['feasible'], success.get('conflicts')
    print(f'  最少行数={success["minimum_rows"]}，字典序稳定集合={success["selected_ids"]}')
    by_id = {view['id']: view for view in success['requirements']}
    for view in success['requirements']:
        print(f'  项 {view["id"]:<18} 要求≥{view["min_hits"]} 命中 '
              f'{view["hit_count"]} 行 {view["hit_ids"]} satisfied={view["satisfied"]}')
    for floor in success['cohort_floors']:
        print(f'  群体下限 {floor["cohort"]}: 要求 {floor["min_rows"]}，'
              f'实选 {floor["selected_count"]} 行 {floor["hit_ids"]}')
    print(f'  留出向量排除：{[(item["id"], item["reason"]) for item in success["excluded"]]}')
    shared = {view['id'] for view in success['requirements'] if 'ember-01' in view['hit_ids']}
    print(f'  ember-01 同时贡献约束：{sorted(shared)}（同一行在同一项内只计一次）')

    assert success['selected_ids'] == EXPECTED_SELECTED, success['selected_ids']
    assert by_id['ember-vein-pos']['hit_ids'] == ['ember-01', 'ember-02', 'ember-03']
    assert by_id['ember-core-pos']['hit_ids'] == ['ember-01']
    assert by_id['tide-vein-neg']['hit_ids'] == ['tide-01', 'tide-02', 'tide-03']
    assert {item['id'] for item in success['excluded']} == {'ember-05', 'tide-05'}
    assert success['verification']['all_requirements_satisfied']

    # ---- 2) Output handed straight to the existing fit pipeline -----------
    print()
    print('【交接】选中语料直接进入现有 precision.fit（P100）')
    fitted_ranges = fit(normalize_graph(GRAPH), success['corpus'], 100)
    for name in ('in', 'stem', 'spark', 'vein', 'core', 'logits'):
        print(f'  张量 {name:<7} P100 范围={fitted_ranges[name]["range"]:.4f} '
              f'尺度={fitted_ranges[name]["scale"]:.6f} 观测数={fitted_ranges[name]["observations"]}')
    assert fitted_ranges['vein']['range'] == 8.0
    assert fitted_ranges['in']['range'] == 0.5
    print('  -> vein 的 P100 范围正是深尾行 ember-01/tide-01 的实测峰值 8.0，稀有群体峰值已进入拟合')

    # ---- 3) Budget conflict: the two cohorts compete for 5 rows ----------
    print()
    print('【场景二】预算收紧到 5 行：两群体要求无法同时满足，给出可复核预算冲突')
    budget_conflict_request = build_request(max_rows=5)
    conflict = select_calibration(budget_conflict_request)
    assert not conflict['feasible']
    budget = next(item for item in conflict['conflicts'] if item['kind'] == 'budget')
    print(f'  冲突：{budget["message"]}')
    for cohort in budget['cohort_minimums']:
        print(f'  群体 {cohort["cohort"]}: 最少 {cohort["minimum_rows"]} 行 '
              f'（下限 {cohort["floor"]}，驱动项 {[d["ref"] for d in cohort["drivers"]]}）'
              f' 见证集={cohort["witness_ids"]}')
    print(f'  全局见证集（忽略预算的最少集合）={budget["witness_ids"]}')
    recheck = evaluate_selection(budget_conflict_request, budget['witness_ids'])
    coverage_ok = (all(view['satisfied'] for view in recheck['requirements'])
                    and all(view['satisfied'] for view in recheck['cohort_floors']))
    assert coverage_ok, '见证集应当满足全部覆盖约束'
    assert recheck['selected_count'] == 6 and recheck['max_rows'] == 5
    assert not recheck['feasible'], '6 行见证集在 5 行预算下应判为预算不可行'
    print('  复核：对见证集重新求值，全部尾部命中与群体下限均满足；唯一不满足的是 5 行预算')
    assert budget['deficit'] == 1 and budget['minimum_rows_required'] == 6

    # ---- 4) Coverage conflict: window shorter than requested hits --------
    print()
    print('【场景三】覆盖冲突示例：ember 正尾深度 2 的窗口只有 3 行，却要求至少命中 5 行')
    coverage_request = build_request(max_rows=6, ember_hits=5)
    coverage = select_calibration(coverage_request)
    assert not coverage['feasible']
    window_conflict = next(item for item in coverage['conflicts']
                           if item['kind'] == 'tail_window_short')
    print(f'  冲突：{window_conflict["message"]}；缺口={window_conflict["deficit"]}')
    assert window_conflict['deficit'] == 2

    # ---- 5) Relax floors so a 4-row batch resolves the competition ------
    print()
    print('【场景四】把每群下限放宽到 2 行、预算 4：竞争后的字典序稳定集合')
    relaxed = select_calibration(build_request(max_rows=4, ember_floor=2, tide_floor=2))
    assert relaxed['feasible'], relaxed.get('conflicts')
    print(f'  最少行数={relaxed["minimum_rows"]} 集合={relaxed["selected_ids"]}')
    assert relaxed['selected_ids'] == ['ember-01', 'ember-02', 'tide-01', 'tide-02']

    _line('=')
    print('演示全部断言通过：深尾普通输入行入选、两群体预算竞争与冲突复核、拟合交接均成立。')
    _line('=')
    return {'success': success, 'budget_conflict': conflict,
            'coverage_conflict': coverage, 'relaxed': relaxed}


if __name__ == '__main__':
    run_demo()
