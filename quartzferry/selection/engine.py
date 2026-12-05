"""Calibration sample selection entry point.

The selector answers one question: given a candidate calibration pool, a row
budget and signed tail-coverage requirements keyed by cohort and intermediate
tensor, which minimum set of rows (lexicographically stable) satisfies every
requirement?  When the requirements cannot all be met it returns a structured,
re-checkable coverage or budget conflict instead of silently dropping a
constraint.

The returned ``corpus`` is already normalized exactly like a ``POST /corpus``
body (``role='fit'``) and can be passed straight to
``quartzferry.precision.fit.fit`` (or to the HTTP ``fit`` route).

Schema (all field names are also accepted via the short aliases documented in
``examples/selection_demo.py``)::

    {
      "title": "可选结果标题",
      "graph": <graph body accepted by quartzferry.graph.model.normalize>,
      "candidates": {"title": ..., "role": "fit", "width": 4,
                     "rows": [{"id", "cohort", "features": [...],
                               "tensors": {"tensor_name": [floats]}}]},
      "holdout": {"rows": [{"id", "cohort", "features": [...]}]} | [rows],
      "exclude_ids": ["..."],
      "max_rows": 6,
      "cohort_min_rows": {"ember": 3},          # or [{"cohort","min_rows":3}]
      "default_cohort_min_rows": 0,
      "requirements": [
        {"id": "ember-vein-pos", "cohort": "ember", "tensor": "vein",
         "sign": "positive", "depth": 2, "min_hits": 2,
         "min_cohort_rows": 3}
      ]
    }

Observation sources per row, in precedence order: explicit ``tensors`` on the
row (or request-level ``observations`` map) win; otherwise a supplied ``graph``
is run with the row features through the floating interpreter.  Held-out rows
are excluded by full feature-vector equality (same rule as corpus isolation)
and by ``exclude_ids``; they never enter ranking or selection.
"""

import math

from quartzferry.corpus import catalog
from quartzferry.graph.floating import walk
from quartzferry.graph.model import normalize as normalize_graph
from quartzferry.selection.ranking import (
    NEGATIVE, POSITIVE, normalize_sign, rank_tail,
)
from quartzferry.selection.solver import optimal_lex
from quartzferry.values import Rejected, integer, key, mapping, sequence

MAX_POOL_ROWS = 512
MAX_REQUIREMENTS = 64
MAX_TENSOR_VALUES = 4096
MAX_ACTIVATION = 1e9

BUDGET_KIND = 'budget'
WINDOW_SHORT_KIND = 'tail_window_short'
COHORT_SMALL_KIND = 'cohort_too_small'


# ---------------------------------------------------------------------------
# Request normalization
# ---------------------------------------------------------------------------

def _finite_number(value, field):
    if type(value) is bool or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise Rejected(f'{field} 必须是有限浮点数')
    result = float(value)
    if abs(result) > MAX_ACTIVATION:
        raise Rejected(f'{field} 超出可验收数值范围')
    return result


def _tensor_map(raw, field):
    if raw is None:
        return {}
    mapping(raw, field)
    tensors = {}
    for name, values in raw.items():
        tensor_name = key(name, f'{field} 张量名')
        if not isinstance(values, list) or not 1 <= len(values) <= MAX_TENSOR_VALUES:
            raise Rejected(f'{field}.{tensor_name} 须为 1 至 {MAX_TENSOR_VALUES} 个浮点值的列表')
        tensors[tensor_name] = [_finite_number(value, f'{field}.{tensor_name}') for value in values]
    return tensors


def _feature_vector(raw, width, field):
    if raw is None:
        return None
    if width is not None:
        from quartzferry.values import vector
        return vector(raw, width, field)
    if not isinstance(raw, list) or not 1 <= len(raw) <= 32:
        raise Rejected(f'{field} 须为 1 至 32 个数值的向量')
    return [_finite_number(value, field) for value in raw]


def _parse_candidates(raw, graph_width):
    if isinstance(raw, list):
        raw_rows, pool_width = raw, graph_width
    elif isinstance(raw, dict):
        mapping(raw, '候选标定集')
        raw_rows = raw.get('rows')
        pool_width = raw.get('width') if isinstance(raw.get('width'), int) else graph_width
    else:
        raise Rejected('候选标定集必须是语料对象或行列表')
    rows_raw = sequence(raw_rows, '候选行', 1, MAX_POOL_ROWS)
    width = graph_width or pool_width
    rows = []
    seen = set()
    for position, raw_row in enumerate(rows_raw, start=1):
        mapping(raw_row, f'候选行 {position}')
        row_id = key(raw_row.get('id'), '候选行 ID')
        if row_id in seen:
            raise Rejected(f'候选行 ID 重复：{row_id}')
        seen.add(row_id)
        cohort = key(raw_row.get('cohort'), '候选群体')
        features = _feature_vector(raw_row.get('features'), width, f'候选行 {row_id} 特征')
        tensors = _tensor_map(raw_row.get('tensors', raw_row.get('observations')),
                              f'候选行 {row_id} 中间张量')
        rows.append({'id': row_id, 'cohort': cohort, 'features': features,
                     'tensors': tensors})
    if width is None and rows and rows[0]['features'] is not None:
        width = len(rows[0]['features'])
    return rows, width


def _parse_holdout(raw, graph_width):
    if raw is None:
        return [], set()
    if isinstance(raw, list):
        raw_rows = raw
    elif isinstance(raw, dict):
        mapping(raw, '留出集')
        raw_rows = raw.get('rows')
    else:
        raise Rejected('留出数据必须是语料对象或行列表')
    rows = sequence(raw_rows, '留出行', 0, MAX_POOL_ROWS)
    vectors = set()
    for position, raw_row in enumerate(rows, start=1):
        mapping(raw_row, f'留出行 {position}')
        features = raw_row.get('features')
        if features is None:
            continue
        width = graph_width
        if width is None and isinstance(features, list):
            width = len(features)
        normalized = _feature_vector(features, width, f'留出行 {position} 特征')
        if normalized is not None:
            vectors.add(tuple(normalized))
    return rows, vectors


def _parse_cohort_floors(body):
    floors = {}
    raw = _first_present(body, 'cohort_min_rows', 'cohort_floor_rows', 'group_min_rows',
                         'min_rows_per_cohort')
    if isinstance(raw, dict):
        for cohort, value in raw.items():
            cohort_key = key(cohort, '每群最低行数的群体')
            floors[cohort_key] = integer(value, f'群体 {cohort_key} 最低行数', 0, MAX_POOL_ROWS)
    elif isinstance(raw, list):
        for index, item in enumerate(raw, start=1):
            mapping(item, f'每群最低行数项 {index}')
            cohort_key = key(item.get('cohort'), f'每群最低行数项 {index} 群体')
            floors[cohort_key] = integer(item.get('min_rows', item.get('min_cohort_rows')),
                                         f'群体 {cohort_key} 最低行数', 0, MAX_POOL_ROWS)
    elif raw is not None:
        raise Rejected('cohort_min_rows 必须是群体到行数的对象或列表')
    default = body.get('default_cohort_min_rows')
    if default is not None:
        default_value = integer(default, '默认每群最低行数', 0, MAX_POOL_ROWS)
        for cohort in {req_cohort for req_cohort in _requirement_cohorts(body)}:
            floors[cohort] = max(floors.get(cohort, 0), default_value)
    return floors


def _raw_requirements(body):
    raw = _first_present(body, 'requirements', 'constraints', 'tail_requirements',
                         'coverage_requirements', 'items')
    return raw or []


def _requirement_cohorts(body):
    cohorts = []
    for raw in _raw_requirements(body):
        if isinstance(raw, dict) and raw.get('cohort') is not None:
            cohorts.append(raw.get('cohort'))
    return cohorts


def _parse_requirements(body, floors):
    raw_requirements = sequence(_raw_requirements(body), '覆盖要求', 0, MAX_REQUIREMENTS)
    requirements = []
    seen_ids = set()
    for index, raw in enumerate(raw_requirements, start=1):
        mapping(raw, f'覆盖要求 {index}')
        req_id = key(raw.get('id') or raw.get('name') or f'req-{index}', f'覆盖要求 {index} ID')
        if req_id in seen_ids:
            raise Rejected(f'覆盖要求 ID 重复：{req_id}')
        seen_ids.add(req_id)
        cohort = key(raw.get('cohort', raw.get('group')), f'覆盖要求 {index} 群体')
        tensor_name_value = _first_present(raw, 'tensor', 'tensor_name', 'target',
                                           'intermediate_tensor')
        tensor = key(tensor_name_value, f'覆盖要求 {index} 中间张量')
        sign = normalize_sign(raw.get('sign', raw.get('tail', raw.get('direction', POSITIVE))))
        if sign not in (POSITIVE, NEGATIVE):
            raise Rejected(f'覆盖要求 {req_id} 的 sign 须为 positive 或 negative')
        depth = integer(raw.get('depth', raw.get('rank_depth', raw.get('depth_rank'))),
                        f'要求 {req_id} 尾部排名深度', 1, MAX_POOL_ROWS)
        min_hits = integer(raw.get('min_hits', raw.get('hits', raw.get('at_least_hits'))),
                           f'要求 {req_id} 至少命中行数', 1, MAX_POOL_ROWS)
        item_floor = raw.get('min_cohort_rows', raw.get('cohort_min_rows',
                                                        raw.get('min_rows_per_cohort', 0)))
        min_cohort_rows = integer(item_floor, f'要求 {req_id} 每群最低行数', 0, MAX_POOL_ROWS)
        floors[cohort] = max(floors.get(cohort, 0), min_cohort_rows)
        requirements.append({'id': req_id, 'cohort': cohort, 'tensor': tensor,
                             'sign': sign, 'depth': depth, 'min_hits': min_hits,
                             'min_cohort_rows': min_cohort_rows})
    return requirements


def _parse_exclude_ids(body):
    raw = body.get('exclude_ids') or []
    if not isinstance(raw, list):
        raise Rejected('exclude_ids 必须是行 ID 列表')
    return {key(item, '排除行 ID') for item in raw}


def _parse_observations(body):
    raw = body.get('observations')
    if raw is None:
        return {}
    mapping(raw, '逐行实测张量')
    return {key(row_id, '实测行 ID'): _tensor_map(tensors, f'实测行 {row_id}')
            for row_id, tensors in raw.items()}


def _first_present(mapping_value, *names):
    for name in names:
        if name in mapping_value and mapping_value[name] is not None:
            return mapping_value[name]
    return None


def _prepare(request):
    mapping(request, '挑选请求')
    max_rows = integer(_first_present(request, 'max_rows', 'budget', 'max_rows_to_send',
                                     'max_send_rows', 'row_budget'),
                      '最多可送的行数', 0, MAX_POOL_ROWS)

    graph_body = request.get('graph')
    graph = normalize_graph(graph_body) if isinstance(graph_body, dict) else None
    graph_tensors = {'in', *(node['key'] for node in graph['nodes'])} if graph else None
    graph_width = graph['input_width'] if graph else None

    candidates_raw = _first_present(request, 'candidates', 'candidate_set', 'candidate_pool', 'pool')
    if candidates_raw is None:
        raise Rejected('缺少候选标定集 candidates')
    pool, pool_width = _parse_candidates(candidates_raw, graph_width)
    width = graph_width or pool_width

    _, holdout_vectors = _parse_holdout(
        _first_present(request, 'holdout', 'held_out', 'holdout_set', 'reserved'), width)
    exclude_ids = _parse_exclude_ids(request)
    observations = _parse_observations(request)
    floors = _parse_cohort_floors(request)
    requirements = _parse_requirements(request, floors)

    # Resolve per-row observations.
    obs_by_id = {}
    for row in pool:
        tensors = dict(row['tensors'])
        if row['id'] in observations:
            tensors.update(observations[row['id']])
        if not tensors and graph is not None:
            if row['features'] is None:
                raise Rejected(f'候选行 {row["id"]} 缺少 features，无法经图计算中间张量')
            tensors = walk(graph, row['features'])
        obs_by_id[row['id']] = tensors

    # A tensor name that the fixed graph never produces is a request contract
    # error rather than a semantic coverage conflict.
    if graph_tensors is not None:
        for req in requirements:
            if req['tensor'] not in graph_tensors:
                raise Rejected(
                    f'要求 {req["id"]} 指定的中间张量 {req["tensor"]} 不在图 '
                    f'{graph["title"]} 的张量中：{", ".join(sorted(graph_tensors))}')

    # Held-out / explicit exclusions never participate.
    eligible, excluded = [], []
    for row in pool:
        reason = None
        if row['id'] in exclude_ids:
            reason = 'explicit_id'
        elif row['features'] is not None and tuple(row['features']) in holdout_vectors:
            reason = 'holdout_vector'
        if reason:
            excluded.append({'id': row['id'], 'cohort': row['cohort'], 'reason': reason})
        else:
            eligible.append(row)

    title = request.get('title')
    if title is not None:
        title = key(str(title), '结果标题') if not str(title).strip() else str(title).strip()[:72]
    else:
        source_title = candidates_raw.get('title') if isinstance(candidates_raw, dict) else None
        title = (str(source_title).strip()[:72] if source_title else '') or '晶渡标定挑选集'

    return {'max_rows': max_rows, 'graph': graph, 'width': width, 'title': title,
            'pool': pool, 'eligible': eligible, 'excluded': excluded,
            'obs_by_id': obs_by_id, 'requirements': requirements, 'floors': floors}


# ---------------------------------------------------------------------------
# Analysis and evaluation
# ---------------------------------------------------------------------------

def _requirement_view(req, analysis, hit_ids=None):
    view = {key_name: req[key_name] for key_name in
            ('id', 'cohort', 'tensor', 'sign', 'depth', 'min_hits', 'min_cohort_rows')}
    view.update({
        'eligible_ranking_count': analysis['eligible_count'],
        'boundary_metric': analysis['boundary_metric'],
        'boundary_ties_included': analysis['tie_expanded'],
        'window_size': analysis['window_size'],
        'window_ids': analysis['window_ids'],
        'ranking': analysis['ranking'],
    })
    if hit_ids is not None:
        view['hit_ids'] = hit_ids
        view['hit_count'] = len(hit_ids)
        view['satisfied'] = len(hit_ids) >= req['min_hits']
    return view


def _evaluate(ctx, analyses, selected_ids):
    chosen = set(selected_ids)
    req_views = []
    for req, analysis in zip(ctx['requirements'], analyses):
        hit_ids = sorted(row_id for row_id in analysis['window_ids'] if row_id in chosen)
        req_views.append(_requirement_view(req, analysis, hit_ids))
    floor_views = []
    rows_by_cohort = {}
    for row in ctx['eligible']:
        rows_by_cohort.setdefault(row['cohort'], []).append(row['id'])
    for cohort, minimum in sorted(ctx['floors'].items()):
        cohort_ids = sorted(rows_by_cohort.get(cohort, []))
        hit_ids = [row_id for row_id in cohort_ids if row_id in chosen]
        floor_views.append({'cohort': cohort, 'min_rows': minimum,
                            'cohort_rows': len(cohort_ids), 'hit_ids': sorted(hit_ids),
                            'selected_count': len(hit_ids),
                            'satisfied': len(hit_ids) >= minimum})
    return req_views, floor_views


def _corpus_output(ctx, selected_ids):
    if not selected_ids:
        return None
    rows_by_id = {row['id']: row for row in ctx['eligible']}
    out_rows = []
    for row_id in selected_ids:
        row = rows_by_id[row_id]
        if row['features'] is None:
            return None
        out_rows.append({'id': row['id'], 'cohort': row['cohort'], 'features': list(row['features'])})
    width = ctx['width'] or len(out_rows[0]['features'])
    corpus = {'title': ctx['title'], 'role': 'fit', 'width': width, 'rows': out_rows}
    # Route through the same boundary normalization the HTTP /corpus entry uses
    # so the artifact is guaranteed acceptable to the existing fit pipeline.
    return catalog.normalize(corpus)


def _cohort_minimums(ctx, analyses, ordered_rows):
    """Per-cohort exact minima; cohorts are independent because every
    requirement and floor is attached to exactly one cohort and each row
    belongs to exactly one cohort."""
    result = []
    cohorts = sorted({req['cohort'] for req in ctx['requirements']} | set(ctx['floors']))
    for cohort in cohorts:
        grow = [row for row in ordered_rows if row['cohort'] == cohort]
        local_pos = {row['id']: i for i, row in enumerate(grow)}
        demands, masks, drivers = [], [], []
        for req, analysis in zip(ctx['requirements'], analyses):
            if req['cohort'] != cohort:
                continue
            demands.append(req['min_hits'])
            masks.append(sum(1 << local_pos[rid] for rid in analysis['window_ids']))
            drivers.append({'ref': req['id'], 'kind': 'tail',
                            'min_hits': req['min_hits'], 'window_size': analysis['window_size']})
        floor = ctx['floors'].get(cohort, 0)
        if floor > 0:
            demands.append(floor)
            masks.append(sum(1 << i for i in range(len(grow))))
            drivers.append({'ref': f'cohort:{cohort}', 'kind': 'cohort_floor', 'min_rows': floor})
        solved = optimal_lex(len(grow), demands, masks) if demands else (0, ())
        minimum, chosen = solved if solved else (len(grow), tuple(range(len(grow))))
        witness_ids = [grow[i]['id'] for i in chosen]
        result.append({'cohort': cohort, 'minimum_rows': minimum,
                       'floor': floor, 'candidate_rows': len(grow),
                       'drivers': drivers, 'witness_ids': witness_ids})
    return result


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

def select_calibration(request):
    """Select the lexicographically stable minimum calibration row set.

    Returns a JSON-serializable result dict.  ``feasible`` is True exactly when
    every coverage and budget constraint is satisfied; otherwise ``conflicts``
    carries verifiable coverage/budget conflicts and (for budget conflicts) a
    minimum-size witness that satisfies all coverage requirements.
    """
    ctx = _prepare(request)
    eligible = ctx['eligible']
    analyses = [rank_tail(
        ({'id': row['id'], 'cohort': row['cohort'], 'tensors': ctx['obs_by_id'][row['id']]}
         for row in eligible),
        req['cohort'], req['tensor'], req['sign'], req['depth'])
        for req in ctx['requirements']]

    ordered_rows = sorted(eligible, key=lambda row: row['id'])
    n = len(ordered_rows)

    pool_stats = {'candidate_rows': len(ctx['pool']),
                  'eligible_rows': n,
                  'excluded_rows': len(ctx['excluded'])}

    # --- Structural coverage conflicts are directly checkable -------------
    conflicts = []
    for req, analysis in zip(ctx['requirements'], analyses):
        if analysis['window_size'] < req['min_hits']:
            conflicts.append({
                'kind': WINDOW_SHORT_KIND,
                'message': (f'要求 {req["id"]}（{req["cohort"]} / {req["tensor"]} / '
                            f'{"正尾" if req["sign"] == POSITIVE else "负尾"}）深度 '
                            f'{req["depth"]} 的排名窗口仅 {analysis["window_size"]} 行，'
                            f'少于至少命中 {req["min_hits"]} 行'),
                'requirement_id': req['id'], 'cohort': req['cohort'],
                'tensor': req['tensor'], 'sign': req['sign'],
                'depth': req['depth'], 'boundary_metric': analysis['boundary_metric'],
                'eligible_ranking_count': analysis['eligible_count'],
                'window_size': analysis['window_size'],
                'min_hits': req['min_hits'],
                'deficit': req['min_hits'] - analysis['window_size'],
                'window_ids': analysis['window_ids']})
    rows_by_cohort = {}
    for row in eligible:
        rows_by_cohort.setdefault(row['cohort'], 0)
        rows_by_cohort[row['cohort']] += 1
    for cohort, minimum in sorted(ctx['floors'].items()):
        available = rows_by_cohort.get(cohort, 0)
        if minimum > available:
            conflicts.append({
                'kind': COHORT_SMALL_KIND,
                'message': f'群体 {cohort} 仅有 {available} 个可参与候选行，低于每群最低 {minimum} 行',
                'cohort': cohort, 'min_rows': minimum, 'available_rows': available,
                'deficit': minimum - available})

    req_views_unchecked = [_requirement_view(req, analysis)
                           for req, analysis in zip(ctx['requirements'], analyses)]

    if conflicts:
        return {'feasible': False, 'status': 'conflict', 'conflict_stage': 'coverage',
                'max_rows': ctx['max_rows'], 'pool': pool_stats,
                'excluded': ctx['excluded'], 'requirements': req_views_unchecked,
                'cohort_floors': [{'cohort': c, 'min_rows': m,
                                   'available_rows': rows_by_cohort.get(c, 0)}
                                  for c, m in sorted(ctx['floors'].items())],
                'selected_ids': [], 'selected_rows': [], 'corpus': None,
                'conflicts': conflicts}

    # --- Exact minimum by cohort decomposition ---------------------------
    # Every constraint is attached to exactly one cohort and each row belongs
    # to exactly one cohort, so the problem partitions by cohort: the global
    # optimum cardinality is the sum of the per-cohort optima, and the global
    # lexicographically smallest sorted-id set is the sorted merge of the
    # per-cohort lexicographically smallest optimum sets (verified against
    # exhaustive enumeration in tests/test_selection.py).
    cohort_minimums = _cohort_minimums(ctx, analyses, ordered_rows)
    minimum_rows = sum(item['minimum_rows'] for item in cohort_minimums)
    answer_ids = sorted(row_id for item in cohort_minimums for row_id in item['witness_ids'])
    answer_set = set(answer_ids)

    witness_req_views, witness_floor_views = _evaluate(ctx, analyses, answer_ids)
    witness = {'selected_ids': sorted(answer_ids), 'minimum_rows': minimum_rows,
               'requirements': witness_req_views, 'cohort_floors': witness_floor_views,
               'cohort_minimums': cohort_minimums}

    if minimum_rows <= ctx['max_rows']:
        req_views, floor_views = witness_req_views, witness_floor_views
        selected_rows = []
        for row_id in sorted(answer_set):
            row = next(item for item in ordered_rows if item['id'] == row_id)
            item = {'id': row['id'], 'cohort': row['cohort']}
            if row['features'] is not None:
                item['features'] = list(row['features'])
            selected_rows.append(item)
        corpus = _corpus_output(ctx, sorted(answer_ids))
        result = {
            'feasible': True, 'status': 'selected',
            'max_rows': ctx['max_rows'], 'budget_used': minimum_rows,
            'budget_slack': ctx['max_rows'] - minimum_rows,
            'minimum_rows': minimum_rows,
            'lexicographic_tiebreak': 'min (cardinality, sorted-id tuple) over candidate ids ascending',
            'selected_ids': sorted(answer_ids), 'selected_rows': selected_rows,
            'requirements': req_views, 'cohort_floors': floor_views,
            'cohort_minimums': cohort_minimums,
            'pool': pool_stats, 'excluded': ctx['excluded'],
            'corpus': corpus,
            'verification': {
                'optimal_cardinality': minimum_rows,
                'cohort_partition': 'constraints and rows partition by cohort; '
                                     'minimum is the sum of exact per-cohort minima',
                'cohort_minimum_total': minimum_rows,
                'all_requirements_satisfied': all(view['satisfied'] for view in req_views)
                                                 and all(view['satisfied'] for view in floor_views),
                'budget_satisfied': minimum_rows <= ctx['max_rows'],
                'each_row_counts_once_per_item': True,
            },
            'conflicts': [],
        }
        if corpus is None:
            result['fit_handoff_note'] = ('选中行缺少 features 或为空，无法生成图拟合语料；'
                                          '补齐候选特征与 graph 后可直接得到 corpus')
        return result

    budget_conflict = {
        'kind': BUDGET_KIND,
        'message': (f'全部覆盖要求最少需要 {minimum_rows} 行（各群体最低合计 '
                    f'{minimum_rows} 行），超过最多可送 {ctx["max_rows"]} 行，'
                    f'缺口 {minimum_rows - ctx["max_rows"]} 行；两个或多个群体的要求在预算下竞争'),
        'max_rows': ctx['max_rows'], 'minimum_rows_required': minimum_rows,
        'cohort_decomposition_total': minimum_rows,
        'deficit': minimum_rows - ctx['max_rows'],
        'cohort_minimums': cohort_minimums,
        'witness_ids': sorted(answer_ids),
        'witness': witness,
    }
    return {
        'feasible': False, 'status': 'conflict', 'conflict_stage': 'budget',
        'max_rows': ctx['max_rows'], 'minimum_rows_required': minimum_rows,
        'pool': pool_stats, 'excluded': ctx['excluded'],
        'requirements': [_requirement_view(req, analysis)
                         for req, analysis in zip(ctx['requirements'], analyses)],
        'cohort_floors': [{'cohort': view['cohort'], 'min_rows': view['min_rows'],
                           'available_rows': view.get('cohort_rows')}
                          for view in witness_floor_views],
        'selected_ids': [], 'selected_rows': [], 'corpus': None,
        'witness': witness,
        'conflicts': [budget_conflict],
    }


def evaluate_selection(request, selected_ids):
    """Re-evaluate any proposed id set against a normalized selection request.

    This is the independent复核 hook: callers can hand back a set (for example
    a manually adjusted batch) and receive per-item hit rows and satisfaction.
    """
    ctx = _prepare(request)
    analyses = [rank_tail(
        ({'id': row['id'], 'cohort': row['cohort'], 'tensors': ctx['obs_by_id'][row['id']]}
         for row in ctx['eligible']),
        req['cohort'], req['tensor'], req['sign'], req['depth'])
        for req in ctx['requirements']]
    req_views, floor_views = _evaluate(ctx, analyses, list(selected_ids))
    return {'feasible': all(v['satisfied'] for v in req_views)
                           and all(v['satisfied'] for v in floor_views)
                           and len(set(selected_ids)) <= ctx['max_rows'],
            'max_rows': ctx['max_rows'], 'selected_count': len(set(selected_ids)),
            'requirements': req_views, 'cohort_floors': floor_views,
            'excluded': ctx['excluded']}


def select_rows(candidates, max_rows, requirements, *, graph=None, holdout=None,
                cohort_min_rows=None, default_cohort_min_rows=None,
                exclude_ids=None, observations=None, title=None):
    """Keyword-friendly wrapper around :func:`select_calibration`."""
    request = {'candidates': candidates, 'max_rows': max_rows, 'requirements': requirements}
    for name, value in (('graph', graph), ('holdout', holdout),
                        ('cohort_min_rows', cohort_min_rows),
                        ('default_cohort_min_rows', default_cohort_min_rows),
                        ('exclude_ids', exclude_ids), ('observations', observations),
                        ('title', title)):
        if value is not None:
            request[name] = value
    return select_calibration(request)
