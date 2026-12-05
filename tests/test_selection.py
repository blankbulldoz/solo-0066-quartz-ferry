"""Tests for the Quartz Ferry calibration row selection entry.

Run from the repository root::

    python3 -m unittest discover -s tests -v

The solver is an exact branch-and-bound implementation; the randomized tests
cross-check it against an independent exhaustive subset enumeration.
"""

import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.selection_demo import (  # noqa: E402
    EXPECTED_SELECTED,
    build_request,
    run_demo,
)
from examples.client import server  # noqa: E402
from quartzferry.calibration import select_calibration as top_level_select  # noqa: E402
from quartzferry.selection import (  # noqa: E402
    evaluate_selection,
    rank_tail,
    select_calibration,
    select_rows,
)
from quartzferry.selection.solver import optimal_lex  # noqa: E402


def brute_force_lex(n, demands, masks):
    """Independent oracle: enumerate subsets by size and lex tuple."""
    m = len(demands)
    lower = max(demands, default=0)
    for size in range(lower, n + 1):
        best = None
        for combo in combinations(range(n), size):
            ok = True
            for j, demand in enumerate(demands):
                count = sum(1 for i in combo if (masks[j] >> i) & 1)
                if count < demand:
                    ok = False
                    break
            if ok and (best is None or combo < best):
                best = combo
        if best is not None:
            return size, best
    return None


class RankingContractTests(unittest.TestCase):
    def test_boundary_ties_included_and_sign_exclusion(self):
        rows = [
            {'id': 'a', 'cohort': 'g', 'tensors': {'t': [1.0, 5.0]}},
            {'id': 'b', 'cohort': 'g', 'tensors': {'t': [4.0]}},
            {'id': 'c', 'cohort': 'g', 'tensors': {'t': [4.0, -9.0]}},
            {'id': 'd', 'cohort': 'g', 'tensors': {'t': [-2.0, 0.0]}},
            {'id': 'e', 'cohort': 'other', 'tensors': {'t': [99.0]}},
            {'id': 'f', 'cohort': 'g', 'tensors': {'t': [0.0]}},
        ]
        positive = rank_tail(rows, 'g', 't', 'positive', 2)
        self.assertEqual(positive['eligible_count'], 3)  # a, b, c only
        self.assertEqual(positive['boundary_metric'], 4.0)
        self.assertEqual(positive['window_ids'], ['a', 'b', 'c'])
        self.assertTrue(positive['tie_expanded'])
        ranks = {item['id']: item['rank'] for item in positive['ranking']}
        self.assertEqual(ranks['a'], 1)
        self.assertEqual(ranks['b'], 2)
        self.assertEqual(ranks['c'], 2)  # tied boundary shares rank

        negative = rank_tail(rows, 'g', 't', 'negative', 1)
        self.assertEqual(negative['window_ids'], ['c'])
        self.assertEqual(negative['boundary_metric'], -9.0)

        all_positive = rank_tail(rows, 'g', 't', 'positive', 10)
        self.assertEqual(set(all_positive['window_ids']), {'a', 'b', 'c'})
        self.assertFalse(all_positive['tie_expanded'])

    def test_alias_sign_and_direct_observations(self):
        request = {
            'max_rows': 10,
            'candidates': [
                {'id': 'x1', 'cohort': 'g', 'tensors': {'deep': [0.1, 7.0]}},
                {'id': 'x2', 'cohort': 'g', 'tensors': {'deep': [-8.0]}},
            ],
            'requirements': [
                {'id': 'r1', 'cohort': 'g', 'tensor': 'deep', 'tail': '负尾',
                 'depth': 1, 'min_hits': 1},
            ],
        }
        result = top_level_select(request)
        self.assertTrue(result['feasible'], result.get('conflicts'))
        self.assertEqual(result['selected_ids'], ['x2'])
        self.assertEqual(result['requirements'][0]['sign'], 'negative')
        self.assertEqual(result['requirements'][0]['hit_ids'], ['x2'])

    def test_lex_smallest_pair_from_tied_window(self):
        # W = {a,b,c} all share the boundary score; need 2 hits -> the
        # lexicographically smallest minimum set is the pair (a, b).
        request = {
            'max_rows': 5,
            'candidates': [
                {'id': 'c', 'cohort': 'g', 'tensors': {'t': [3.0]}},
                {'id': 'a', 'cohort': 'g', 'tensors': {'t': [3.0]}},
                {'id': 'b', 'cohort': 'g', 'tensors': {'t': [3.0]}},
            ],
            'requirements': [
                {'id': 'r1', 'cohort': 'g', 'tensor': 't', 'sign': 'positive',
                 'depth': 1, 'min_hits': 2},
            ],
        }
        result = select_rows(request['candidates'], 5, request['requirements'])
        self.assertTrue(result['feasible'])
        self.assertEqual(result['minimum_rows'], 2)
        self.assertEqual(result['selected_ids'], ['a', 'b'])

    def test_input_order_does_not_change_answer(self):
        request = build_request(6)
        first = select_calibration(request)
        shuffled = json.loads(json.dumps(request))
        rng = random.Random(20261205)
        rng.shuffle(shuffled['candidates']['rows'])
        rng.shuffle(shuffled['holdout']['rows'])
        second = select_calibration(shuffled)
        self.assertEqual(first['selected_ids'], second['selected_ids'])
        self.assertEqual([v['hit_ids'] for v in first['requirements']],
                         [v['hit_ids'] for v in second['requirements']])


class SolverDifferentialTests(unittest.TestCase):
    def test_solver_matches_bruteforce_random_masks(self):
        rng = random.Random(424242)
        for instance in range(200):
            n = rng.randint(1, 10)
            m = rng.randint(1, 5)
            demands, masks = [], []
            for _ in range(m):
                demand = rng.randint(1, 3)
                mask = 0
                for i in range(n):
                    if rng.random() < 0.55:
                        mask |= 1 << i
                if mask == 0:
                    mask = 1  # at least one eligible row
                demands.append(demand)
                masks.append(mask)
            oracle = brute_force_lex(n, demands, masks)
            solved = optimal_lex(n, demands, masks)
            if oracle is None:
                self.assertIsNone(solved, f'instance {instance}: solver should fail')
                continue
            self.assertIsNotNone(solved, f'instance {instance}: solver failed')
            self.assertEqual(solved[0], oracle[0], f'cardinality mismatch instance {instance}')
            self.assertEqual(solved[1], oracle[1], f'lex tuple mismatch instance {instance}')

    def test_end_to_end_random_instances_vs_enumeration(self):
        rng = random.Random(777)
        for instance in range(120):
            n = rng.randint(2, 10)
            ids = [f'row-{i:02d}' for i in range(n)]
            cohorts = [rng.choice(['alpha', 'beta']) for _ in range(n)]
            rows = []
            for rid, cohort in zip(ids, cohorts):
                rows.append({'id': rid, 'cohort': cohort,
                             'tensors': {'ta': [rng.choice([-3, -1.5, 0, 1.5, 3,
                                                            rng.uniform(-4, 4)])],
                                         'tb': [rng.choice([-2, 0, 2, rng.uniform(-5, 5)])]}})
            reqs = []
            for j in range(rng.randint(1, 4)):
                reqs.append({'id': f'q{j}', 'cohort': rng.choice(['alpha', 'beta']),
                             'tensor': rng.choice(['ta', 'tb']),
                             'sign': rng.choice(['positive', 'negative']),
                             'depth': rng.randint(1, 3),
                             'min_hits': rng.randint(1, 2)})
            request = {'max_rows': n, 'candidates': rows, 'requirements': reqs}
            result = select_calibration(request)
            if not result['feasible']:
                # Only structural window/cohort shortfalls are possible with
                # budget == n; every such conflict must be independently real.
                for conflict in result['conflicts']:
                    if conflict['kind'] == 'tail_window_short':
                        self.assertLess(conflict['window_size'], conflict['min_hits'])
                    elif conflict['kind'] == 'cohort_too_small':
                        self.assertLess(conflict['available_rows'], conflict['min_rows'])
                continue
            # Build the exhaustive oracle from the reported windows/floors.
            index = {rid: i for i, rid in enumerate(ids)}
            demands, masks = [], []
            for view in result['requirements']:
                demands.append(view['min_hits'])
                masks.append(sum(1 << index[rid] for rid in view['window_ids']))
            for floor in result['cohort_floors']:
                demands.append(floor['min_rows'])
                masks.append(sum(1 << index[rid] for rid, c in zip(ids, cohorts)
                                 if c == floor['cohort']))
            oracle = brute_force_lex(n, demands, masks)
            self.assertIsNotNone(oracle, f'instance {instance}: oracle found none')
            self.assertEqual(result['minimum_rows'], oracle[0], f'instance {instance}')
            expected_ids = [ids[i] for i in oracle[1]]
            self.assertEqual(result['selected_ids'], expected_ids,
                             f'instance {instance}: {result["selected_ids"]} != {expected_ids}')
            # Every reported hit is consistent with the delivered set.
            check = evaluate_selection(request, result['selected_ids'])
            self.assertTrue(check['feasible'])


class ScenarioAndConflictTests(unittest.TestCase):
    def test_constructed_scenario_canonical_answer(self):
        result = select_calibration(build_request(max_rows=6))
        self.assertTrue(result['feasible'], result.get('conflicts'))
        self.assertEqual(result['selected_ids'], EXPECTED_SELECTED)
        by_id = {v['id']: v for v in result['requirements']}
        self.assertEqual(by_id['ember-vein-pos']['hit_ids'],
                         ['ember-01', 'ember-02', 'ember-03'])
        self.assertEqual(by_id['ember-core-pos']['hit_ids'], ['ember-01'])
        self.assertEqual(by_id['tide-vein-neg']['hit_ids'],
                         ['tide-01', 'tide-02', 'tide-03'])
        # The ordinary-input deep-tail row is present and shares two items.
        self.assertIn('ember-01', result['selected_ids'])
        self.assertEqual(
            {v['id'] for v in result['requirements'] if 'ember-01' in v['hit_ids']},
            {'ember-vein-pos', 'ember-core-pos'})
        # Held-out vectors excluded, never ranked or selected.
        self.assertEqual({e['id'] for e in result['excluded']}, {'ember-05', 'tide-05'})
        self.assertNotIn('ember-05', result['selected_ids'])
        self.assertEqual(
            sum(item['minimum_rows'] for item in result['cohort_minimums']),
            result['minimum_rows'])
        # Corpus is directly acceptable to the fit pipeline.
        from quartzferry.precision.fit import fit
        from quartzferry.graph.model import normalize as normalize_graph
        fit_ranges = fit(normalize_graph(build_request(6)['graph']), result['corpus'], 100)
        self.assertEqual(fit_ranges['vein']['range'], 8.0)

    def test_budget_conflict_is_verifiable(self):
        request = build_request(max_rows=5)
        result = select_calibration(request)
        self.assertFalse(result['feasible'])
        budget = result['conflicts'][0]
        self.assertEqual(budget['kind'], 'budget')
        self.assertEqual(budget['minimum_rows_required'], 6)
        self.assertEqual(budget['deficit'], 1)
        self.assertEqual({c['cohort']: c['minimum_rows'] for c in budget['cohort_minimums']},
                         {'ember': 3, 'tide': 3})
        # The witness satisfies all coverage when evaluated without the budget.
        recheck = evaluate_selection({**request, 'max_rows': 6}, budget['witness_ids'])
        self.assertTrue(recheck['feasible'])
        self.assertEqual(budget['witness_ids'], EXPECTED_SELECTED)

    def test_structural_coverage_conflict(self):
        request = build_request(max_rows=6, ember_hits=5)
        result = select_calibration(request)
        self.assertFalse(result['feasible'])
        conflict = next(c for c in result['conflicts'] if c['kind'] == 'tail_window_short')
        self.assertEqual(conflict['window_size'], 3)
        self.assertEqual(conflict['min_hits'], 5)
        self.assertEqual(conflict['deficit'], 2)

    def test_relaxed_budget_allocation(self):
        result = select_calibration(build_request(max_rows=4, ember_floor=2, tide_floor=2))
        self.assertTrue(result['feasible'])
        self.assertEqual(result['selected_ids'],
                         ['ember-01', 'ember-02', 'tide-01', 'tide-02'])

    def test_demo_script_passes_all_assertions(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            payload = run_demo()
        self.assertTrue(payload['success']['feasible'])
        self.assertFalse(payload['budget_conflict']['feasible'])
        output = buffer.getvalue()
        self.assertIn('ember-01 是否进入输入正尾窗口：False', output)
        self.assertIn('演示全部断言通过', output)

    def test_shared_row_satisfies_two_items_without_double_count(self):
        request = {
            'max_rows': 3,
            'candidates': [
                {'id': 'shared', 'cohort': 'g', 'tensors': {'a': [9.0], 'b': [9.0]}},
                {'id': 'other', 'cohort': 'g', 'tensors': {'a': [1.0], 'b': [1.0]}},
            ],
            'requirements': [
                {'id': 'ra', 'cohort': 'g', 'tensor': 'a', 'sign': 'positive',
                 'depth': 1, 'min_hits': 1},
                {'id': 'rb', 'cohort': 'g', 'tensor': 'b', 'sign': 'positive',
                 'depth': 1, 'min_hits': 1},
            ],
        }
        result = select_calibration(request)
        self.assertEqual(result['minimum_rows'], 1)
        self.assertEqual(result['selected_ids'], ['shared'])
        for view in result['requirements']:
            self.assertEqual(view['hit_count'], 1)
            self.assertEqual(view['hit_ids'], ['shared'])


class HttpAndCliTests(unittest.TestCase):
    def test_http_endpoint_select_fit_and_conflict(self):
        scenario = build_request(6)
        with tempfile.TemporaryDirectory(prefix='qf-select-test-') as directory:
            db_path = str(Path(directory) / 'test.sqlite3')
            with server(db_path) as client:
                demo_request = client.send('select-demo')
                self.assertEqual(demo_request['max_rows'], 6)
                self.assertEqual(len(demo_request['requirements']), 3)
                html = client.send('/')
                self.assertIn('标定挑选', html)
                js = client.send('/quartz.js')
                self.assertIn('select-run', js)
                graph_id = client.send('graph', scenario['graph'])['id']
                request = {k: scenario[k] for k in
                           ('title', 'candidates', 'holdout', 'max_rows', 'requirements')}
                request['graph'] = graph_id
                result = client.send('select', request)
                self.assertTrue(result['feasible'], result.get('conflicts'))
                self.assertEqual(result['selected_ids'], EXPECTED_SELECTED)

                corpus_id = client.send('corpus', result['corpus'])['id']
                fitted = client.send('fit', {'graph': graph_id, 'corpus': corpus_id,
                                             'percentile': 100})
                self.assertEqual(fitted['ranges']['vein']['range'], 8.0)

                conflict = client.send('select', {**request, 'max_rows': 5})
                self.assertFalse(conflict['feasible'])
                self.assertEqual(conflict['conflicts'][0]['kind'], 'budget')

                registered = client.send('select', {**request, 'register_corpus': True})
                self.assertIn('corpus_id', registered)
                # Registered corpus id and graph id references also work.
                pool_id = client.send('corpus', scenario['candidates'])['id']
                via_ids = client.send('select', {**request, 'candidates': pool_id})
                self.assertEqual(via_ids['selected_ids'], EXPECTED_SELECTED)

    def test_cli_select_and_demo(self):
        with tempfile.TemporaryDirectory(prefix='qf-cli-') as directory:
            request_path = Path(directory) / 'request.json'
            output_path = Path(directory) / 'result.json'
            corpus_path = Path(directory) / 'corpus.json'
            request_path.write_text(json.dumps(build_request(6), ensure_ascii=False),
                                    encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, '-m', 'quartzferry.selection', 'select',
                 '--request', str(request_path), '--output', str(output_path),
                 '--corpus-out', str(corpus_path)],
                cwd=str(ROOT), capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(output_path.read_text(encoding='utf-8'))
            self.assertEqual(result['selected_ids'], EXPECTED_SELECTED)
            corpus = json.loads(corpus_path.read_text(encoding='utf-8'))
            self.assertEqual(corpus['role'], 'fit')
            self.assertEqual([row['id'] for row in corpus['rows']], EXPECTED_SELECTED)

            demo_proc = subprocess.run(
                [sys.executable, '-m', 'quartzferry.selection', 'demo'],
                cwd=str(ROOT), capture_output=True, text=True, timeout=180)
            self.assertEqual(demo_proc.returncode, 0, demo_proc.stderr)
            self.assertIn('演示全部断言通过', demo_proc.stdout)

    def test_invalid_request_returns_rejected(self):
        proc = subprocess.run(
            [sys.executable, '-m', 'quartzferry.selection', 'select',
             '--request', '/nonexistent/request.json'],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 1)
        self.assertIn('error', proc.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
