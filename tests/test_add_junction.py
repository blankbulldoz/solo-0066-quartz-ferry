"""跨尺度 Add 数值核验的 unittest 包装。

直接运行：``python3 tests/test_add_junction.py``
或从仓库根目录：``python3 -m unittest discover -s tests -v``
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples import add_verify as av  # noqa: E402


class AddJunctionVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        av.table_self_check()
        cls.graph, cls.plan, cls.holdout = av.build_fixture()

    def test_case_table_is_independently_recomputable(self):
        """表内手算预期必须与 Fraction 精确 oracle 逐项一致。"""
        for case in av.JUNCTION_CASES:
            expectation = av.junction_expectation(case)
            self.assertEqual(expectation.one_clipped, case.join_one, case.cid)
            self.assertEqual(expectation.naive_clipped, case.join_naive, case.cid)
            self.assertEqual(expectation.one_clip_count, case.clipped, case.cid)

    def test_all_cases_match_real_probe_trace_tensor_by_tensor(self):
        """真实 compile_plan + study.probe.probe 的 trace 与独立规格重放一致。"""
        battery = av.run_battery(self.graph, self.plan, self.holdout, verbose=False)
        failures = battery.failures()
        self.assertEqual([], [(r.case.cid, r.mismatch.location() if r.mismatch else None,
                               r.mismatch.expected if r.mismatch else None,
                               r.mismatch.actual if r.mismatch else None) for r in failures])

    def test_required_scenario_families_are_covered(self):
        categories = ' '.join(case.category for case in av.JUNCTION_CASES)
        for keyword in ('正半步', '负半步', '相消', '边界'):
            self.assertIn(keyword, categories)
        self.assertGreaterEqual(sum(case.clipped for case in av.JUNCTION_CASES), 2)

    def test_discriminator_orders_differ_but_argmax_agrees(self):
        """区分用例：两种舍入次序在 join 整数上不同，下游 argmax 完全一致。"""
        result = av.evaluate_case(av.DISCRIMINATOR, self.graph, self.plan, self.holdout)
        self.assertIsNone(result.mismatch)
        expectation = result.expectation
        self.assertNotEqual(expectation.one_clipped, expectation.naive_clipped)
        self.assertEqual((result.expectation.one_clipped, result.expectation.naive_clipped), (3, 4))
        self.assertEqual(result.argmax_one, result.argmax_naive)
        self.assertEqual(result.argmax_one, 0)
        labels = self.graph['labels']
        self.assertEqual(labels[result.argmax_one], '甲类')

    def test_mutation_to_separate_rounding_is_localized_at_join(self):
        """错误次序内核必须被核验器在 join[0] 首次失配处捕获（3 vs 4）。"""
        mutation = av.run_mutation_check(self.graph, self.plan, self.holdout, verbose=False)
        self.assertTrue(mutation.detected, msg=f'变异未被定位：{mutation.mismatch}')
        self.assertIsNotNone(mutation.mismatch)
        self.assertEqual(mutation.mismatch.key, 'join')
        self.assertEqual(mutation.mismatch.channel, 0)
        self.assertEqual((mutation.mismatch.expected, mutation.mismatch.actual), (3, 4))
        self.assertEqual(mutation.mutated_join, [4])

    def test_http_probe_entry_audits_demo_graph(self):
        """沿真实 HTTP 探针入口审计琥珀残差图 12 条留出样本。"""
        audit = av.run_http_track(verbose=False)
        self.assertEqual(audit.rows_audited, 12)
        self.assertEqual(audit.tensor_count, 7)
        self.assertTrue(audit.entry_consistent)
        self.assertEqual(audit.mismatches, [])
        # 基线合成数据中至少存在一组真实的次序分歧通道
        self.assertGreaterEqual(len(audit.discriminating), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
