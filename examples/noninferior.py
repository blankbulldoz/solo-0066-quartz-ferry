"""Task r006 verification for the optional paired non-inferiority mode.

Two validation groups are exercised against a real HTTP server and SQLite:

1. 相反方向的成对翻转 (opposite-direction paired flips):
    - harmful direction: the candidate flips rows that the in-use plan gets
      right, on every device -> sufficient evidence that the lower one-sided
      bound is above the NI margin -> qualification ``rejected`` and the
      release channel refuses it (422);
    - beneficial direction (the negated paired differences): the in-use plan
      is the one flipping -> upper bound below the margin -> ``pass`` and the
      channel accepts the NI qualification.
    Also checks that a low-coverage specified cohort stays ``insufficient`` and
    that a fully evidenced rejection is preserved on re-read.

2. 一台高频设备的重复数据 (one high-frequency device with dozens of repeats):
    one device reports 36 rows while five other devices report four each.
    Replicating every row of the high-frequency device (once and four extra
    copies) leaves the device count, the device-equal-weighted increment and
    both one-sided bounds exactly unchanged; the naive row-pooled increment
    does move, proving that row replication is not evidence weight.

Run:  python3 -m examples.noninferior
Or:   python3 -m examples.walk ni
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.client import server
from examples.payloads import demo
from quartzferry.study import noninferior as ni
from quartzferry.web.service import Service

FLOAT_CLASS = '透射'
OTHER_CLASS = '散射'


def check(condition, description):
    if not condition:
        raise RuntimeError('非劣验证失败：' + description)
    print(f'  ✓ {description}', flush=True)


# ---------------------------------------------------------------------------
# Synthetic paired studies with exactly controlled per-row differences.
# A record is (row id, cohort, device, d) where d = candidate_flip - baseline_flip
# in {-1, 0, +1}; d=+1 means only the candidate flips (harmful direction).
# ---------------------------------------------------------------------------

def records_from_patterns(prefix, patterns, cohorts):
    """patterns: per-device list of row differences; cohorts: per-device cohort."""
    records = []
    for device_index, differences in enumerate(patterns):
        device = f'dev-{device_index + 1:02d}'
        cohort = cohorts[device_index]
        for row_index, difference in enumerate(differences):
            records.append({'rid': f'{prefix}-{device}-r{row_index + 1:02d}',
                            'cohort': cohort, 'device': device, 'd': difference})
    return records


def harmful_records(prefix='g1'):
    # Ten devices, four rows each.  Six "common" devices carry varied positive
    # increments and four "edge" devices all sit at +0.5 (zero between-device
    # spread), so both the overall scope and the edge cohort have enough
    # independent devices for a one-sided rejection.
    patterns = [
        [1, 1, 1, 0],  # dev-01 delta 0.75
        [1, 1, 0, 0],  # dev-02 delta 0.50
        [1, 1, 0, 0],  # dev-03 delta 0.50
        [1, 0, 0, 0],  # dev-04 delta 0.25
        [1, 1, 0, 0],  # dev-05 delta 0.50
        [1, 1, 1, 0],  # dev-06 delta 0.75
        [1, 1, 0, 0],  # dev-07 edge delta 0.50
        [1, 1, 0, 0],  # dev-08 edge delta 0.50
        [1, 1, 0, 0],  # dev-09 edge delta 0.50
        [1, 1, 0, 0],  # dev-10 edge delta 0.50
    ]
    cohorts = ['common'] * 6 + ['edge'] * 4
    return records_from_patterns(prefix, patterns, cohorts)


def negate_records(records, prefix):
    return [{'rid': r['rid'].replace('g1-', f'{prefix}-', 1) if r['rid'].startswith('g1-')
             else f'{prefix}-{r["rid"]}',
             'cohort': r['cohort'], 'device': r['device'], 'd': -r['d']} for r in records]


def high_frequency_records(repeats=1, prefix='g2'):
    """One 36-row high-frequency device (delta 0.5) plus five 4-row devices."""
    records = []
    base_hf = [{'rid': f'{prefix}-hf-r{i + 1:02d}', 'cohort': 'common',
                'device': 'hf-01', 'd': 1 if i < 18 else 0} for i in range(36)]
    for copy in range(repeats):
        for record in base_hf:
            rid = record['rid'] if copy == 0 else f'{record["rid"]}-cp{copy}'
            records.append({**record, 'rid': rid})
    others = [
        ('dev-a', [1, 1, 0, 0]),   # delta 0.50
        ('dev-b', [1, 0, 0, 0]),   # delta 0.25
        ('dev-c', [-1, 0, 0, 0]),  # delta -0.25
        ('dev-d', [1, 1, 1, 0]),   # delta 0.75
        ('dev-e', [0, 0, 0, 0]),   # delta 0.00
    ]
    for device, differences in others:
        for row_index, difference in enumerate(differences):
            records.append({'rid': f'{prefix}-{device}-r{row_index + 1:02d}',
                            'cohort': 'common', 'device': device, 'd': difference})
    return records


def build_study(plan_id, holdout_id, records, side):
    """Build a frozen-study-shaped artifact for one plan side."""
    rows = []
    flips = 0
    for index, record in enumerate(records):
        d = record['d']
        baseline_flip = d == -1   # baseline flips exactly when candidate is better
        candidate_flip = d == 1   # candidate flips exactly when it is worse
        flipped = baseline_flip if side == 'baseline' else candidate_flip
        flips += int(flipped)
        rows.append({
            'id': record['rid'], 'cohort': record['cohort'],
            'features': [0.10 + index * 0.0007, 0.2, 0.3],
            'float': [0.9, 0.1], 'int8': [0.9, 0.1],
            'float_class': FLOAT_CLASS,
            'int8_class': OTHER_CLASS if flipped else FLOAT_CLASS,
            'flipped': flipped, 'max_abs': 0.0, 'clipped': {},
        })
    return {'plan': plan_id, 'holdout': holdout_id,
            'overall': {'count': len(rows), 'flips': flips, 'max_abs': 0.0,
                        'mean_row_max': 0.0, 'clipped_values': 0},
            'cohorts': {}, 'rows': rows}


def seed_pair(service, plan_id, holdout_id, records):
    baseline = service.objects.put('study', build_study(plan_id, holdout_id, records, 'baseline'))
    candidate = service.objects.put('study', build_study(plan_id, holdout_id, records, 'candidate'))
    return baseline['id'], candidate['id']


def qualify_body(candidate_id, baseline_id, records, policy):
    return {'study': candidate_id, 'baseline_study': baseline_id,
            'devices': {record['rid']: record['device'] for record in records},
            'noninferiority': policy}


def overall_finding(qualification):
    return next(finding for finding in qualification['findings'] if finding['scope'] == 'overall')


def snapshot(qualification):
    finding = overall_finding(qualification)
    hf = next(device for device in qualification['devices'] if device['device'] == 'hf-01')
    return {key: finding[key] for key in ('device_count', 'row_count', 'delta', 'device_std',
                                          'standard_error', 'degrees_of_freedom', 'critical_value',
                                          'lower_bound', 'upper_bound', 'verdict', 'status')
            if key in finding} | {'qual_status': qualification['status'],
                                 'hf_rows': hf['rows'], 'hf_delta': hf['delta']}


def run_boundary_checks():
    """Direct pure-function checks of the three-way decision boundaries."""
    print('\n[边界] 直接调用设备等权分析核对判定规则', flush=True)

    def pairs(patterns):
        result = []
        for device_index, differences in enumerate(patterns):
            for row_index, d in enumerate(differences):
                result.append({'id': f'x-{device_index}-{row_index}', 'cohort': 'common',
                                'device': f'd{device_index}', 'float_class': FLOAT_CLASS,
                                'baseline_class': OTHER_CLASS if d == -1 else FLOAT_CLASS,
                                'candidate_class': OTHER_CLASS if d == 1 else FLOAT_CLASS,
                                'baseline_flipped': d == -1, 'candidate_flipped': d == 1,
                                'difference': d})
        return result

    equal_positive = pairs([[1, 0, 0, 0]] * 4)  # every device delta = 0.25, no spread
    at_margin = ni.scope_analysis('overall', '总体', equal_positive,
                                  ni.normalize_policy({'margin': 0.25, 'min_devices': 4}))
    check(at_margin['verdict'] == 'pass' and abs(at_margin['upper_bound'] - 0.25) < 1e-12,
          'Δ 与上界恰好等于非劣界时按“不超过”判通过')

    beyond = ni.scope_analysis('overall', '总体', pairs([[1, 1, 0, 0]] * 4),
                               ni.normalize_policy({'margin': 0.25, 'min_devices': 4}))
    check(beyond['verdict'] == 'rejected' and beyond['lower_bound'] > 0.25,
          '所有设备增量 0.5、下界仍高于界时判退回')

    varied = pairs([[1, 1, 0, 0], [1, 0, 0, 0], [-1, 0, 0, 0],
                    [1, 1, 1, 0], [0, 0, 0, 0], [1, 1, 0, 0]])
    stats = ni.scope_analysis('overall', '总体', varied,
                              ni.normalize_policy({'margin': 1.0, 'min_devices': 6}))
    mid_margin = (stats['lower_bound'] + stats['upper_bound']) / 2
    straddle = ni.scope_analysis('overall', '总体', varied,
                                 ni.normalize_policy({'margin': mid_margin, 'min_devices': 6}))
    check(straddle['verdict'] == 'insufficient' and straddle['reason'] == ni.REASON_STRADDLE,
          '置信区间横跨非劣界时判待补')

    low_coverage = ni.scope_analysis('overall', '总体', varied,
                                    ni.normalize_policy({'margin': 0.1, 'min_devices': 10}))
    check(low_coverage['verdict'] == 'insufficient' and low_coverage['reason'] == ni.REASON_COVERAGE
          and low_coverage['device_count'] == 6,
          '独立设备数低于下限即使点估计有利也保持待补')


def run_verification():
    print('=' * 78)
    print('成对非劣模式验证：设备等权 · 单侧 t 界 · 行配对')
    print('=' * 78, flush=True)

    with TemporaryDirectory(prefix='qf-ni-verify-') as directory:
        db_path = Path(directory) / 'ni-verify.sqlite3'
        service = Service(db_path)

        # Real graph / corpora / compiled plan supply a valid release contract;
        # the two paired studies below are frozen artifacts with controlled rows.
        demo_body = demo()
        graph_id = service.graph(demo_body['graph'])['id']
        fit_corpus_id = service.corpus(demo_body['fit'])['id']
        holdout_id = service.corpus(demo_body['holdout'])['id']
        fitted = service.fit({'graph': graph_id, 'corpus': fit_corpus_id, 'percentile': 100})
        plan_id = service.plan({'graph': graph_id, 'fit': fitted['id']})['id']

        with server(str(db_path)) as client:
            # ------------------------------------------------------------------
            # Group 1a: harmful opposite-direction paired flips -> rejected.
            # ------------------------------------------------------------------
            print('\n[验证组 1] 相反方向的成对翻转', flush=True)
            harmful = harmful_records()
            base_id, cand_id = seed_pair(service, plan_id, holdout_id, harmful)
            policy = {'margin': 0.10, 'confidence': 0.95, 'min_devices': 6,
                      'cohorts': [{'cohort': 'edge', 'margin': 0.20, 'confidence': 0.95,
                                   'min_devices': 2}]}
            rejected_q = client.send('qualify', qualify_body(cand_id, base_id, harmful, policy))
            overall = overall_finding(rejected_q)
            edge = next(f for f in rejected_q['findings'] if f['scope'] == 'cohort')
            print(f"  有害方向总体: D={overall['device_count']} 行={overall['row_count']} "
                  f"Δ={overall['delta']:.4f} L={overall['lower_bound']:.4f} "
                  f"U={overall['upper_bound']:.4f} margin={overall['margin']} "
                  f"结论={overall['verdict']}", flush=True)
            print(f"  edge 群体: D={edge['device_count']} Δ={edge['delta']:.4f} "
                  f"L={edge['lower_bound']:.4f} U={edge['upper_bound']:.4f} "
                  f"结论={edge['verdict']}", flush=True)
            check(rejected_q['mode'] == 'paired_noninferior', '资格记录标记为成对非劣模式')
            check(rejected_q['status'] == 'rejected', '有害方向且下界超界 -> 汇总退回')
            check(overall['device_count'] == 10 and overall['row_count'] == 40,
                  '总体设备分母为 10、行分母为 40')
            check(overall['verdict'] == 'rejected' and overall['lower_bound'] > 0.10,
                  '总体 95% 单侧下界高于非劣界 0.10 -> 退回')
            check(edge['verdict'] == 'rejected' and edge['name'] == 'edge'
                  and edge['device_count'] == 4 and edge['lower_bound'] > 0.20,
                  '指定群体 edge（4 台设备、增量一致）下界高于群体界 0.20 -> 退回')
            check(len(rejected_q['pairs']) == 40 and rejected_q['pairs'][0]['difference'] in (-1, 0, 1),
                  '结果保留 40 行两计划同行对照')

            blocked = client.send('activate',
                                  {'name': 'ni-gate-reject', 'expected_revision': 0,
                                   'qualification': rejected_q['id']}, status=422)
            check('未获放行' in blocked.get('error', ''), '发布通道拒绝退回的 NI 资格 (HTTP 422)')

            reread = client.send(f"qualification/{rejected_q['id']}")
            check(reread['status'] == 'rejected' and len(reread['findings']) == 2,
                  '已封存的充分退回证据重新读取仍为退回（保留不降级）')

            # ------------------------------------------------------------------
            # Group 1b: beneficial opposite direction -> pass + channel open.
            # ------------------------------------------------------------------
            beneficial = negate_records(harmful, 'g1b')
            base_b, cand_b = seed_pair(service, plan_id, holdout_id, beneficial)
            passed_q = client.send('qualify', qualify_body(cand_b, base_b, beneficial, policy))
            overall_b = overall_finding(passed_q)
            print(f"  有利方向总体: D={overall_b['device_count']} Δ={overall_b['delta']:.4f} "
                  f"L={overall_b['lower_bound']:.4f} U={overall_b['upper_bound']:.4f} "
                  f"结论={overall_b['verdict']}", flush=True)
            check(passed_q['status'] == 'pass', '翻转方向反转后候选不劣于在用 -> 通过')
            check(overall_b['verdict'] == 'pass' and overall_b['upper_bound'] <= 0.10,
                  '有利方向上置信界不超过非劣界 -> 满足通过条件')
            activated = client.send('activate',
                                    {'name': 'ni-gate-pass', 'expected_revision': 0,
                                     'qualification': passed_q['id']})
            check(activated['revision'] == 1 and activated['qualification'] == passed_q['id'],
                  '发布通道接受通过的 NI 资格并追加 v1')
            history = client.send('berths/ni-gate-pass')
            check(history[0]['qualification'] == passed_q['id'], '通道历史固定到该通过资格')

            # ------------------------------------------------------------------
            # Group 1c: low-coverage cohort stays pending, overall pass remains.
            # ------------------------------------------------------------------
            low_policy = {'margin': 0.10, 'confidence': 0.95, 'min_devices': 6,
                          'cohorts': [{'cohort': 'edge', 'margin': 0.20, 'min_devices': 5}]}
            low_q = client.send('qualify', qualify_body(cand_b, base_b, beneficial, low_policy))
            edge_low = next(f for f in low_q['findings'] if f['name'] == 'edge')
            check(low_q['status'] == 'insufficient',
                  '低覆盖群体证据不足时汇总为待补（即使总体已通过）')
            check(edge_low['verdict'] == 'insufficient'
                  and edge_low['reason'] == ni.REASON_COVERAGE
                  and edge_low['device_count'] == 4 and edge_low['min_devices'] == 5,
                  'edge 群体 D=4 < 下限 5，保持待补并给出设备分母')

            # ------------------------------------------------------------------
            # Group 2: high-frequency device duplication is weight-invariant.
            # ------------------------------------------------------------------
            print('\n[验证组 2] 一台高频设备的重复数据', flush=True)
            ni_policy = {'margin': 0.70, 'confidence': 0.95, 'min_devices': 6}

            base_hf_records = high_frequency_records(repeats=1)
            b_hf, c_hf = seed_pair(service, plan_id, holdout_id, base_hf_records)
            hf_q = client.send('qualify', qualify_body(c_hf, b_hf, base_hf_records, ni_policy))
            base_snap = snapshot(hf_q)
            print(f"  原始批次: 设备 D={base_snap['device_count']} 行 N={base_snap['row_count']} "
                  f"hf 行={base_snap['hf_rows']} (δ={base_snap['hf_delta']:.3f})", flush=True)
            print(f"            Δ={base_snap['delta']:.6f} SE={base_snap['standard_error']:.6f} "
                  f"L={base_snap['lower_bound']:.6f} U={base_snap['upper_bound']:.6f} "
                  f"t={base_snap['critical_value']:.4f} 结论={base_snap['qual_status']}", flush=True)
            check(hf_q['status'] == 'pass', '高频场景原始批次在宽界下通过')
            check(base_snap['device_count'] == 6 and base_snap['row_count'] == 56
                  and base_snap['hf_rows'] == 36, '基线：6 台设备、56 行，hf-01 占 36 行')

            for repeats, expected_rows, label in ((2, 92, '复制该设备全部行一次'),
                                                  (5, 200, '该设备行共复制到 5 份')):
                dup_records = high_frequency_records(repeats=repeats)
                b_dup, c_dup = seed_pair(service, plan_id, holdout_id, dup_records)
                dup_q = client.send('qualify', qualify_body(c_dup, b_dup, dup_records, ni_policy))
                dup_snap = snapshot(dup_q)
                print(f"  {label}: 设备 D={dup_snap['device_count']} 行 N={dup_snap['row_count']} "
                      f"hf 行={dup_snap['hf_rows']} (δ={dup_snap['hf_delta']:.3f})", flush=True)
                print(f"            Δ={dup_snap['delta']:.6f} SE={dup_snap['standard_error']:.6f} "
                      f"L={dup_snap['lower_bound']:.6f} U={dup_snap['upper_bound']:.6f} "
                      f"结论={dup_snap['qual_status']}", flush=True)
                check(dup_snap['device_count'] == 6, f'{label}后独立设备数仍为 6')
                check(dup_snap['row_count'] == expected_rows, f'{label}后总行数为 {expected_rows}')
                check(dup_snap['hf_rows'] == 36 * repeats, f'{label}后 hf-01 行数为 {36 * repeats}')
                for key in ('delta', 'device_std', 'standard_error', 'critical_value',
                            'lower_bound', 'upper_bound'):
                    check(abs(base_snap[key] - dup_snap[key]) < 1e-12,
                          f'{label}后 {key} 与复制前完全一致')
                check(dup_snap['qual_status'] == base_snap['qual_status'],
                      f'{label}后结论不变（{dup_snap["qual_status"]}）')

            # Contrast with the naive row-pooled increment, which DOES move.
            pooled_base = sum(p['difference'] for p in hf_q['pairs']) / len(hf_q['pairs'])
            dup2_records = high_frequency_records(repeats=2)
            b_dup2, c_dup2 = seed_pair(service, plan_id, holdout_id, dup2_records)
            dup2_q = client.send('qualify', qualify_body(c_dup2, b_dup2, dup2_records, ni_policy))
            pooled_dup = sum(p['difference'] for p in dup2_q['pairs']) / len(dup2_q['pairs'])
            print(f"  对照：按行 pooled 增量 {pooled_base:.4f} -> 复制后 {pooled_dup:.4f} "
                  f"（向高频设备 δ=0.50 移动）；设备等权 Δ 始终为 {base_snap['delta']:.4f}", flush=True)
            check(abs(pooled_base - pooled_dup) > 1e-9,
                  '行加权口径会被高频复制改变，反衬设备等权口径的稳定性')

    run_boundary_checks()

    print('\n' + '-' * 78)
    print('区间口径与假设（已随每份 NI 资格的 methodology 字段封存）：')
    print('  * ' + ni.METHODOLOGY['independent_unit'])
    print('  * ' + ni.METHODOLOGY['interval'])
    for assumption in ni.METHODOLOGY['assumptions']:
        print('  - ' + assumption)
    print('  * ' + ni.METHODOLOGY['replication'])
    print('-' * 78)
    return ('成对非劣验证全部通过：反向有害翻转判退回且通道拒绝，反向有利翻转判通过且'
            '通道开放；低覆盖群体待补、充分退回保留；高频设备整设备复制行不改变任何'
            '设备等权统计量，证据重量只由独立设备数决定')


def main():
    print(run_verification())


if __name__ == '__main__':
    main()
