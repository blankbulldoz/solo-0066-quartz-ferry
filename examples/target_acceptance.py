"""Acceptance for the Jingdu A/B target adaptation and qualification entry.

Runs the complete r005 acceptance against a real same-origin HTTP instance:

* divergence scenario — both targets adapt to deterministic identities, the
  target executors produce fixed-holdout evidence, both qualifications pass,
  channels are activated and the frozen probe gives different A/B outputs;
* bias block — Target B's default lowering is rejected by the signed-16 bias
  constraint (structured blockers), while Target A executes the same inputs;
  the permitted B scale re-selection produces an executable remediated release;
* cohort block — the frozen stress cohort gives B evidence that breaches the
  cohort flip gate, so qualification is rejected and activation returns 422;
  A passes the identical gate.

Standalone execution additionally restarts a second server on the same SQLite
state and runs the on-disk release files through the ``quartzferry.targets``
CLI, proving the artifacts are standalone executable release pieces with
deterministic identities.

    python3 -m examples.target_acceptance
    python3 -m examples.walk targets
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from examples import target_payloads as payload
from examples.client import server
from quartzferry.targets.rounding import round_half_away, round_half_even
from quartzferry.targets.runtime import run_release

REPO_ROOT = Path(__file__).resolve().parent.parent


def need(condition, description):
    if not condition:
        raise RuntimeError(f'验收失败：{description}')


def semantic_checks():
    """Pin the two rounding conventions and the junction rules at the primitive level."""
    need(round_half_away(1, 2) == 1 and round_half_away(-1, 2) == -1,
         'A 约定应为半步远离零（含负数）')
    need(round_half_even(1, 2) == 0 and round_half_even(3, 2) == 2
         and round_half_even(-1, 2) == 0 and round_half_even(5, 2) == 2,
         'B 约定应为半步取偶数')
    need(round_half_away(2, 2) == 1 and round_half_even(2, 2) == 1, '非半步不应受舍入模式影响')
    # Minimal artifacts exercising the exact Add boundary rules at rational ties.
    def add_artifact(target, mode, side_scale):
        return {'abi': 'qf-target-release-v1', 'target': target, 'rounding': mode,
                'contract': {'input_width': 1, 'output': 'j', 'labels': ['x']},
                'scales': {'in': 1.0},
                'instructions': [{'key': 'j', 'op': 'add', 'inputs': ['in', 'in'], 'width': 1,
                                  'rule': 'unified_round_once' if target == 'jingdu-a'
                                  else 'split_round_then_add_clip',
                                  'in_scales': [side_scale, side_scale], 'output_scale': 0.5}]}
    tie_half = run_release(add_artifact('jingdu-a', 'half_away_from_zero', 0.25), [1.0])
    tie_half_b = run_release(add_artifact('jingdu-b', 'half_to_even', 0.25), [1.0])
    need(tie_half['trace']['j']['integers'] == [1] and tie_half_b['trace']['j']['integers'] == [0],
         '双 0.5 汇合点：A 求和后远离零得 1，B 两侧半步取偶各得 0')
    tie_one_half = run_release(add_artifact('jingdu-a', 'half_away_from_zero', 0.75), [1.0])
    tie_one_half_b = run_release(add_artifact('jingdu-b', 'half_to_even', 0.75), [1.0])
    need(tie_one_half['trace']['j']['integers'] == [3]
         and tie_one_half_b['trace']['j']['integers'] == [4],
         '双 1.5 汇合点：A 统一舍入得 3，B 分侧取偶 2+2=4')


def _rows_by_id(study):
    return {row['id']: row for row in study['rows']}


def acceptance_against(client):
    """Run all three acceptance scenarios over an HTTP client. Returns evidence."""
    semantic_checks()
    evidence = {}

    # ===================================================================
    # Scenario 1 — divergence: both targets releasable, qualified, served
    # ===================================================================
    graph_id = client.send('graph', payload.DIVERGENCE_GRAPH)['id']
    fit_corpus_id = client.send('corpus', payload.divergence_fit_corpus())['id']
    fit_id = client.send('fit', {'graph': graph_id, 'corpus': fit_corpus_id, 'percentile': 100})['id']
    plan_id = client.send('plan', {'graph': graph_id, 'fit': fit_id})['id']
    holdout_id = client.send('corpus', payload.divergence_holdout_corpus())['id']

    specs = client.send('targets')
    need({spec['id'] for spec in specs} == {'jingdu-a', 'jingdu-b'}, '目标目录应包含 A 与 B')
    spec_b = next(s for s in specs if s['id'] == 'jingdu-b')
    need(spec_b['weight_scale'] == 'per_layer' and spec_b['bias_storage'] == 'signed_int16'
         and spec_b['requant_rounding'] == 'half_to_even'
         and spec_b['add_rule'] == 'split_round_then_add_clip', 'B 契约字段与任务约定不符')
    spec_a = next(s for s in specs if s['id'] == 'jingdu-a')
    need(spec_a['weight_scale'] == 'per_output_channel'
         and spec_a['requant_rounding'] == 'half_away_from_zero'
         and spec_a['add_rule'] == 'unified_round_once', 'A 契约字段与任务约定不符')

    adapted = {}
    qualifications = {}
    for target, short in (('jingdu-a', 'a'), ('jingdu-b', 'b')):
        first = client.send('target-adapt', {'plan': plan_id, 'target': target})
        need(first['outcome'] == 'release', f'{target} 适配应生成发布件：{first}')
        release_id = first['release']['id']
        need(release_id.startswith('target_release-') and len(release_id) == 79,
             f'{target} 发布件身份格式错误：{release_id}')
        # Deterministic identity: re-adapting the same plan/target yields the same id.
        again = client.send('target-adapt', {'plan': plan_id, 'target': target})
        need(again['release']['id'] == release_id, f'{target} 重复适配身份不确定')
        fetched = client.send(f'target_release/{release_id}')
        need(fetched['target'] == target and fetched['abi'] == 'qf-target-release-v1'
             and len(fetched['instructions']) == 6, f'{target} 发布件重读内容错误')
        study = client.send('target-study', {'release': release_id, 'holdout': holdout_id})
        need(study['overall']['count'] == 19, '分歧留出集应为 19 行')
        verdict = client.send('target-qualify', {'study': study['id'], **payload.DIVERGENCE_POLICY})
        need(verdict['status'] == 'pass',
             f'{target} 主场景资格应通过，实际 {verdict["status"]}：{verdict["findings"]}')
        adapted[short] = first
        qualifications[short] = {'study': study['id'], 'qualification': verdict['id'], 'verdict': verdict}

    # The frozen divergence input: direct target-executor traces must differ.
    run_a = run_release(adapted['a']['release'], payload.DIVERGENCE_PROBE)
    run_b = run_release(adapted['b']['release'], payload.DIVERGENCE_PROBE)
    divergence = max(abs(x - y) for x, y in zip(run_a['logits'], run_b['logits']))
    need(divergence > 1e-9, '分歧输入上 A/B 输出完全相同，不满足验收前提')
    study_a = client.send(f"target_study/{qualifications['a']['study']}")
    probe_row = _rows_by_id(study_a)[payload.DIVERGENCE_PROBE_ID]
    need(all(abs(x - y) < 1e-12 for x, y in zip(probe_row['int8'], run_a['logits'])),
         'A 试验行输出与目标执行器重放不一致')
    probe_row_b = _rows_by_id(client.send(f"target_study/{qualifications['b']['study']}"))[
        payload.DIVERGENCE_PROBE_ID]
    need(all(abs(x - y) < 1e-12 for x, y in zip(probe_row_b['int8'], run_b['logits'])),
         'B 试验行输出与目标执行器重放不一致')
    need(probe_row['int8'] != probe_row_b['int8'], '固定探针的 A/B 试验输出应当不同')

    probe_a = client.send(
        f"target-study/{qualifications['a']['study']}/probe/{payload.DIVERGENCE_PROBE_ID}")
    join_tensor = next(t for t in probe_a['tensors'] if t['key'] == 'join')
    need(join_tensor['integers'] == run_a['trace']['join']['integers'], 'A 目标探针的 Add 整数与执行轨迹不一致')
    probe_b = client.send(
        f"target-study/{qualifications['b']['study']}/probe/{payload.DIVERGENCE_PROBE_ID}")
    join_b = next(t for t in probe_b['tensors'] if t['key'] == 'join')
    need(join_b['integers'] == run_b['trace']['join']['integers']
         and join_b['integers'] != join_tensor['integers'], 'B 目标探针应回显不同的分侧舍入 Add 整数')
    client.send(f"target-study/{qualifications['a']['study']}/probe/missing-row", status=404)

    channel_scores = {}
    for short, channel in (('a', 'ferry-jingdu-a'), ('b', 'ferry-jingdu-b')):
        target = f'jingdu-{short}'
        release_id = adapted[short]['release']['id']
        activated = client.send('target-activate', {
            'name': channel, 'expected_revision': 0,
            'qualification': qualifications[short]['qualification']})
        need(activated['revision'] == 1 and activated['target'] == target
             and activated['release'] == release_id, f'{channel} 激活未绑定目标发布件')
        scored = client.send('target-score', {'name': channel, 'features': payload.DIVERGENCE_PROBE})
        need(scored['target'] == target and scored['release']['id'] == release_id
             and scored['release']['identity'] == release_id, f'{channel} 推理未回显目标与发布件身份')
        expected = run_a if short == 'a' else run_b
        need(all(abs(x - y) < 1e-12 for x, y in zip(scored['logits'], expected['logits'])),
             f'{channel} 通道推理与目标执行器输出不一致')
        verified = client.send(f'target-verification/{channel}')
        need(verified['identity_ok'] is True and verified['release_id'] == release_id
             and verified['revision'] == 1 and verified['target'] == target,
             f'{channel} 身份核验未通过')
        client.send('target-score', {'name': channel, 'features': [0.1, 0.2]}, status=422)
        channel_scores[short] = scored

    evidence['divergence'] = {
        'plan_id': plan_id,
        'a_release': adapted['a']['release']['id'], 'b_release': adapted['b']['release']['id'],
        'a_file': adapted['a']['release_file'], 'b_file': adapted['b']['release_file'],
        'a_study': qualifications['a']['study'], 'b_study': qualifications['b']['study'],
        'a_qualification': qualifications['a']['qualification'],
        'b_qualification': qualifications['b']['qualification'],
        'a_logits': channel_scores['a']['logits'], 'b_logits': channel_scores['b']['logits'],
        'a_class': channel_scores['a']['class'], 'b_class': channel_scores['b']['class'],
        'ab_max_diff': divergence,
        'a_join': run_a['trace']['join']['integers'], 'b_join': run_b['trace']['join']['integers'],
        'channels': {'a': 'ferry-jingdu-a', 'b': 'ferry-jingdu-b'},
    }

    # ===================================================================
    # Scenario 2 — B bias-range hard constraint block (+ allowed remedy)
    # ===================================================================
    bias_graph_id = client.send('graph', payload.BIAS_GRAPH)['id']
    bias_fit_id = client.send('corpus', payload.bias_fit_corpus())['id']
    bias_fit_record = client.send('fit', {'graph': bias_graph_id, 'corpus': bias_fit_id})['id']
    bias_plan_id = client.send('plan', {'graph': bias_graph_id, 'fit': bias_fit_record})['id']
    bias_holdout_id = client.send('corpus', payload.bias_holdout_corpus())['id']

    bias_a = client.send('target-adapt', {'plan': bias_plan_id, 'target': 'jingdu-a'})
    need(bias_a['outcome'] == 'release', '偏置陷阱图的 A 适配应成功（A 无 INT16 偏置限制）')
    bias_b = client.send('target-adapt', {'plan': bias_plan_id, 'target': 'jingdu-b'})
    need(bias_b['outcome'] == 'blocked', 'B 在默认整层尺度下应被偏置范围约束挡住')
    bias_blockers = [b for b in bias_b['blockers'] if b['code'] == 'bias_int16_range']
    need(len(bias_blockers) == 2, f'应报告两个越界偏置通道，实际 {bias_blockers}')
    need(all(abs(b['details']['bias_int']) > 32767 and b['node'] == 'tiny' for b in bias_blockers),
         '偏置阻挡细节必须给出 INT16 越界整数与算子定位')
    need('release' not in bias_b, '被阻挡的 B 适配不得生成发布件')

    bias_a_study = client.send('target-study', {'release': bias_a['release']['id'],
                                                'holdout': bias_holdout_id})
    bias_a_qual = client.send('target-qualify', {'study': bias_a_study['id'],
                                                 **payload.BIAS_A_POLICY})
    need(bias_a_qual['status'] == 'pass',
         f'同一组偏置陷阱输入上 A 资格应通过：{bias_a_qual["findings"]}')
    bias_a_act = client.send('target-activate', {'name': 'bias-a', 'expected_revision': 0,
                                                 'qualification': bias_a_qual['id']})
    bias_a_score = client.send('target-score', {'name': 'bias-a',
                                                'features': payload.BIAS_HOLD_ROWS[0]})
    need(bias_a_act['target'] == 'jingdu-a' and bias_a_score['target'] == 'jingdu-a'
         and bias_a_score['class'] == '甲类', '被 B 挡住的输入对 A 必须可执行且类别正确')

    suggestion = client.send('target-suggest', {'plan': bias_plan_id})
    need(suggestion['weight_scales'].get('tiny'), '应能为 B 建议满足 INT16 偏置的整层尺度')
    bias_b_fixed = client.send('target-adapt', {
        'plan': bias_plan_id, 'target': 'jingdu-b',
        'options': {'weight_scales': suggestion['weight_scales']}})
    need(bias_b_fixed['outcome'] == 'release', '重新选择 B 权重尺度后应能生成发布件')
    fixed_study = client.send('target-study', {'release': bias_b_fixed['release']['id'],
                                               'holdout': bias_holdout_id})
    fixed_qual = client.send('target-qualify', {'study': fixed_study['id'],
                                                **payload.BIAS_REMEDIED_POLICY})
    need(fixed_qual['status'] == 'pass',
         f'尺度改写后的 B 发布件须在留出证据上达标：{fixed_qual["findings"]}')
    client.send('target-activate', {'name': 'bias-b-remedied', 'expected_revision': 0,
                                    'qualification': fixed_qual['id']})
    fixed_score = client.send('target-score', {'name': 'bias-b-remedied',
                                               'features': payload.BIAS_HOLD_ROWS[0]})
    need(fixed_score['target'] == 'jingdu-b' and fixed_score['release']['id']
         == bias_b_fixed['release']['id'], '尺度改写后的 B 通道推理应回显新发布件')

    # The second permitted lever: rewrite the Dense input boundary (insert requant).
    need(suggestion['input_scale_overrides'].get('tiny'), '应能建议输入边界尺度改写')
    boundary_b = client.send('target-adapt', {
        'plan': bias_plan_id, 'target': 'jingdu-b',
        'options': {'input_scale_overrides': suggestion['input_scale_overrides']}})
    need(boundary_b['outcome'] == 'release', '算子边界改写后应生成 B 发布件')
    need(any(step['op'] == 'requant' and step['key'] == 'tiny__input_requant'
             for step in boundary_b['release']['instructions']),
         '边界改写发布件应包含插入的 requant 步骤')
    boundary_study = client.send('target-study', {'release': boundary_b['release']['id'],
                                                  'holdout': bias_holdout_id})
    boundary_qual = client.send('target-qualify', {'study': boundary_study['id'],
                                                   **payload.BIAS_REMEDIED_POLICY})
    need(boundary_qual['status'] == 'pass',
         f'边界改写后的 B 发布件须通过留出证据：{boundary_qual["findings"]}')
    client.send('target-activate', {'name': 'bias-boundary', 'expected_revision': 0,
                                    'qualification': boundary_qual['id']})
    boundary_score = client.send('target-score', {'name': 'bias-boundary',
                                                  'features': payload.BIAS_HOLD_ROWS[0]})
    need(boundary_score['target'] == 'jingdu-b'
         and boundary_score['release']['id'] == boundary_b['release']['id'],
         '边界改写通道推理应回显对应发布件')

    evidence['bias_block'] = {
        'plan_id': bias_plan_id,
        'blocker_codes': [b['code'] for b in bias_blockers],
        'bias_ints': [b['details']['bias_int'] for b in bias_blockers],
        'a_release': bias_a['release']['id'], 'a_qualification': bias_a_qual['id'],
        'remediated_release': bias_b_fixed['release']['id'],
        'remediated_qualification': fixed_qual['id'],
        'boundary_rewrite_release': boundary_b['release']['id'],
        'suggested_scales': suggestion['weight_scales'],
        'suggested_input_overrides': suggestion['input_scale_overrides'],
    }

    # ===================================================================
    # Scenario 3 — cohort evidence blocks B; A passes the same gate
    # ===================================================================
    stress_id = client.send('corpus', payload.stress_holdout_corpus())['id']
    stress_b = client.send('target-study', {'release': adapted['b']['release']['id'],
                                            'holdout': stress_id})
    need(stress_b['overall']['count'] == 8 and stress_b['overall']['flips'] == 8,
         f'压力分群应冻结为 8 个 B 翻转，实际 {stress_b["overall"]}')
    need(stress_b['cohorts']['stress']['flips'] == 8, 'stress 群体翻转分母/分子错误')
    stress_b_qual = client.send('target-qualify', {'study': stress_b['id'],
                                                  **payload.STRESS_POLICY})
    need(stress_b_qual['status'] == 'rejected',
         f'B 压力分群资格必须退回，实际 {stress_b_qual["status"]}')
    need(any('flip_fraction' in finding['breaches'] for finding in stress_b_qual['findings']),
         '退回结论必须来自翻转比例门槛证据')
    client.send('target-activate', {'name': 'cohort-b', 'expected_revision': 0,
                                    'qualification': stress_b_qual['id']}, status=422)
    need(client.send('berths/cohort-b') == [], '被退回资格不得创建通道历史')

    stress_a = client.send('target-study', {'release': adapted['a']['release']['id'],
                                            'holdout': stress_id})
    stress_a_qual = client.send('target-qualify', {'study': stress_a['id'],
                                                   **payload.STRESS_POLICY})
    need(stress_a_qual['status'] == 'pass',
         f'A 在同一压力分群门槛下应通过：{stress_a_qual["findings"]}')
    cohort_a_act = client.send('target-activate', {'name': 'cohort-a', 'expected_revision': 0,
                                                  'qualification': stress_a_qual['id']})
    cohort_a_score = client.send('target-score', {'name': 'cohort-a',
                                                 'features': payload.STRESS_ROWS[0]})
    need(cohort_a_act['target'] == 'jingdu-a' and cohort_a_score['target'] == 'jingdu-a',
         'A 分群通过后应可激活并推理')

    evidence['cohort_block'] = {
        'holdout': stress_id, 'b_study': stress_b['id'], 'b_qualification': stress_b_qual['id'],
        'b_flips': stress_b['overall']['flips'],
        'a_study': stress_a['id'], 'a_qualification': stress_a_qual['id'],
        'a_flips': stress_a['overall']['flips'],
    }
    return evidence


def restart_checks(client, evidence):
    """A second server instance on the same SQLite state must pin the same releases."""
    d = evidence['divergence']
    for short in ('a', 'b'):
        channel = d['channels'][short]
        scored = client.send('target-score', {'name': channel, 'features': payload.DIVERGENCE_PROBE})
        need(scored['release']['id'] == d[f'{short}_release'], '重启后发布件身份改变')
        expected = d[f'{short}_logits']
        need(all(abs(x - y) < 1e-12 for x, y in zip(scored['logits'], expected)),
             f'重启后 {channel} 输出与首次验收不一致')
        verified = client.send(f'target-verification/{channel}')
        need(verified['identity_ok'] and verified['revision'] == 1, '重启后身份核验失败')
    history = client.send('berths/ferry-jingdu-a')
    need(len(history) == 1 and history[0]['qualification'] == d['a_qualification'],
         '重启后通道历史/资格绑定丢失')


def cli_checks(evidence):
    """Execute the on-disk release files with the standalone CLI and hash-check identity."""
    d = evidence['divergence']
    for short in ('a', 'b'):
        release_id = d[f'{short}_release']
        path = Path(d[f'{short}_file'])
        need(path.exists(), f'发布件文件不存在：{path}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        need(release_id == f'target_release-{digest}', '发布件文件字节哈希与确定身份不一致')
        proc = subprocess.run(
            [sys.executable, '-m', 'quartzferry.targets', 'run', '--release', str(path),
             '--features', json.dumps(payload.DIVERGENCE_PROBE)],
            cwd=REPO_ROOT, env={**os.environ, 'PYTHONPATH': str(REPO_ROOT)},
            capture_output=True, text=True, timeout=60)
        need(proc.returncode == 0, f'CLI 执行发布件失败：{proc.stderr[-800:]}')
        reply = json.loads(proc.stdout)
        need(reply['identity'] == release_id and reply['target'] == f'jingdu-{short}',
             'CLI 回显身份/目标错误')
        expected = d[f'{short}_logits']
        need(all(abs(x - y) < 1e-10 for x, y in zip(reply['logits'], expected)),
             'CLI 发布件输出与通道推理不一致')
    verify_proc = subprocess.run(
        [sys.executable, '-m', 'quartzferry.targets', 'verify', '--release', d['b_file']],
        cwd=REPO_ROOT, env={**os.environ, 'PYTHONPATH': str(REPO_ROOT)},
        capture_output=True, text=True, timeout=60)
    need(verify_proc.returncode == 0 and json.loads(verify_proc.stdout)['identity'] == d['b_release'],
         'CLI verify 未通过')


def summary(evidence):
    d = evidence['divergence']
    bias = evidence['bias_block']
    cohort = evidence['cohort_block']
    return (
        '双目标验收完成：'
        f"分歧输入 A={d['a_class']}({[round(x, 4) for x in d['a_logits']]}) vs "
        f"B={d['b_class']}({[round(x, 4) for x in d['b_logits']]})，"
        f"最大 logits 差 {d['ab_max_diff']:.5f}，Add 整数 A={d['a_join']} B={d['b_join']}；"
        f"A/B 资格均通过并绑定 {d['a_release'].split('-')[-1][:12]}… / "
        f"{d['b_release'].split('-')[-1][:12]}…；"
        f"B 偏置阻挡 {bias['bias_ints']}（{', '.join(bias['blocker_codes'])}），"
        f"尺度改写后 {bias['remediated_release'].split('-')[-1][:12]}… 可执行；"
        f"压力分群 B 翻转 {cohort['b_flips']}/8 被退回并拒绝激活，A 翻转 {cohort['a_flips']}/8 通过。"
    )


def main():
    with TemporaryDirectory(prefix='qf-target-accept-') as directory:
        db_path = Path(directory) / 'target-accept.sqlite3'
        with server(str(db_path)) as client:
            evidence = acceptance_against(client)
        with server(str(db_path)) as client:
            restart_checks(client, evidence)
        cli_checks(evidence)
    print(summary(evidence), flush=True)
    print('TARGET ACCEPTANCE PASS', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
