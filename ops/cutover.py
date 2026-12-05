"""可重复执行的滚动切换编排：候选就绪 → 原子激活 → 入口切流 → 旧组排空 → 复核。

退出码：
  0 切换成功
  3 候选未全部就绪（停在安全状态：通道与入口都保持旧版本）
  4 预热期间通道版本被其他值守改动（409，停在安全状态）
"""
import json
import sys
import time
from dataclasses import dataclass, field

from ops import config, evidence
from ops.httpcli import HttpError, request
from ops.probe import assess_group

GATEWAY = f'http://127.0.0.1:{config.GATEWAY_PORT}'


@dataclass
class CutoverReport:
    run: str
    candidate_group: str
    timeline: list = field(default_factory=list)
    safety_hold: dict = None
    ok: bool = False

    def mark(self, phase, detail):
        entry = {'at': config.now_iso(), 'phase': phase, 'detail': detail}
        self.timeline.append(entry)
        print(f"[{entry['at']}] {phase}: {detail}", flush=True)
        return entry


def gateway_state():
    return request(GATEWAY, '/ops/state')[1]


def gateway_switch(group, reason, detail=None):
    status, body = request(GATEWAY, '/ops/switch',
                           {'group': group, 'reason': reason, 'detail': detail}, expect=200)
    return body


def drain_check(run_name, old_group, since_event_at, settle=0.3):
    """旧组排空：等待 access 日志里旧组最后一条请求结束，且之后无新增旧组请求。"""
    log_path = config.gateway_access_log(run_name)
    time.sleep(settle)
    old_hits = []
    if log_path.exists():
        for line in log_path.read_text(encoding='utf-8').splitlines():
            record = json.loads(line)
            if record.get('event') == 'request' and record.get('group') == old_group:
                old_hits.append(record)
    last_old = old_hits[-1] if old_hits else None
    # 再观察一个窗口确认没有新请求落到旧组。
    time.sleep(settle)
    old_hits2 = []
    for line in log_path.read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        if record.get('event') == 'request' and record.get('group') == old_group:
            old_hits2.append(record)
    drained = len(old_hits) == len(old_hits2)
    return {'drained': drained, 'old_group_requests': len(old_hits2),
            'last_old_request': last_old, 'checked_after': config.now_iso()}


def run_cutover(run_name, candidate_group, expectations, drain=True, pinned_expected=None):
    report = CutoverReport(run=run_name, candidate_group=candidate_group)
    active_group = gateway_state()['active']
    if active_group == candidate_group:
        report.mark('precondition', f'入口已指向 {candidate_group}，无需切换')
        report.ok = True
        return report
    any_instance = f'http://127.0.0.1:{config.GROUPS[active_group][0]}'

    current = evidence.current_revision(any_instance, config.BERTH_NAME)
    expected_revision = pinned_expected if pinned_expected is not None else current['revision']
    if pinned_expected is not None and pinned_expected != current['revision']:
        report.mark('stale-expectation', f'预热时读取的预期版本 r{pinned_expected}，'
                                         f'通道现已被改为 r{current["revision"]}（仍按值守手里的预期提交）')
    candidate_qual = expectations['qualification']
    candidate_plan = expectations['plan']
    report.mark('baseline', f"通道当前版本 r{current['revision']}，本次提交预期版本 r{expected_revision}，"
                            f"入口活动组 {active_group}")

    # 1) 计划尚未激活：候选组先加载指定资格对应的计划，跑真实探针（不触碰通道）。
    report.mark('candidate-probe', f'对 {candidate_group} 组 {config.GROUPS[candidate_group]} '
                                   f'执行存活检查与数值探针（资格 {candidate_qual[:22]}…）')
    readiness = assess_group(candidate_group, candidate_qual, candidate_plan, expectations['probes'])
    for item in readiness:
        verdict = '就绪' if item['ready'] else '未就绪'
        report.mark('readiness', f"端口 {item['port']} {verdict}："
                                 f"存活={item['liveness']['ok']}，探针 "
                                 f"{sum(p['ok'] for p in item['probes'])}/{len(item['probes'])} 通过"
                                 + ('' if item['ready'] else f"；原因 {item['reasons']}"))
    if not all(item['ready'] for item in readiness):
        report.safety_hold = {'reason': 'candidate-not-ready', 'active_group': active_group,
                              'channel_revision': expected_revision}
        report.mark('SAFETY-HOLD', f'候选组未全部就绪，切换中止；通道保持 r{expected_revision}，'
                                   f'入口保持 {active_group}，旧实例继续接单')
        report.readiness = readiness
        return report

    # 2) 原子激活：expected_revision 挡住其他值守的并发改版（产品层 409）。
    report.mark('activate', f'提交激活 expected_revision={expected_revision} → r{expected_revision + 1}')
    try:
        activated = evidence.activate(any_instance, config.BERTH_NAME, expected_revision, candidate_qual)
    except HttpError as error:
        if error.status == 409:
            latest = evidence.current_revision(any_instance, config.BERTH_NAME)
            report.safety_hold = {'reason': 'revision-conflict', 'observed': latest,
                                  'active_group': active_group}
            report.mark('SAFETY-HOLD', f'通道版本已被其他值守改为 r{latest["revision"]}，'
                                       f'激活被 409 拒绝；入口保持 {active_group}，本次切换停止')
            return report
        raise
    report.mark('activated', f"通道原子前进到 r{activated['revision']}，绑定资格 {candidate_qual[:22]}…")

    # 3) 入口切流：新请求只进入候选组。
    switched = gateway_switch(candidate_group, 'cutover',
                              f'r{expected_revision}->r{activated["revision"]}')
    report.mark('gateway-switch', f"入口切流 {switched['from']} → {switched['to']}（时刻 {switched['at']}）")

    # 4) 旧组排空并复核。
    if drain:
        drain_result = drain_check(run_name, active_group, switched['at'])
        report.mark('drain', f"旧组 {active_group} 排空={drain_result['drained']}，"
                             f"历史承接请求 {drain_result['old_group_requests']} 个")
        report.drain = drain_result

    verify = evidence.score(GATEWAY, config.BERTH_NAME, config.CHANNEL_FEATURES)
    consistency_ok = (verify['revision'] == activated['revision']
                      and verify['plan'] == candidate_plan
                      and verify['qualification'] == candidate_qual)
    report.mark('verify', f"入口推理 r{verify['revision']} plan={verify['plan'][:22]}… "
                          f"class={verify['class']} logits={[round(x, 6) for x in verify['logits']]} "
                          f"一致性={'通过' if consistency_ok else '失败'}")
    if not consistency_ok:
        raise RuntimeError('切换后入口推理与通道发布快照不一致')
    report.ok = True
    report.activated = activated
    return report


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='晶渡滚动切换')
    parser.add_argument('--run', required=True)
    parser.add_argument('--candidate', default='green', choices=tuple(config.GROUPS))
    parser.add_argument('--pinned-expected', type=int, default=None,
                        help='模拟预热时读到的旧预期版本（演示并发改版 409）')
    args = parser.parse_args(argv)
    expectations = config.read_json(config.expectations_path(args.run))
    report = run_cutover(args.run, args.candidate, expectations,
                         pinned_expected=args.pinned_expected)
    code = 0 if report.ok else (4 if report.safety_hold and report.safety_hold['reason'] == 'revision-conflict' else 3)
    print(f'CUTOVER_EXIT={code}')
    return code


if __name__ == '__main__':
    sys.exit(main())
