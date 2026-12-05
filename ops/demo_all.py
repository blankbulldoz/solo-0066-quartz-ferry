"""三次真实进程演示：成功切换、部分就绪失败（含并发改版 409）、恢复后推理。

每次演示使用独立的运行目录与独立共享库，互不污染；全程只调公开接口与操作台脚本。
运行记录写入 ops/records/，原始进程日志与网关访问日志保留在 ops/.state/<run>/。
"""
import subprocess
import sys
import time

from ops import audit, bootstrap, config, cutover, evidence, lifecycle, traffic
from ops.httpcli import request

GATEWAY = f'http://127.0.0.1:{config.GATEWAY_PORT}'
RECORDS = config.ROOT / 'ops' / 'records'


def save_record(name, value):
    RECORDS.mkdir(parents=True, exist_ok=True)
    path = RECORDS / f'{name}.json'
    config.write_json(path, value)
    return path


def scenario_success(index):
    run_name = f'demo{index}-success'
    record = {'scenario': 'successful-cutover', 'run': run_name, 'started_at': config.now_iso()}
    info = bootstrap.bootstrap(run_name)
    record['baseline'] = {'revision': info['activation']['revision'],
                          'plan': info['baseline']['plan'],
                          'qualification': info['baseline']['qualification']}
    record['candidate'] = {'plan': info['candidate']['plan'],
                           'qualification': info['candidate']['qualification'],
                           'percentile': info['candidate']['percentile'],
                           'expected_probes': info['expectations']['probes']}

    # 计划未激活时先做候选探针：green 尚未承接任何流量，旧 blue 继续接单。
    pre = traffic.stream(run_name, count=4, interval=0.1, label='pre-cutover')
    record['pre_cutover_traffic'] = pre
    assert all(item['revision'] == 1 for item in pre), '切换前入口必须固定在 r1'

    # 发起一个显式在途请求：上游返回后保持连接 4 秒，跨过切流时刻（非阻塞，后台进行）。
    in_flight = subprocess.Popen(
        [sys.executable, '-m', 'ops.traffic', '--run', run_name, '--count', '1',
         '--interval', '0', '--hold', '4', '--label', 'in-flight'],
        cwd=str(config.ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(1.0)  # 确保请求已进入上游并被固定到 r1

    report = cutover.run_cutover(run_name, 'green', info['expectations'])
    record['cutover'] = {'ok': report.ok, 'timeline': report.timeline,
                         'drain': getattr(report, 'drain', None)}
    assert report.ok, '成功场景必须切换完成'

    # 后切流流量必须全部落在 r2 / green。
    post = traffic.stream(run_name, count=6, interval=0.1, label='post-cutover')
    record['post_cutover_traffic'] = post
    assert all(item['revision'] == 2 and item['plan'] == info['candidate']['plan'] for item in post)

    # 在途请求结束：它进入时固定的是 r1 旧计划。
    stdout, _ = in_flight.communicate(timeout=10)
    record['in_flight_stdout'] = stdout.strip()
    record['in_flight_returncode'] = in_flight.returncode

    record['audit'] = audit.audit(run_name)
    record['ended_at'] = config.now_iso()
    save_record(run_name, record)
    bootstrap.teardown(run_name)
    return record


def scenario_partial(index):
    run_name = f'demo{index}-partial'
    record = {'scenario': 'partial-readiness-failure', 'run': run_name, 'started_at': config.now_iso()}
    # green 的第二台注入演示故障：存活正常，数值探针带 +0.25 偏置。
    faulty_port = config.GROUPS['green'][1]
    info = bootstrap.bootstrap(run_name, faulty_green_ports=(faulty_port,))
    record['baseline_revision'] = info['activation']['revision']
    record['faulty_port'] = faulty_port

    # 故障实例的存活检查通过证据。
    status, health = request(f'http://127.0.0.1:{faulty_port}', '/ops/healthz')
    record['faulty_healthz'] = {'status': status, 'body': health}

    report = cutover.run_cutover(run_name, 'green', info['expectations'])
    record['cutover'] = {'ok': report.ok, 'timeline': report.timeline,
                         'safety_hold': report.safety_hold,
                         'readiness': getattr(report, 'readiness', None)}
    assert not report.ok and report.safety_hold['reason'] == 'candidate-not-ready'

    # 安全状态核对：通道仍 r1、入口仍 blue、blue 继续接单且数值不变。
    blue = f'http://127.0.0.1:{config.GROUPS["blue"][0]}'
    record['safe_state'] = {
        'channel_history': evidence.berth_history(blue),
        'gateway_state': request(GATEWAY, '/ops/state')[1],
        'score_after_hold': evidence.score(GATEWAY, config.BERTH_NAME, config.CHANNEL_FEATURES)}
    assert record['safe_state']['channel_history'][0]['revision'] == 1
    assert record['safe_state']['gateway_state']['active'] == 'blue'
    assert record['safe_state']['score_after_hold']['revision'] == 1

    # 第二个安全情形：另一名值守在预热期间改了通道版本 → 激活 409。
    # 先恢复 green 健康（替换故障进程）；值守手里的预热预期仍是启动时读到的 r1。
    lifecycle.stop_instance(run_name, 'green', faulty_port)
    lifecycle.start_instance(run_name, 'green', faulty_port, faulty=False)
    preheat_expected = info['activation']['revision']
    # 另一名值守在预热窗口内把通道推进到 r2。
    rival = evidence.activate(blue, config.BERTH_NAME, preheat_expected, info['candidate']['qualification'])
    record['rival_activation'] = rival
    report2 = cutover.run_cutover(run_name, 'green', info['expectations'],
                                  pinned_expected=preheat_expected)
    record['conflict_cutover'] = {'ok': report2.ok, 'timeline': report2.timeline,
                                  'safety_hold': report2.safety_hold}
    assert not report2.ok and report2.safety_hold['reason'] == 'revision-conflict'
    record['safe_state_after_conflict'] = {
        'gateway_state': request(GATEWAY, '/ops/state')[1],
        'channel_history': evidence.berth_history(blue),
        'score_after_conflict': evidence.score(GATEWAY, config.BERTH_NAME, config.CHANNEL_FEATURES)}
    gw = record['safe_state_after_conflict']
    assert gw['gateway_state']['active'] == 'blue'
    # 入口仍在 blue；blue 每次请求重读共享库，接到的是对手发布的 r2，而非陈旧 r1。
    assert gw['score_after_conflict']['revision'] == rival['revision']

    record['audit'] = audit.audit(run_name)
    record['ended_at'] = config.now_iso()
    save_record(run_name, record)
    bootstrap.teardown(run_name)
    return record


def scenario_restore(index):
    run_name = f'demo{index}-restore'
    record = {'scenario': 'restore-and-infer', 'run': run_name, 'started_at': config.now_iso()}
    info = bootstrap.bootstrap(run_name)
    # 先成功切到候选 r2。
    report = cutover.run_cutover(run_name, 'green', info['expectations'])
    assert report.ok
    r2_score = evidence.score(GATEWAY, config.BERTH_NAME, config.CHANNEL_FEATURES)
    record['r2_score'] = r2_score

    # 恢复：append 一条 r3，固定回 r1 的资格与计划，入口无需切换（同一组进程共享同一库）。
    green = f'http://127.0.0.1:{config.GROUPS["green"][0]}'
    restored = evidence.restore(green, config.BERTH_NAME, expected_revision=2, restore_revision=1)
    record['restore'] = restored
    r3_score = evidence.score(GATEWAY, config.BERTH_NAME, config.CHANNEL_FEATURES)
    record['r3_score'] = r3_score
    record['restore_checks'] = {
        'new_revision_appended': r3_score['revision'] == 3,
        'pinned_historical_plan': r3_score['plan'] == info['baseline']['plan'],
        'logits_equal_baseline': r3_score['logits'] == info['baseline_score']['logits'],
        'class_equal_baseline': r3_score['class'] == info['baseline_score']['class']}
    assert all(record['restore_checks'].values())

    # 第二输入向量再验一次，并确认历史只追加。
    second = evidence.score(GATEWAY, config.BERTH_NAME, config.PROBE_FEATURES[0])
    record['second_vector_score'] = second
    record['audit'] = audit.audit(run_name)
    record['ended_at'] = config.now_iso()
    save_record(run_name, record)
    bootstrap.teardown(run_name)
    return record


def main():
    RECORDS.mkdir(parents=True, exist_ok=True)
    summary = []
    for index, (name, fn) in enumerate([('success', scenario_success),
                                        ('partial', scenario_partial),
                                        ('restore', scenario_restore)], start=1):
        print(f'\n########## 场景 {index}: {name} ##########', flush=True)
        record = fn(index)
        summary.append({'scenario': record['scenario'], 'run': record['run'],
                        'audit_ok': record['audit']['every_request_matches_shared_db'],
                        'started_at': record['started_at'], 'ended_at': record['ended_at']})
    save_record('summary', {'generated_at': config.now_iso(), 'runs': summary})
    print('\n全部场景完成，记录目录：', RECORDS)


if __name__ == '__main__':
    main()
