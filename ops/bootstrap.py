"""初始化一次可重复的部署运行：共享持久库、两组实例、入口、基线版本与候选证据。"""
import shutil

from ops import config, evidence, lifecycle


def bootstrap(run_name, faulty_green_ports=(), keep=False):
    lifecycle.preflight_ports()
    run_dir = config.state_dir(run_name)
    if run_dir.exists() and not keep:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'== 初始化运行目录 {run_dir}', flush=True)

    # 先由一个实例创建共享库（含 WAL 与 schema），其余进程随后挂载同一文件。
    first_port = config.GROUPS['blue'][0]
    lifecycle.start_instance(run_name, 'blue', first_port)
    blue_base = f'http://127.0.0.1:{first_port}'

    # 当前固定计划：P100，标准政策；候选计划：P97，同一政策，内容身份不同但同样放行。
    baseline = evidence.build_lineage(blue_base, config.DEFAULT_POLICY_PERCENTILE)
    candidate = evidence.build_lineage(blue_base, config.CANDIDATE_PERCENTILE)
    assert baseline['qualification_status'] == 'pass' and candidate['qualification_status'] == 'pass'
    assert baseline['plan'] != candidate['plan']

    activated = evidence.activate(blue_base, config.BERTH_NAME, 0, baseline['qualification'])
    baseline_score = evidence.score(blue_base, config.BERTH_NAME, config.CHANNEL_FEATURES)
    print(f'== 基线通道 r{activated["revision"]} 计划 {baseline["plan"][:22]}… '
          f'logits={[round(x, 6) for x in baseline_score["logits"]]}', flush=True)

    # 挂载其余实例：blue 第二台、green 两台（可注入演示故障），全部打开同一个 SQLite 文件。
    lifecycle.start_instance(run_name, 'blue', config.GROUPS['blue'][1])
    lifecycle.start_group(run_name, 'green', faulty_ports=faulty_green_ports)
    lifecycle.start_gateway(run_name, initial='blue')

    # 预期数值由健康实例的真实探针产生，两组实例交叉确认后冻结。
    healthy_bases = [f'http://127.0.0.1:{p}' for p in config.GROUPS['blue']]
    if not faulty_green_ports:
        healthy_bases += [f'http://127.0.0.1:{p}' for p in config.GROUPS['green']]
    else:
        healthy_bases += [f'http://127.0.0.1:{p}' for p in config.GROUPS['green']
                          if p not in faulty_green_ports]
    probes = evidence.build_expectations(healthy_bases, candidate['qualification'],
                                         config.PROBE_FEATURES)
    expectations = {'qualification': candidate['qualification'], 'plan': candidate['plan'],
                    'percentile': candidate['percentile'], 'probes': probes,
                    'baseline_revision': activated['revision'],
                    'baseline_qualification': baseline['qualification'],
                    'baseline_plan': baseline['plan']}
    config.write_json(config.expectations_path(run_name), expectations)
    print(f'== 候选资格 {candidate["qualification"][:22]}… 计划 {candidate["plan"][:22]}… '
          f'预期探针 {len(probes)} 组已冻结', flush=True)
    return {'baseline': baseline, 'candidate': candidate, 'expectations': expectations,
            'activation': activated, 'baseline_score': baseline_score}


def teardown(run_name):
    """停止全部进程；共享库与日志保留在运行目录内供事后核对。"""
    result = {'gateway': lifecycle.stop_gateway(run_name)}
    for group in config.GROUPS:
        result[group] = lifecycle.stop_group(run_name, group)
    result['retained'] = str(config.state_dir(run_name))
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description='初始化或销毁一次部署运行')
    parser.add_argument('action', choices=['up', 'down', 'status'])
    parser.add_argument('--run', required=True)
    parser.add_argument('--faulty-port', type=int, action='append', default=[])
    args = parser.parse_args()
    if args.action == 'up':
        bootstrap(args.run, faulty_green_ports=tuple(args.faulty_port))
    elif args.action == 'down':
        print(teardown(args.run))
    else:
        import json
        print(json.dumps(lifecycle.status(args.run), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
