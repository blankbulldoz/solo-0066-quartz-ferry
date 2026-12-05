"""Run bounded, public-HTTP walkthroughs with synthetic production inputs."""
import argparse
import copy
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from examples.client import isolated, server
from quartzferry.berth.trial import assign


class Trip:
    def __init__(self, client):
        self.send = client.send
        self.payload = self.send('demo')

    def graph(self):
        return self.send('graph', self.payload['graph'])['id']

    def corpus(self, role):
        return self.send('corpus', self.payload[role])['id']

    def fitted(self, percentile=100):
        graph = self.graph()
        return self.send('fit', {'graph': graph, 'corpus': self.corpus('fit'), 'percentile': percentile})

    def plan(self, percentile=100):
        fitted = self.fitted(percentile)
        return self.send('plan', {'graph': fitted['graph'], 'fit': fitted['id']})

    def study(self, percentile=100):
        return self.send('study', {'plan': self.plan(percentile)['id'], 'holdout': self.corpus('holdout')})

    def qualified(self, percentile=100):
        return self.send('qualify', {'study': self.study(percentile)['id'], **self.payload['policy']})

    def activate(self, revision=0, percentile=100):
        return self.send('activate', {'name': 'amber-cpu', 'expected_revision': revision,
                                      'qualification': self.qualified(percentile)['id']})

    def score(self):
        return self.send('score', {'name': 'amber-cpu', 'features': self.payload['features']})


def need(condition, description):
    if not condition:
        raise RuntimeError(description)


def orient(trip):
    html = trip.send('/')
    need('量化工作台' in html and '通道发布' in html, '工作台入口缺失')
    need('留出' in trip.send('/quartz.js'), '页面没有接上工作流操作')
    graph_id = trip.graph()
    need(trip.send(f'graph/{graph_id}')['title'] == trip.payload['graph']['title'], '演练图未能进入实际目录')
    trip.send('absent', status=404)
    return 'HTML、演练输入和登记目录使用同一个服务'


def graph(trip):
    graph_id = trip.graph()
    need(trip.send(f'graph/{graph_id}')['nodes'][-2]['width'] == 4, '拼接宽度错误')
    body = trip.payload['graph']
    body['nodes'][3]['inputs'] = ['lanes', 'return']
    trip.send('graph', body, status=422)
    need(len(trip.send('graph')) == 1, '拒绝的图进入目录')
    return '登记 6 个算子，拒绝前向引用'


def corpus(trip):
    record_id = trip.corpus('fit')
    original = trip.send(f'corpus/{record_id}')
    trip.send('fit', {'graph': trip.graph(), 'corpus': record_id, 'percentile': 101}, status=422)
    body = trip.payload['fit']
    body['rows'][1]['id'] = body['rows'][0]['id']
    trip.send('corpus', body, status=422)
    need(len(original['rows']) == 12 and len(trip.send('corpus')) == 1, '有重复编号的样本改变目录')
    return '固定标定角色并拒绝重复行'


def fit(trip):
    full, narrow = trip.fitted(), trip.fitted(85)
    record = trip.send(f"fit/{narrow['id']}")
    need(record['ranges']['join']['observations'] == 24, '按张量通道计数错误')
    need(full['ranges']['in']['range'] > narrow['ranges']['in']['range'], '分位未影响输入范围')
    trip.send('fit', {'graph': full['graph'], 'corpus': trip.corpus('holdout')}, status=422)
    return f"输入范围 P100={full['ranges']['in']['range']}，P85={narrow['ranges']['in']['range']}"


def compile_graph(trip):
    fitted, compiled = trip.fitted(), trip.plan()
    first = compiled['instructions'][0]
    need(first['accumulation_units'][0] != first['accumulation_units'][1], 'Dense 的每输出轴应有独立尺度')
    graph = trip.payload['graph']
    graph['title'] = '另一个图身份'
    other = trip.send('graph', graph)
    trip.send('plan', {'graph': other['id'], 'fit': fitted['id']}, status=422)
    return f"{compiled['abi']} · {len(compiled['instructions'])} 条指令"


def compare(trip):
    study = trip.study()
    need(study['overall']['count'] == 12 and study['cohorts']['edge']['count'] == 4, '分群计数错误')
    holdout = trip.payload['holdout']
    holdout['rows'][0]['features'] = trip.payload['fit']['rows'][0]['features']
    trip.send('study', {'plan': study['plan'], 'holdout': trip.corpus('holdout')}, status=422)
    return f"12 行独立对照，最坏误差 {study['overall']['max_abs']:.5f}，翻转 {study['overall']['flips']}"


def probe(trip):
    study = trip.study()
    first = study['rows'][0]
    trace = trip.send(f"study/{study['id']}/probe/{first['id']}")
    need(len(trace['tensors']) == 7 and trace['tensors'][-1]['values'] == first['int8'], '探针与旧试验不一致')
    trip.send(f"study/{study['id']}/probe/missing", status=404)
    return '重放 7 个张量，输出匹配冻结试验'


def qualify(trip):
    good = trip.qualified()
    need(good['status'] == 'pass', f"样例应通过：{good['findings']}")
    policy = trip.payload['policy']
    policy['cohorts'][0]['min_rows'] = 5
    missing = trip.send('qualify', {'study': good['study'], **policy})
    need(missing['status'] == 'insufficient', '稀有群覆盖不足应待补')
    policy['overall']['max_abs'] = 0
    bad = trip.send('qualify', {'study': good['study'], **policy})
    need(bad['status'] == 'rejected', '已有超限证据优先判退回')
    trip.send('activate', {'name': 'amber-cpu', 'expected_revision': 0, 'qualification': bad['id']}, status=422)
    return '同一试验的三个政策结果：通过、待补、退回'


def activate(trip):
    revision = trip.activate()
    body = {'name': 'amber-cpu', 'expected_revision': 0, 'qualification': revision['qualification']}
    trip.send('activate', body, status=409)
    need(len(trip.send('berths/amber-cpu')) == 1, '版本竞争可重复激活')
    return '激活 v1，拒绝过时版本'


def score(trip):
    trip.send('score', {'name': 'amber-cpu', 'features': trip.payload['features']}, status=404)
    revision = trip.activate()
    result = trip.score()
    trip.send('score', {'name': 'amber-cpu', 'features': [0]}, status=422)
    need(result['revision'] == 1 and result['qualification'] == revision['qualification'], '推理未绑定发布快照')
    return f"v1 推理类别 {result['class']}，logits={result['logits']}"


def restore(trip):
    first = trip.activate()
    previous = trip.score()
    policy = trip.payload['policy']['overall']
    policy['max_abs'] += .1
    second = trip.activate(1)
    need(second['qualification'] != first['qualification'], '第二份资格应有新政策')
    trip.send('restore', {'name': 'other', 'expected_revision': 0, 'restore_revision': 1}, status=422)
    restored = trip.send('restore', {'name': 'amber-cpu', 'expected_revision': 2, 'restore_revision': 1})
    current = trip.score()
    need(restored['restored_from'] == 1 and current['revision'] == 3 and current['plan'] == previous['plan'], '恢复未绑定历史')
    return 'v3 恢复 v1 的资格与计划'


def restart():
    with TemporaryDirectory(prefix='crystal-restart-') as directory:
        path = Path(directory) / 'restart.sqlite3'
        with server(path) as client:
            trip = Trip(client)
            trip.activate()
            previous = trip.score()
        with server(path) as client:
            trip = Trip(client)
            need(trip.score() == previous, '重启改变发布证据或输出')
            trip.send('restore', {'name': 'amber-cpu', 'expected_revision': 1, 'restore_revision': 1}, status=422)
    return '重启前后推理数值和发布快照逐项相同'


def qualify_candidate(trip):
    variant = copy.deepcopy(trip.payload['graph'])
    variant['title'] = '琥珀残差图·候选'
    variant['nodes'][0]['weights'][0] = [1.32, -0.96, 0.18]
    variant['nodes'][0]['bias'] = [0.14, -0.06]
    variant['nodes'][5]['weights'][1] = [0.12, 0.94, 0.1, -0.14]
    graph_id = trip.send('graph', variant)['id']
    fitted = trip.send('fit', {'graph': graph_id, 'corpus': trip.corpus('fit')})
    plan = trip.send('plan', {'graph': graph_id, 'fit': fitted['id']})
    study = trip.send('study', {'plan': plan['id'], 'holdout': trip.corpus('holdout')})
    qualified = trip.send('qualify', {'study': study['id'], **trip.payload['policy']})
    need(qualified['status'] == 'pass', '候选计划未通过资格')
    return qualified


def check_tally(report, tally):
    need(report['exposures'] == len(tally), '曝光总分母与唯一请求键数不符')
    for arm in ('control', 'candidate'):
        keys = [k for k, reply in tally.items() if reply['arm'] == arm]
        detail = report['arms'][arm]
        need(detail['exposures'] == len(keys), f'{arm} 曝光分母与实际请求不符')
        for request_key in keys:
            need(detail['revision'] == tally[request_key]['revision']
                 and detail['plan'] == tally[request_key]['plan'], f'{arm} 曝光版本与实际使用版本不符')


def trial():
    with TemporaryDirectory(prefix='crystal-trial-') as directory:
        path = Path(directory) / 'trial.sqlite3'
        with server(path) as alpha, server(path) as beta:
            trip = Trip(alpha)
            trip.activate()
            control_plan = trip.score()['plan']
            candidate = qualify_candidate(trip)
            batch = alpha.send('trial', {'name': 'amber-cpu', 'expected_revision': 1,
                                         'candidate': candidate['id'], 'ratio': 0.25, 'seconds': 3600})
            need(batch['control_revision'] == 1 and batch['candidate_revision'] == 2
                 and batch['state'] == 'active', '批次未固定对照、候选版本与比例')
            alpha.send('activate', {'name': 'amber-cpu', 'expected_revision': 2,
                                    'qualification': candidate['id']}, status=409)
            alpha.send('restore', {'name': 'amber-cpu', 'expected_revision': 2, 'restore_revision': 1}, status=409)
            alpha.send('trial', {'name': 'amber-cpu', 'expected_revision': 2, 'candidate': candidate['id'],
                                 'ratio': 0.5, 'seconds': 60}, status=409)
            plain = trip.score()
            need(plain['revision'] == 1 and plain['plan'] == control_plan, '试跑期间无批次推理未固定对照')
            pools = {'control': [], 'candidate': []}
            for i in range(40):
                request_key = f'key-{i:02}'
                arm = 'candidate' if assign(batch['id'], request_key) < batch['ratio'] else 'control'
                pools[arm].append(request_key)
            need(len(pools['control']) >= 3 and len(pools['candidate']) >= 2, '演练键未覆盖两个手臂')
            feats = trip.payload['features']
            tally = {}

            def hit(client, request_key, features=feats, status=200):
                return client.send('score', {'name': 'amber-cpu', 'batch': batch['id'],
                                             'request_key': request_key, 'features': features}, status=status)

            first = hit(alpha, pools['control'][0])
            need(first['exposure'] == 'counted' and first['arm'] == 'control', '首次请求未计入对照曝光')
            duplicate = hit(beta, pools['control'][0])
            need(all(duplicate[field] == first[field] for field in ('arm', 'revision', 'plan', 'logits', 'class')),
                 '跨进程重复请求归因不一致')
            need(duplicate['exposure'] == 'replay', '跨进程重复请求被重复计入曝光')
            tally[pools['control'][0]] = first
            burst = []
            threads = [Thread(target=lambda: burst.append(hit(alpha, pools['candidate'][0]))) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            need(len(burst) == 8 and sum(reply['exposure'] == 'counted' for reply in burst) == 1,
                 '并发重复请求曝光不为一次')
            need(all(reply['arm'] == 'candidate' and reply['revision'] == 2
                     and reply['plan'] == burst[0]['plan'] and reply['logits'] == burst[0]['logits']
                     for reply in burst), '并发重复请求归因不一致')
            tally[pools['candidate'][0]] = burst[0]
            changed = [feats[0] + 0.5, *feats[1:]]
            hit(alpha, pools['control'][0], changed, status=409)
            for request_key in (pools['control'][1], pools['candidate'][1]):
                tally[request_key] = hit(alpha, request_key)
            withdrawn = alpha.send('withdraw', {'name': 'amber-cpu', 'batch': batch['id']})
            need(withdrawn['state'] == 'withdrawn' and withdrawn['recovery_revision'] == 3, '撤回未追加恢复版本')
            replay = hit(alpha, pools['candidate'][0])
            need(replay['exposure'] == 'replay' and replay['arm'] == 'candidate' and replay['revision'] == 2
                 and replay['plan'] == tally[pools['candidate'][0]]['plan']
                 and replay['batch_state'] == 'withdrawn', '撤回后有效重试未保持原归因')
            hit(alpha, pools['candidate'][0], changed, status=409)
            fresh = hit(alpha, pools['control'][2])
            need(fresh['arm'] == 'recovery' and fresh['exposure'] == 'excluded' and fresh['revision'] == 3
                 and fresh['plan'] == control_plan, '撤回后新请求未使用恢复计划')
            plain = trip.score()
            need(plain['revision'] == 3 and plain['plan'] == control_plan, '撤回后通道未恢复对照')
            check_tally(alpha.send(f"trials/{batch['id']}"), tally)
        with server(path) as gamma:
            trip = Trip(gamma)
            replay = gamma.send('score', {'name': 'amber-cpu', 'batch': batch['id'],
                                          'request_key': pools['candidate'][0], 'features': feats})
            need(replay['exposure'] == 'replay' and replay['arm'] == 'candidate' and replay['revision'] == 2
                 and replay['plan'] == tally[pools['candidate'][0]]['plan'], '重启后重试未保持原归因')
            check_tally(gamma.send(f"trials/{batch['id']}"), tally)
            short = gamma.send('trial', {'name': 'amber-cpu', 'expected_revision': 3,
                                         'candidate': candidate['id'], 'ratio': 0.5, 'seconds': 1})
            need(short['control_revision'] == 3 and short['candidate_revision'] == 4, '新批次未绑定当前通道版本')
            deadline = time.time() + 8
            while time.time() < deadline:
                detail = gamma.send(f"trials/{short['id']}")
                if detail['state'] == 'expired':
                    break
                time.sleep(0.2)
            need(detail['state'] == 'expired' and detail['exposures'] == 0, '到期批次状态不明确')
            gamma.send('score', {'name': 'amber-cpu', 'batch': short['id'], 'request_key': 'late-1',
                                 'features': feats}, status=410)
            gamma.send('withdraw', {'name': 'amber-cpu', 'batch': short['id']}, status=409)
    return '跨进程重复、在途撤回与重启重试下，曝光分母与实际使用版本相符'


WORKFLOWS = {name: fn for name, fn in [('orient',orient), ('graph',graph), ('corpus',corpus), ('fit',fit),
    ('compile',compile_graph), ('compare',compare), ('probe',probe), ('qualify',qualify),
    ('activate',activate), ('score',score), ('restore',restore), ('restart',restart), ('trial',trial)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=[*WORKFLOWS, 'all'])
    selected = parser.parse_args().workflow
    for name in WORKFLOWS if selected == 'all' else [selected]:
        action = WORKFLOWS[name]
        result = action() if action in (restart, trial) else isolated(lambda client: action(Trip(client)))
        print(f'{name}: {result}', flush=True)


if __name__ == '__main__':
    main()
