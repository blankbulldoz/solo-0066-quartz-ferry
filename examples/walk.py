"""Run bounded, public-HTTP walkthroughs with synthetic production inputs."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.client import isolated, server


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

    def features(self):
        return self.payload['features']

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


BRANCH = {'cut': {'junction': 'join', 'left': 'left', 'right': 'right'}}


def branch_study(trip):
    fixture = trip.send('demo/branch')
    graph = trip.send('graph', fixture['graph'])['id']
    fit_id = trip.send('fit', {'graph': graph, 'corpus': trip.send('corpus', fixture['fit'])['id']})['id']
    plan_id = trip.send('plan', {'graph': graph, 'fit': fit_id})['id']
    return trip.send('study', {'plan': plan_id, 'holdout': trip.send('corpus', fixture['holdout'])['id']})


def intervene(trip):
    study = branch_study(trip)
    cut = BRANCH['cut']
    witness = {
        'branch-01': 'right_only', 'branch-02': 'joint_required',
        'branch-03': 'compensating', 'branch-04': 'stable',
    }
    verdicts = {}
    for row_id, expected in witness.items():
        report = trip.send('intervene', {'study': study['id'], 'row': row_id, 'cuts': [cut]})
        detail = report['cuts'][0]
        need(detail['classification']['verdict'] == expected,
             f'{row_id} 应为 {expected}，实际 {detail["classification"]["verdict"]}')
        verdicts[row_id] = detail
    right = verdicts['branch-01']['classification']
    need(right['original'] != right['reference'] and right['left'] != right['reference']
         and right['right'] == right['reference'] and right['joint'] == right['reference'],
         'branch-01 的右侧单独干预应恢复参考类别')
    need(verdicts['branch-01']['probe_errors']['larger_side'] == 'left',
         'branch-01 的探针更大误差应在左侧而恢复来自右侧')
    need(verdicts['branch-01']['accounting']['left']['other_consumers'] == ['tag'],
         '左侧替换应披露 tag 分支外消费')
    need(verdicts['branch-01']['accounting']['right']['other_consumers'] == [],
         '右侧替换不应产生额外分支外消费')
    need({'tag', 'join', 'mix', 'logits'} <= set(verdicts['branch-01']['accounting']['joint']['downstream_changed']),
         '联合干预应按依赖重算 tag、汇合与输出，不能借用旧缓存')
    joint = verdicts['branch-02']
    need(joint['classification']['left'] != joint['classification']['reference']
         and joint['classification']['right'] != joint['classification']['reference']
         and joint['classification']['joint'] == joint['classification']['reference'],
         'branch-02 需要两侧联合干预')
    need(not joint['effects']['additive_matches_joint'], 'branch-02 的单侧效应相加不应等于联合作用')
    comp = verdicts['branch-03']
    need(comp['classification']['original'] == comp['classification']['reference']
         and comp['classification']['left'] != comp['classification']['reference']
         and comp['classification']['right'] != comp['classification']['reference']
         and comp['classification']['joint'] == comp['classification']['reference'],
         'branch-03 应显示两侧在汇合处抵消')
    need(comp['routes']['joint']['junction']['max_abs'] < comp['routes']['original']['junction']['max_abs'],
         'branch-03 的联合汇合误差应低于原路线')
    trip.send('intervene', {'study': study['id'], 'row': 'branch-01',
                            'cuts': [{'junction': 'join', 'left': 'trim', 'right': 'right'}]}, status=422)
    trip.send('intervene', {'study': study['id'], 'row': 'branch-01',
                            'cuts': [{'junction': 'join', 'left': 'in', 'right': 'right'}]}, status=422)
    trip.send('intervene', {'study': study['id'], 'row': 'branch-01',
                            'cuts': [{'junction': 'mix', 'left': 'left', 'right': 'tag'}]}, status=422)
    trip.send('intervene', {'study': study['id'], 'row': 'branch-01',
                            'cuts': [cut, cut]}, status=422)
    trip.send('intervene', {'study': study['id'], 'row': 'branch-99', 'cuts': [cut]}, status=404)
    return ('四行分别给出右侧单侧可恢复、需联合干预、汇合抵消与稳定对照；'
            '祖先关系、非 Add 汇合点、重复切入点和未知样本均被拒绝')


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


WORKFLOWS = {name: fn for name, fn in [('orient',orient), ('graph',graph), ('corpus',corpus), ('fit',fit),
    ('compile',compile_graph), ('compare',compare), ('probe',probe), ('intervene',intervene),
    ('qualify',qualify), ('activate',activate), ('score',score), ('restore',restore), ('restart',restart)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=[*WORKFLOWS, 'all'])
    selected = parser.parse_args().workflow
    for name in WORKFLOWS if selected == 'all' else [selected]:
        action = WORKFLOWS[name]
        result = action() if action is restart else isolated(lambda client: action(Trip(client)))
        print(f'{name}: {result}', flush=True)


if __name__ == '__main__':
    main()
