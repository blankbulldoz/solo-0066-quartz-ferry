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


def incremental(trip):
    graph_id = trip.graph()
    frozen = trip.study()
    features = {'a': [.8, .2, .5], 'b': [.04, .9, .2], 'c': [1.6, 1.9, -.4],
                'd': [.45, .15, .8], 'e': [.2, .8, .3], 'pk': [3, -1, -2], 'pk2': [.55, .35, .6]}

    def rows_of(ids, override=None):
        override = override or {}
        return [{'id': row_id, 'cohort': 'common', 'features': override.get(row_id, features[row_id])}
                for row_id in ids]

    def batch(ids, percentile, override=None):
        corpus = trip.send('corpus', {'title': '对照语料', 'role': 'fit', 'width': 3,
                                      'rows': rows_of(ids, override)})
        return trip.send('fit', {'graph': graph_id, 'corpus': corpus['id'], 'percentile': percentile})

    first = trip.send('shard', {'graph': graph_id, 'shard': 's1', 'rows': rows_of(['a', 'b'])})
    need(first['walked'] == 2 and not first['idempotent'], '首个分片应只走两行浮点图')
    again = trip.send('shard', {'graph': graph_id, 'shard': 's1', 'rows': rows_of(['b', 'a'])})
    need(again['idempotent'] and again['walked'] == 0, '相同分片被重复计算')
    mid = trip.send('snapshot', {'graph': graph_id, 'percentile': 50})
    need(mid['ranges'] == batch(['a', 'b'], 50)['ranges'], '两行快照与批拟合不一致')
    need(mid['ranges']['in']['rank'] == 3, '两行时所取秩错误')
    trip.send('shard', {'graph': graph_id, 'shard': 's2', 'rows': rows_of(['c', 'd'])})
    grown = trip.send('snapshot', {'graph': graph_id, 'percentile': 50})
    need(grown['ranges'] == batch(['a', 'b', 'c', 'd'], 50)['ranges'], '排序改变后快照与批拟合不一致')
    need(grown['ranges']['in']['rank'] == 6 and grown['ranges']['in']['observations'] == 12, '排序改变分位后秩未更新')

    overlap = trip.send('shard', {'graph': graph_id, 'shard': 's3', 'rows': rows_of(['c', 'e'])})
    need(overlap['reused'] == 1 and overlap['walked'] == 1, '重叠行未复用既有观测')
    dropped = trip.send('withdraw', {'graph': graph_id, 'shard': 's2'})
    need(dropped['kept'] == 1 and dropped['dropped'] == 1, '重叠行引用计数错误')
    shrunk = trip.send('snapshot', {'graph': graph_id, 'percentile': 85})
    need(shrunk['ranges'] == batch(['a', 'b', 'c', 'e'], 85)['ranges'], '撤回重叠分片后快照与批拟合不一致')
    need(shrunk['ranges']['in']['observations'] == 12, '撤回后观测数错误')

    trip.send('shard', {'graph': graph_id, 'shard': 's4', 'rows': rows_of(['pk'])})
    peaked = trip.send('snapshot', {'graph': graph_id, 'percentile': 100})
    need(peaked['ranges']['in']['max'] == 3.0, '峰值未进入快照')
    conflict = {'graph': graph_id, 'shard': 's5', 'rows': rows_of(['pk'], {'pk': [.3, .1, .2]})}
    trip.send('shard', conflict, status=422)
    fixed = trip.send('shard', {**conflict, 'replace': True})
    need(fixed['replaced'] == 1 and fixed['walked'] == 0, '更正未只重走受影响行')
    corrected = trip.send('snapshot', {'graph': graph_id, 'percentile': 100})
    need(corrected['ranges']['in']['max'] == 1.9, '更正后峰值未下降')
    need(corrected['ranges'] == batch(['a', 'b', 'c', 'e', 'pk'], 100, {'pk': [.3, .1, .2]})['ranges'],
         '更正峰值后快照与批拟合不一致')

    moved = {'graph': graph_id, 'shard': 's4', 'rows': rows_of(['pk2'])}
    trip.send('shard', moved, status=422)
    need(trip.send('shard', {**moved, 'replace': True})['walked'] == 1, '替换分片应只走新增行')
    final = trip.send('snapshot', {'graph': graph_id, 'percentile': 100})
    need(final['ranges'] == batch(['a', 'b', 'c', 'e', 'pk', 'pk2'], 100, {'pk': [.3, .1, .2]})['ranges'],
         '替换分片后快照与批拟合不一致')
    need(final['shards'] == ['s1', 's3', 's4', 's5'], '快照构成分片不符')

    plan = trip.send('plan', {'graph': graph_id, 'fit': final['id']})
    compared = trip.send('study', {'plan': plan['id'], 'holdout': trip.corpus('holdout')})
    need(len(plan['instructions']) == 6 and compared['overall']['count'] == 12, '快照无法进入既有编译对照流程')
    first_row = frozen['rows'][0]
    trace = trip.send(f"study/{frozen['id']}/probe/{first_row['id']}")
    need(trace['tensors'][-1]['values'] == first_row['int8'], '旧计划重放结果改变')

    listed = trip.send(f'shards/{graph_id}')
    need([item['shard'] for item in listed] == ['s1', 's3', 's4', 's5'], '分片目录不符')
    trip.send('withdraw', {'graph': graph_id, 'shard': 'absent'}, status=404)
    for shard in ('s1', 's3', 's4', 's5'):
        trip.send('withdraw', {'graph': graph_id, 'shard': shard})
    trip.send('snapshot', {'graph': graph_id}, status=422)
    return '三种场景快照均与批拟合逐张量一致，更正只重走受影响行'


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
    ('compile',compile_graph), ('compare',compare), ('probe',probe), ('qualify',qualify),
    ('activate',activate), ('score',score), ('restore',restore), ('restart',restart),
    ('incremental',incremental)]}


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
