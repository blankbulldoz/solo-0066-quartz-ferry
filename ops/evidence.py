"""通过公开 HTTP 接口构造图→语料→尺度→计划→对照→资格的完整证据链。"""
from ops import config
from ops.httpcli import HttpError, api, request


def demo_payload(base):
    return api(base, 'demo')


def build_lineage(base, percentile, policy=None):
    """在任一实例上登记一条完整证据链，返回各内容身份与摘要。"""
    payload = demo_payload(base)
    policy = policy or payload['policy']
    graph_id = api(base, 'graph', payload['graph'])['id']
    fit_corpus = api(base, 'corpus', payload['fit'])['id']
    holdout_corpus = api(base, 'corpus', payload['holdout'])['id']
    fitted = api(base, 'fit', {'graph': graph_id, 'corpus': fit_corpus, 'percentile': percentile})
    plan = api(base, 'plan', {'graph': graph_id, 'fit': fitted['id']})
    study = api(base, 'study', {'plan': plan['id'], 'holdout': holdout_corpus})
    qualification = api(base, 'qualify', {'study': study['id'], **policy})
    return {
        'percentile': percentile,
        'graph': graph_id,
        'fit_corpus': fit_corpus,
        'holdout_corpus': holdout_corpus,
        'fit': fitted['id'],
        'plan': plan['id'],
        'study': study['id'],
        'qualification': qualification['id'],
        'qualification_status': qualification['status'],
        'overall': study['overall'],
        'features': payload['features'],
        'abi': plan['abi'],
        'labels': plan['labels'],
    }


def activate(base, name, expected_revision, qualification_id):
    return api(base, 'activate', {'name': name, 'expected_revision': expected_revision,
                                  'qualification': qualification_id})


def restore(base, name, expected_revision, restore_revision):
    return api(base, 'restore', {'name': name, 'expected_revision': expected_revision,
                                 'restore_revision': restore_revision})


def current_revision(base, name):
    return api(base, f'berths/{name}')[0]


def score(base, name, features, headers=None):
    status, body = request(base, 'score', {'name': name, 'features': features},
                           headers=headers, timeout=15)
    if status >= 400:
        raise HttpError(status, body, base + '/score')
    return body


def candidate_probe(base, qualification_id, features):
    status, body = request(base, '/ops/candidate-probe',
                           {'qualification': qualification_id, 'features': features}, timeout=8)
    if status >= 400:
        raise HttpError(status, body, base + '/ops/candidate-probe')
    return body


def health(base):
    status, body = request(base, '/ops/healthz', timeout=4)
    return status == 200, body


def build_expectations(bases, qualification_id, feature_sets):
    """预期数值由健康实例上的真实探针产生，并要求各实例结果逐项一致。"""
    expected = []
    for features in feature_sets:
        readings = []
        for base in bases:
            readings.append(candidate_probe(base, qualification_id, features))
        reference = readings[0]
        for other in readings[1:]:
            if other['logits'] != reference['logits'] or other['plan'] != reference['plan']:
                raise RuntimeError(f'实例间探针不一致：{reference} != {other}')
        expected.append({'features': features, 'plan': reference['plan'],
                         'logits': reference['logits'], 'class': reference['class'],
                         'clipped': reference['clipped']})
    return expected


def berth_history(base, name=config.BERTH_NAME):
    return api(base, f'berths/{name}')
