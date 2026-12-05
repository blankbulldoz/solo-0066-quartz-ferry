"""Pin a single publication revision before evaluating a request."""
from quartzferry.berth import trial
from quartzferry.graph.floating import winner
from quartzferry.precision.execute import walk
from quartzferry.values import Rejected, key


def score(objects, revisions, trials, body):
    name = key(body.get('name'), '通道名')
    if body.get('batch') is not None:
        return trial.score(objects, trials, name, body)
    if body.get('request_key') is not None:
        raise Rejected('请求键需搭配试跑批次')
    pinned = trials.pinned_control(name) or revisions.current(name)
    qualification = objects.get('qualification', pinned['qualification'])
    plan = objects.get('plan', qualification['plan'])
    datapoint = walk(plan, body.get('features'))[plan['output']]
    logits = datapoint['values']
    return {**pinned, 'plan': qualification['plan'], 'logits': logits,
            'class': plan['labels'][winner(logits)], 'clipped': datapoint['clipped']}
