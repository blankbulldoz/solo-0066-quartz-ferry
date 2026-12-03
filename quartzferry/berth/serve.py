"""Pin a single publication revision before evaluating a request."""
from quartzferry.graph.floating import winner
from quartzferry.precision.execute import walk
from quartzferry.values import key


def score(objects, revisions, body):
    name = key(body.get('name'), '通道名')
    pinned = revisions.current(name)
    qualification = objects.get('qualification', pinned['qualification'])
    plan = objects.get('plan', qualification['plan'])
    datapoint = walk(plan, body.get('features'))[plan['output']]
    logits = datapoint['values']
    return {**pinned, 'plan': qualification['plan'], 'logits': logits,
            'class': plan['labels'][winner(logits)], 'clipped': datapoint['clipped']}
