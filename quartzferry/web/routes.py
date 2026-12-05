"""Explicit HTTP endpoint routing shared by the console and walkthrough."""
from quartzferry.storage.objects import KINDS
from quartzferry.values import Rejected, key


PREFIX = '/qf/v1/'


def read(service, parts):
    first, *tail = parts
    if first == 'demo' and not tail:
        from examples.payloads import demo
        return demo()
    if first == 'berths':
        if not tail:
            return service.revisions.names()
        if len(tail) == 1:
            return service.revisions.history(key(tail[0], '通道名'))
    if first == 'trials':
        if not tail:
            return service.trials_listing()
        if len(tail) == 1:
            return service.trial_detail(tail[0])
    if first in KINDS:
        if not tail:
            return service.objects.shelf(first)
        if len(tail) == 1:
            return {'id': tail[0], **service.objects.get(first, tail[0])}
        if first == 'study' and len(tail) == 3 and tail[1] == 'probe':
            return service.probe(tail[0], tail[2])
    raise Rejected('路径不存在', 404)


def write(service, parts, body):
    routes = {'graph': service.graph, 'corpus': service.corpus, 'fit': service.fit, 'plan': service.plan,
              'study': service.study, 'qualify': service.qualify, 'activate': service.activate,
              'restore': service.restore, 'score': service.score, 'trial': service.open_trial,
              'withdraw': service.withdraw}
    if len(parts) == 1 and parts[0] in routes:
        return routes[parts[0]](body)
    raise Rejected('路径不存在', 404)
