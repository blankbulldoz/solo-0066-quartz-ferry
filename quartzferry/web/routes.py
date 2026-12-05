"""Explicit HTTP endpoint routing shared by the console and walkthrough."""
from quartzferry.storage.objects import KINDS
from quartzferry.values import Rejected, key


PREFIX = '/qf/v1/'


def read(service, parts):
    first, *tail = parts
    if first == 'demo' and not tail:
        from examples.payloads import demo
        return demo()
    if first == 'targets' and not tail:
        return service.targets()
    if first == 'target-verification' and len(tail) == 1:
        return service.target_verify(key(tail[0], '通道名'))
    if first == 'target-study' and len(tail) == 3 and tail[1] == 'probe':
        return service.target_probe(tail[0], tail[2])
    if first == 'berths':
        if not tail:
            return service.revisions.names()
        if len(tail) == 1:
            return service.revisions.history(key(tail[0], '通道名'))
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
              'restore': service.restore, 'score': service.score,
              'target-adapt': service.target_adapt, 'target-suggest': service.target_suggest,
              'target-study': service.target_study, 'target-qualify': service.target_qualify,
              'target-activate': service.target_activate, 'target-score': service.target_score,
              'target-verify': lambda payload: service.target_verify(payload.get('name'))}
    if len(parts) == 1 and parts[0] in routes:
        return routes[parts[0]](body)
    raise Rejected('路径不存在', 404)
