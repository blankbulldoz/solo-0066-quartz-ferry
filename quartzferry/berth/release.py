"""Only witnessed qualification can amend a serving berth."""
from quartzferry.graph.model import signature
from quartzferry.values import Rejected, integer, key


def activate(objects, revisions, trials, body):
    name = key(body.get('name'), '通道名')
    expected = integer(body.get('expected_revision'), '预期版本', 0, 2**31 - 1)
    record_id = body.get('qualification')
    check = objects.get('qualification', record_id)
    if check['status'] != 'pass':
        raise Rejected('该资格未获放行')
    plan = objects.get('plan', check['plan'])
    return revisions.append(name, expected, qualification=record_id, signature=signature(plan),
                            guard=trials.guard)


def restore(revisions, trials, body):
    name = key(body.get('name'), '通道名')
    expected = integer(body.get('expected_revision'), '预期版本', 1, 2**31 - 1)
    previous = integer(body.get('restore_revision'), '恢复版本', 1, 2**31 - 1)
    return revisions.append(name, expected, restore=previous, guard=trials.guard)
