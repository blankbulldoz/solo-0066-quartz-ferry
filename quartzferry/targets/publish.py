"""Bind a qualified target release to a serving berth and score through it."""
from quartzferry.graph.floating import winner
from quartzferry.storage.encoding import identity
from quartzferry.targets.runtime import run_release
from quartzferry.values import Rejected, integer, key


def _load_binding(objects, pinned):
    qualification = objects.get('target_qualification', pinned['qualification'])
    release = objects.get('target_release', qualification['release'])
    if qualification.get('status') != 'pass':
        raise Rejected('该目标资格未获放行')
    if release['target'] != qualification['target'] or qualification['release'] != identity('target_release', release):
        raise Rejected('通道绑定的目标资格与发布件身份不一致', 409)
    return qualification, release


def activate_target(objects, revisions, body):
    name = key(body.get('name'), '通道名')
    expected = integer(body.get('expected_revision'), '预期版本', 0, 2**31 - 1)
    record_id = body.get('qualification')
    if not isinstance(record_id, str):
        raise Rejected('需要目标资格记录 ID')
    qualification = objects.get('target_qualification', record_id)
    if qualification['status'] != 'pass':
        raise Rejected('该目标资格未获放行')
    release = objects.get('target_release', qualification['release'])
    requested_target = body.get('target')
    if requested_target is not None and requested_target != release['target']:
        raise Rejected('请求目标与资格绑定的发布件目标不一致')
    signature = {'input_width': release['contract']['input_width'],
                 'labels': release['contract']['labels']}
    record = revisions.append(name, expected, qualification=record_id, signature=signature)
    return {**record, 'kind': 'target_activation', 'target': release['target'],
            'target_name': release.get('target_name'), 'release': qualification['release'],
            'release_identity': qualification['release'],
            'contract': release['contract'], 'executor': release.get('executor')}


def score_target(objects, revisions, body):
    name = key(body.get('name'), '通道名')
    pinned = revisions.current(name)
    qualification, release = _load_binding(objects, pinned)
    executed = run_release(release, body.get('features'))
    labels = release['contract']['labels']
    logits = executed['logits']
    return {'name': name, 'revision': pinned['revision'],
            'qualification': pinned['qualification'],
            'target': release['target'], 'target_name': release.get('target_name'),
            'release': {'id': qualification['release'], 'identity': qualification['release'],
                        'abi': release['abi'], 'executor': release.get('executor'),
                        'rounding': release.get('rounding'), 'add_rule': release.get('add_rule'),
                        'weight_scale_policy': release.get('weight_scale_policy')},
            'plan': release['lineage']['plan'], 'study': qualification['study'],
            'lineage': release['lineage'],
            'logits': logits, 'class': labels[winner(logits)], 'class_index': executed['class_index'],
            'clipped': executed['clipped_total'],
            'clipped_by_tensor': executed['clipped_by_tensor'],
            'executor': executed['executor']}


def verify_channel(objects, revisions, name):
    """Re-read the pinned revision and recompute the release identity."""
    pinned = revisions.current(name)
    qualification, release = _load_binding(objects, pinned)
    recomputed = identity('target_release', release)
    return {'name': name, 'revision': pinned['revision'],
            'qualification': pinned['qualification'], 'qualification_status': qualification['status'],
            'target': release['target'], 'target_name': release.get('target_name'),
            'release_id': qualification['release'], 'release_identity_recomputed': recomputed,
            'identity_ok': recomputed == qualification['release'],
            'abi': release['abi'], 'executor': release.get('executor'),
            'rounding': release.get('rounding'), 'add_rule': release.get('add_rule'),
            'contract': release['contract'], 'lineage': release['lineage'],
            'instructions': len(release['instructions'])}


def verify_release_body(release):
    """Return the deterministic identity of an in-memory or file-loaded release."""
    return identity('target_release', release)
