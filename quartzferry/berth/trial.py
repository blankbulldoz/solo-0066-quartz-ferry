"""Keyed trial batches: a pinned control/candidate split with once-only exposure."""
import hashlib
import json
import re
import sqlite3
import time

from quartzferry.graph.floating import winner
from quartzferry.graph.model import signature
from quartzferry.precision.execute import walk
from quartzferry.storage.encoding import encode, identity
from quartzferry.values import Rejected, integer, key, number, vector

DURATION_LIMIT = 7 * 86400
BATCH_ID = re.compile(r'trial-[0-9a-f]{64}')


class Trials:
    """Append-only trial batches and once-only exposure records in shared SQLite."""

    def __init__(self, db):
        self.db = db

    def guard(self, sql, name):
        row = sql.execute("SELECT id FROM trial_batches WHERE name = ? AND state = 'active' AND ends_at > ?",
                          (name, time.time())).fetchone()
        if row is not None:
            raise Rejected('通道已有进行中的试跑批次，请先撤回或等待到期', 409)

    def get(self, batch_id):
        if not isinstance(batch_id, str) or not BATCH_ID.fullmatch(batch_id):
            raise Rejected('批次缺少有效身份', 404)
        with self.db.session() as sql:
            row = sql.execute('SELECT * FROM trial_batches WHERE id = ?', (batch_id,)).fetchone()
        if row is None:
            raise Rejected('未找到试跑批次', 404)
        return dict(row)

    def exposure(self, batch_id, request_key):
        with self.db.session() as sql:
            row = sql.execute('SELECT * FROM trial_exposures WHERE batch_id = ? AND request_key = ?',
                              (batch_id, request_key)).fetchone()
        return dict(row) if row is not None else None

    def record(self, batch_id, request_key, arm, qualification, plan, revision, digest):
        with self.db.session(write=True) as sql:
            try:
                sql.execute('INSERT INTO trial_exposures VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                            (batch_id, request_key, arm, qualification, plan, revision, digest, time.time()))
                return 'counted'
            except sqlite3.IntegrityError:
                row = sql.execute('SELECT features_hash FROM trial_exposures WHERE batch_id = ? AND request_key = ?',
                                  (batch_id, request_key)).fetchone()
                if row is None or row['features_hash'] != digest:
                    raise Rejected('请求键已绑定不同的输入', 409)
                return 'replay'

    def pinned_control(self, name):
        with self.db.session() as sql:
            row = sql.execute("SELECT control_revision FROM trial_batches WHERE name = ? AND state = 'active' "
                              'AND ends_at > ? ORDER BY created_at DESC, id LIMIT 1', (name, time.time())).fetchone()
            if row is None:
                return None
            pinned = sql.execute('SELECT * FROM berth_versions WHERE name = ? AND revision = ?',
                                 (name, row['control_revision'])).fetchone()
        return dict(pinned) if pinned is not None else None

    def listing(self):
        now = time.time()
        with self.db.session() as sql:
            batches = sql.execute('SELECT * FROM trial_batches ORDER BY created_at DESC, id LIMIT 80').fetchall()
            counts = sql.execute('SELECT batch_id, arm, COUNT(*) AS n FROM trial_exposures GROUP BY batch_id, arm').fetchall()
        exposures = {}
        for row in counts:
            exposures.setdefault(row['batch_id'], {})[row['arm']] = row['n']
        return [{**dict(row), 'state': state_of(row, now), 'exposures': exposures.get(row['id'], {})}
                for row in batches]


def state_of(batch, now):
    if batch['state'] == 'withdrawn':
        return 'withdrawn'
    if now > batch['ends_at']:
        return 'expired'
    return 'active'


def assign(batch_id, request_key):
    """Process-independent arm draw in [0, 1) for one batch and request key."""
    digest = hashlib.sha256(f'{batch_id}\t{request_key}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2**64


def create(objects, revisions, trials, body):
    name = key(body.get('name'), '通道名')
    expected = integer(body.get('expected_revision'), '预期版本', 1, 2**31 - 1)
    candidate_id = body.get('candidate')
    check = objects.get('qualification', candidate_id)
    if check['status'] != 'pass':
        raise Rejected('该资格未获放行')
    contract = signature(objects.get('plan', check['plan']))
    ratio = number(body.get('ratio'), '候选流量比例', 0, 1)
    if not 0 < ratio < 1:
        raise Rejected('候选流量比例须严格介于 0 和 1 之间')
    now = time.time()
    ends_at = body.get('ends_at')
    if ends_at is None:
        if body.get('seconds') is None:
            raise Rejected('需要试跑时长或结束时间')
        ends_at = now + integer(body.get('seconds'), '试跑时长', 1, DURATION_LIMIT)
    else:
        ends_at = number(ends_at, '结束时间', 0, 2**40)
    if not now < ends_at <= now + DURATION_LIMIT:
        raise Rejected('结束时间须晚于当前且不超出 7 天')
    with trials.db.session(write=True) as sql:
        trials.guard(sql, name)
        record = revisions.appending(sql, name, expected, qualification=candidate_id, signature=contract)
        control = sql.execute('SELECT qualification FROM berth_versions WHERE name = ? AND revision = ?',
                              (name, expected)).fetchone()
        if control['qualification'] == candidate_id:
            raise Rejected('候选资格与对照相同')
        batch_id = identity('trial', {'name': name, 'control_revision': expected,
                                      'control_qualification': control['qualification'],
                                      'candidate_qualification': candidate_id, 'ratio': ratio,
                                      'created_at': now, 'ends_at': ends_at})
        sql.execute('INSERT INTO trial_batches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (batch_id, name, expected, control['qualification'], record['revision'], candidate_id,
                     ratio, now, ends_at, 'active', None, None, None))
        return {'id': batch_id, 'name': name, 'control_revision': expected,
                'control_qualification': control['qualification'], 'candidate_revision': record['revision'],
                'candidate_qualification': candidate_id, 'ratio': ratio, 'created_at': now,
                'ends_at': ends_at, 'state': 'active'}


def withdraw(objects, revisions, trials, body):
    name = key(body.get('name'), '通道名')
    batch_id = body.get('batch')
    with trials.db.session(write=True) as sql:
        row = sql.execute('SELECT * FROM trial_batches WHERE id = ?', (batch_id,)).fetchone()
        if row is None:
            raise Rejected('未找到试跑批次', 404)
        batch = dict(row)
        if batch['name'] != name:
            raise Rejected('批次不属于该通道')
        now = time.time()
        if batch['state'] != 'active':
            raise Rejected('批次已撤回', 409)
        if now > batch['ends_at']:
            raise Rejected('批次已到期，无需撤回', 409)
        record = revisions.appending(sql, name, batch['candidate_revision'], restore=batch['control_revision'])
        sql.execute("UPDATE trial_batches SET state = 'withdrawn', withdrawn_at = ?, recovery_revision = ?, "
                    'recovery_qualification = ? WHERE id = ?',
                    (now, record['revision'], batch['control_qualification'], batch_id))
        return {**batch, 'state': 'withdrawn', 'withdrawn_at': now,
                'recovery_revision': record['revision'], 'recovery_qualification': batch['control_qualification']}


def score(objects, trials, name, body):
    batch = trials.get(body.get('batch'))
    request_key = key(body.get('request_key'), '请求键')
    if batch['name'] != name:
        raise Rejected('批次不属于该通道')
    state = state_of(batch, time.time())
    if state == 'expired':
        raise Rejected('试跑批次已到期，请查询该批次的核算结果', 410)
    with trials.db.session() as sql:
        saved = sql.execute('SELECT signature FROM berths WHERE name = ?', (name,)).fetchone()
    features = vector(body.get('features'), json.loads(saved['signature'])['input_width'])
    digest = hashlib.sha256(encode(features).encode()).hexdigest()
    exposure = trials.exposure(batch['id'], request_key)
    if exposure is not None:
        if exposure['features_hash'] != digest:
            raise Rejected('请求键已绑定不同的输入', 409)
        return respond(objects, batch, exposure['arm'], exposure['qualification'], exposure['plan'],
                       exposure['revision'], features, request_key, 'replay', state)
    if state == 'withdrawn':
        plan_id = objects.get('qualification', batch['recovery_qualification'])['plan']
        return respond(objects, batch, 'recovery', batch['recovery_qualification'], plan_id,
                       batch['recovery_revision'], features, request_key, 'excluded', state)
    arm = 'candidate' if assign(batch['id'], request_key) < batch['ratio'] else 'control'
    qualification = batch[f'{arm}_qualification']
    plan_id = objects.get('qualification', qualification)['plan']
    result = respond(objects, batch, arm, qualification, plan_id, batch[f'{arm}_revision'],
                     features, request_key, 'counted', state)
    result['exposure'] = trials.record(batch['id'], request_key, arm, qualification, plan_id,
                                       batch[f'{arm}_revision'], digest)
    return result


def respond(objects, batch, arm, qualification, plan_id, revision, features, request_key, exposure, state):
    plan = objects.get('plan', plan_id)
    datapoint = walk(plan, features)[plan['output']]
    logits = datapoint['values']
    return {'name': batch['name'], 'revision': revision, 'qualification': qualification, 'plan': plan_id,
            'logits': logits, 'class': plan['labels'][winner(logits)], 'clipped': datapoint['clipped'],
            'batch': batch['id'], 'arm': arm, 'request_key': request_key, 'exposure': exposure,
            'batch_state': state}


def detail(objects, trials, batch_id):
    batch = trials.get(batch_id)
    with trials.db.session() as sql:
        rows = sql.execute('SELECT arm, COUNT(*) AS exposures, MIN(served_at) AS first_served_at, '
                           'MAX(served_at) AS last_served_at FROM trial_exposures WHERE batch_id = ? GROUP BY arm',
                           (batch['id'],)).fetchall()
    arms = {}
    for arm in ('control', 'candidate'):
        qualification = batch[f'{arm}_qualification']
        arms[arm] = {'revision': batch[f'{arm}_revision'], 'qualification': qualification,
                     'plan': objects.get('qualification', qualification)['plan'],
                     'exposures': 0, 'first_served_at': None, 'last_served_at': None}
    total = 0
    for row in rows:
        total += row['exposures']
        arms[row['arm']].update({'exposures': row['exposures'], 'first_served_at': row['first_served_at'],
                                 'last_served_at': row['last_served_at']})
    report = {**batch, 'state': state_of(batch, time.time()), 'arms': arms, 'exposures': total}
    if batch['recovery_qualification'] is not None:
        report['recovery_plan'] = objects.get('qualification', batch['recovery_qualification'])['plan']
    return report
