"""核对共享库中的通道版本与每个请求实际使用的计划是否一致。"""
import json
import sqlite3

from ops import config


def load_shared_db(run_name):
    db = config.shared_db(run_name)
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    return conn


def berth_snapshot(conn, name=config.BERTH_NAME):
    versions = [dict(row) for row in conn.execute(
        'SELECT name, revision, qualification, restored_from FROM berth_versions '
        'WHERE name = ? ORDER BY revision', (name,))]
    plan_by_qual = {}
    for row in conn.execute("SELECT id, body FROM objects WHERE kind = 'qualification'"):
        plan_by_qual[row['id']] = json.loads(row['body'])['plan']
    for version in versions:
        version['plan'] = plan_by_qual.get(version['qualification'])
    signature = conn.execute('SELECT signature FROM berths WHERE name = ?', (name,)).fetchone()
    return {'name': name,
            'contract_signature': json.loads(signature['signature']) if signature else None,
            'versions': versions,
            'current_revision': versions[-1]['revision'] if versions else 0}


def audit(run_name):
    conn = load_shared_db(run_name)
    snapshot = berth_snapshot(conn)
    expected_plan = {v['revision']: v['plan'] for v in snapshot['versions']}
    log_path = config.gateway_access_log(run_name)
    records = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()] if log_path.exists() else []
    requests_ = [r for r in records if r.get('event') == 'request']
    switches = [r for r in records if r.get('event') == 'switch']
    findings = []
    ok = True
    for record in requests_:
        revision, plan_id = record.get('revision'), record.get('plan')
        if revision is None:
            findings.append({'at': record['at'], 'group': record.get('group'),
                             'port': record.get('upstream_port'), 'path': record.get('path'),
                             'issue': '非推理响应（无版本回显）', 'status': record['status']})
            continue
        db_plan = expected_plan.get(revision)
        match = db_plan == plan_id
        ok = ok and match and record['status'] == 200
        findings.append({'at': record['at'], 'group': record['group'], 'port': record['upstream_port'],
                         'path': record.get('path'),
                         'revision': revision, 'response_plan': plan_id, 'shared_db_plan': db_plan,
                         'match': match, 'status': record['status'], 'hold_s': record.get('hold_s', 0)})
    # 版本单调性与只追加检查。
    revisions = [v['revision'] for v in snapshot['versions']]
    append_only = revisions == list(range(1, len(revisions) + 1))
    return {'run': run_name, 'snapshot': snapshot, 'switch_events': switches,
            'request_count': len(requests_), 'append_only': append_only,
            'every_request_matches_shared_db': ok and append_only, 'findings': findings}
