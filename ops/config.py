"""两台实例组、一个共享持久库、一个本机入口的固定布局。"""
import json
import os
from pathlib import Path

# 两组本机实例，每组两个真实进程；四个进程打开同一个 SQLite 持久库。
GROUPS = {
    'blue': [8701, 8702],
    'green': [8711, 8712],
}
GATEWAY_PORT = 8690
BERTH_NAME = 'amber-cpu'
CHANNEL_FEATURES = [0.7, 0.2, 0.33]          # 演示主输入（wire-01）
PROBE_FEATURES = [[0.1, 0.7, 0.53], [0.8, 0.75, -0.3]]  # wire-02 / wire-03，两计划数值不同
DEFAULT_POLICY_PERCENTILE = 100              # 当前固定计划：P100
CANDIDATE_PERCENTILE = 97                    # 候选计划：P97（同一政策下通过，内容身份不同）

ROOT = Path(__file__).resolve().parent.parent
STATE_ROOT = ROOT / 'ops' / '.state'


def state_dir(run_name):
    return STATE_ROOT / run_name


def shared_db(run_name):
    return state_dir(run_name) / 'shared' / 'crystal.sqlite3'


def instance_pidfile(run_name, group, port):
    return state_dir(run_name) / group / f'port-{port}.pid'


def instance_log(run_name, group, port):
    return state_dir(run_name) / group / f'port-{port}.log'


def gateway_pidfile(run_name):
    return state_dir(run_name) / 'gateway' / 'gateway.pid'


def gateway_log(run_name):
    return state_dir(run_name) / 'gateway' / 'gateway.log'


def gateway_access_log(run_name):
    return state_dir(run_name) / 'gateway' / 'access.jsonl'


def expectations_path(run_name):
    return state_dir(run_name) / 'expectations.json'


def now_iso():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='milliseconds')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def read_json(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def env_flag(name):
    return os.environ.get(name, '') not in ('', '0', 'false', 'False')
