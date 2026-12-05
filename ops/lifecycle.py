"""实例与网关的进程生命周期：真实子进程、pidfile、日志、存活等待、优雅停止。"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ops import config
from ops.httpcli import HttpError, request

ROOT = config.ROOT


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_pid(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        pid = int(path.read_text().strip())
    except ValueError:
        return None
    return pid if _alive(pid) else None


def _wait_health(port, timeout=8.0):
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        try:
            status, body = request(f'http://127.0.0.1:{port}', '/ops/healthz', timeout=2)
            if status == 200 and body.get('ok'):
                return body
        except HttpError as error:
            last_error = error
        time.sleep(0.15)
    raise RuntimeError(f'端口 {port} 存活检查超时：{last_error}')


def start_instance(run_name, group, port, faulty=False):
    pid = _read_pid(config.instance_pidfile(run_name, group, port))
    if pid is not None:
        return {'port': port, 'pid': pid, 'already': True}
    log_path = config.instance_log(run_name, group, port)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONUNBUFFERED': '1'}
    if faulty:
        env['QF_PROBE_BIAS'] = '1'
    else:
        env.pop('QF_PROBE_BIAS', None)
    log_handle = open(log_path, 'ab')
    proc = subprocess.Popen(
        [sys.executable, '-m', 'ops.instance', '--port', str(port), '--db', str(config.shared_db(run_name))],
        cwd=str(ROOT), env=env, stdout=log_handle, stderr=subprocess.STDOUT,
        start_new_session=True, close_fds=True)
    config.instance_pidfile(run_name, group, port).write_text(str(proc.pid))
    health = _wait_health(port)
    return {'port': port, 'pid': proc.pid, 'group': group, 'faulty': faulty, 'health': health}


def stop_instance(run_name, group, port, timeout=6.0):
    pidfile = config.instance_pidfile(run_name, group, port)
    pid = _read_pid(pidfile)
    if pid is None:
        pidfile.unlink(missing_ok=True)
        return {'port': port, 'stopped': False, 'reason': 'not-running'}
    os.kill(pid, signal.SIGTERM)
    deadline = time.time() + timeout
    while time.time() < deadline and _alive(pid):
        time.sleep(0.1)
    if _alive(pid):
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    pidfile.unlink(missing_ok=True)
    return {'port': port, 'stopped': True, 'pid': pid}


def start_group(run_name, group, faulty_ports=()):
    results = []
    for port in config.GROUPS[group]:
        results.append(start_instance(run_name, group, port, faulty=port in faulty_ports))
    return results


def stop_group(run_name, group):
    return [stop_instance(run_name, group, port) for port in config.GROUPS[group]]


def start_gateway(run_name, initial='blue'):
    pid = _read_pid(config.gateway_pidfile(run_name))
    if pid is not None:
        return {'pid': pid, 'already': True}
    log_path = config.gateway_log(run_name)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_path, 'ab')
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONUNBUFFERED': '1'}
    proc = subprocess.Popen(
        [sys.executable, '-m', 'ops.gateway', '--run', run_name, '--initial', initial,
         '--port', str(config.GATEWAY_PORT)],
        cwd=str(ROOT), env=env, stdout=log_handle, stderr=subprocess.STDOUT,
        start_new_session=True, close_fds=True)
    config.gateway_pidfile(run_name).write_text(str(proc.pid))
    deadline = time.time() + 8
    while time.time() < deadline:
        try:
            status, body = request(f'http://127.0.0.1:{config.GATEWAY_PORT}', '/ops/state', timeout=2)
            if status == 200:
                return {'pid': proc.pid, 'state': body}
        except HttpError:
            time.sleep(0.15)
    raise RuntimeError('网关启动超时')


def stop_gateway(run_name):
    pidfile = config.gateway_pidfile(run_name)
    pid = _read_pid(pidfile)
    if pid is None:
        pidfile.unlink(missing_ok=True)
        return {'stopped': False, 'reason': 'not-running'}
    os.kill(pid, signal.SIGTERM)
    deadline = time.time() + 6
    while time.time() < deadline and _alive(pid):
        time.sleep(0.1)
    if _alive(pid):
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    pidfile.unlink(missing_ok=True)
    return {'stopped': True, 'pid': pid}


def preflight_ports():
    """重复执行前的兜底：清掉固定端口上的残留实例/网关进程与过期 pidfile。"""
    import socket
    ports = [p for group_ports in config.GROUPS.values() for p in group_ports] + [config.GATEWAY_PORT]
    cleared = []
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(('127.0.0.1', port)) != 0:
                continue
        # 端口在听：按 pidfile 文件名里的端口号定位属主，优雅停止后兜底强杀。
        owner = None
        for pidfile in config.STATE_ROOT.glob('**/*.pid'):
            if f'port-{port}.pid' not in pidfile.name and not (
                    port == config.GATEWAY_PORT and pidfile.name == 'gateway.pid'):
                continue
            pid = _read_pid(pidfile)
            if pid is None:
                pidfile.unlink(missing_ok=True)
            else:
                owner = (pid, pidfile)
                break
        if owner is None:
            raise RuntimeError(f'端口 {port} 被非本操作台进程占用，请先释放后重试')
        pid, pidfile = owner
        os.kill(pid, signal.SIGTERM)
        deadline = time.time() + 6
        while time.time() < deadline and _alive(pid):
            time.sleep(0.15)
        if _alive(pid):
            os.killpg(os.getpgid(pid), signal.SIGKILL)
            time.sleep(0.2)
        pidfile.unlink(missing_ok=True)
        cleared.append(port)
    return {'cleared': cleared}


def status(run_name):
    rows = []
    for group, ports in config.GROUPS.items():
        for port in ports:
            pid = _read_pid(config.instance_pidfile(run_name, group, port))
            entry = {'group': group, 'port': port, 'pid': pid}
            if pid is not None:
                try:
                    _, entry['health'] = request(f'http://127.0.0.1:{port}', '/ops/healthz', timeout=2)
                except HttpError as error:
                    entry['health'] = {'ok': False, 'error': str(error)}
            rows.append(entry)
    gateway_pid = _read_pid(config.gateway_pidfile(run_name))
    gateway_state = None
    if gateway_pid is not None:
        try:
            _, gateway_state = request(f'http://127.0.0.1:{config.GATEWAY_PORT}', '/ops/state', timeout=2)
        except HttpError as error:
            gateway_state = {'error': str(error)}
    return {'instances': rows, 'gateway_pid': gateway_pid, 'gateway_state': gateway_state,
            'db': str(config.shared_db(run_name))}
