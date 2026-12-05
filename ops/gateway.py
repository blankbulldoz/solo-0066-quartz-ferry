"""本机入口网关：把新请求转发给当前实例组，切换按状态文件原子改写。

- 组内两个实例轮询；活动组对所有请求一致。
- 切换 /ops/switch 以临时文件 rename 原子提交，并在访问日志记录切流事件。
- 每个请求落一行 JSON：时间、上游实例、响应状态、回显版本与计划、耗时。
- X-QF-Hold: <秒> 是显式演示钩子：上游已返回后仍保持连接不结束，
  用于把一个“在途请求”跨过切换时刻，验证它用的是进入时固定的旧版本。
"""
import http.client
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from ops.config import GROUPS, gateway_access_log, now_iso

OPS_PREFIX = '/ops/'


class Gateway:
    def __init__(self, run_name, initial_group):
        self.run_name = run_name
        self.state_path = Path(gateway_access_log(run_name)).parent / 'gateway-state.json'
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.cursors = {group: 0 for group in GROUPS}
        self.lock = threading.Lock()
        self._write_state(initial_group, 'gateway-start', None)
        self.log_lock = threading.Lock()

    def _write_state(self, group, reason, detail):
        if group not in GROUPS:
            raise ValueError(f'未知实例组 {group}')
        tmp = self.state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'active': group, 'updated_at': now_iso(),
                                   'reason': reason, 'detail': detail}, ensure_ascii=False))
        os.replace(tmp, self.state_path)

    def state(self):
        return json.loads(self.state_path.read_text())

    def switch(self, group, reason, detail=None):
        with self.lock:
            previous = self.state()['active']
            if group == previous:
                return previous, previous
            self._write_state(group, reason, detail)
            event = {'event': 'switch', 'at': now_iso(), 'from': previous, 'to': group,
                     'reason': reason, 'detail': detail}
            self.append_log(event)
            return previous, group

    def pick(self, group):
        with self.lock:
            ports = GROUPS[group]
            port = ports[self.cursors[group] % len(ports)]
            self.cursors[group] += 1
            return port

    def append_log(self, record):
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self.log_lock:
            with open(gateway_access_log(self.run_name), 'a', encoding='utf-8') as handle:
                handle.write(line + '\n')


def make_server(run_name, initial_group, port):
    gateway = Gateway(run_name, initial_group)

    class Handler(BaseHTTPRequestHandler):
        server_version = 'QFGateway/1.0'

        def do_GET(self):
            self.proxy()

        def do_POST(self):
            self.proxy()

        def read_body(self):
            length = int(self.headers.get('Content-Length') or '0')
            return self.rfile.read(length) if length else b''

        def handle_ops(self, verb, path):
            if path == OPS_PREFIX + 'state' and verb == 'GET':
                self.answer(200, gateway.state())
                return True
            if path == OPS_PREFIX + 'switch' and verb == 'POST':
                body = json.loads(self.read_body() or b'{}')
                try:
                    previous, current = gateway.switch(body['group'],
                                                       body.get('reason', 'manual'),
                                                       body.get('detail'))
                except (KeyError, ValueError) as error:
                    self.answer(400, {'error': str(error)})
                    return True
                self.answer(200, {'ok': True, 'from': previous, 'to': current, 'at': now_iso()})
                return True
            return False

        def proxy(self):
            verb = self.command
            path = urlsplit(self.path).path
            if path.startswith(OPS_PREFIX):
                if self.handle_ops(verb, path):
                    return
                self.answer(404, {'error': '未知网关操作'})
                return
            active = gateway.state()['active']
            port = gateway.pick(active)
            hold = 0.0
            try:
                hold = float(self.headers.get('X-QF-Hold') or '0')
            except ValueError:
                hold = 0.0
            hold = max(0.0, min(hold, 10.0))
            length = int(self.headers.get('Content-Length') or '0')
            payload = self.rfile.read(length) if length else b''
            started = time.time()
            started_at = now_iso()
            status, ctype, raw, upstream_error = self.forward(port, verb, path, payload)
            revision = plan_id = None
            if ctype and ctype.split(';', 1)[0].strip() == 'application/json':
                try:
                    parsed = json.loads(raw)
                    revision = parsed.get('revision')
                    plan_id = parsed.get('plan')
                except ValueError:
                    pass
            record = {'event': 'request', 'at': started_at, 'verb': verb, 'path': path,
                      'group': active, 'upstream_port': port, 'status': status,
                      'revision': revision, 'plan': plan_id,
                      'upstream_ms': round((time.time() - started) * 1000, 3),
                      'hold_s': hold, 'upstream_error': upstream_error}
            if hold:
                # 在途演示钩子：响应头先发出、响应体扣住不发，客户端保持在读取中，
                # 连接跨过切换时刻后才结束；该请求进入时固定的版本不会改变。
                self.send_response(status)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(raw)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.flush()
                time.sleep(hold)
                self.wfile.write(raw)
            else:
                self.send_raw(status, ctype, raw)
            record['completed_at'] = now_iso()
            record['total_ms'] = round((time.time() - started) * 1000, 3)
            gateway.append_log(record)

        def forward(self, port, verb, path, payload):
            headers = {'Content-Type': self.headers.get('Content-Type') or 'application/json'}
            try:
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
                conn.request(verb, path, body=payload if payload else None, headers=headers)
                response = conn.getresponse()
                raw = response.read()
                ctype = response.headers.get('Content-Type', 'application/octet-stream')
                status = response.status
                conn.close()
                return status, ctype, raw, None
            except (OSError, http.client.HTTPException) as error:
                body = json.dumps({'error': f'上游 {port} 不可用：{error}'}, ensure_ascii=False).encode()
                return 502, 'application/json', body, str(error)

        def answer(self, status, value):
            raw = json.dumps(value, ensure_ascii=False).encode()
            self.send_raw(status, 'application/json; charset=utf-8', raw)

        def send_raw(self, status, ctype, raw):
            self.send_response(status)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            pass

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    import argparse
    from ops.config import GATEWAY_PORT
    parser = argparse.ArgumentParser(description='晶渡本机入口网关')
    parser.add_argument('--run', required=True)
    parser.add_argument('--initial', default='blue', choices=tuple(GROUPS))
    parser.add_argument('--port', type=int, default=GATEWAY_PORT)
    args = parser.parse_args()
    with make_server(args.run, args.initial, args.port) as server:
        print(f'晶渡入口网关 http://127.0.0.1:{args.port} 初始实例组={args.initial}', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
