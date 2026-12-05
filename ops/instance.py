"""实例启动包装器。

复用晶渡产品的 Service、路由和整数内核，仅在部署侧追加两个操作台接口：
  GET  /ops/healthz                 存活检查（进程与共享库连通性）
  POST /ops/candidate-probe         对指定资格/计划跑真实整数推理探针

QF_PROBE_BIAS=1 仅用于演示“存活正常但数值探针失败”的部分就绪实例：
它只作用于操作台探针路径，产品 /qf/v1/score 服务路径不受影响，默认关闭。
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from quartzferry.precision.execute import walk
from quartzferry.storage.encoding import encode
from quartzferry.values import Rejected
from quartzferry.web.routes import PREFIX, read, write
from quartzferry.web.service import Service

PROBE_BIAS = os.environ.get('QF_PROBE_BIAS', '') not in ('', '0', 'false', 'False')
OPS_PREFIX = '/ops/'


class ProbeService(Service):
    """在产品服务之上暴露候选计划的真实推理，不改变任何产品接口语义。"""

    def candidate_probe(self, body):
        qualification_id = body['qualification']
        qualification = self.objects.get('qualification', qualification_id)
        if qualification['status'] != 'pass':
            raise Rejected('该资格未获放行，不能作为候选计划')
        plan = self.objects.get('plan', qualification['plan'])
        features = body['features']
        datapoint = walk(plan, features)[plan['output']]
        logits = datapoint['values']
        if PROBE_BIAS:
            # 演示用故障：内核之后的固定偏置，制造与预期不符的数值，存活检查仍然通过。
            logits = [value + 0.25 for value in logits]
        from quartzferry.graph.floating import winner
        return {'qualification': qualification_id, 'plan': qualification['plan'],
                'abi': plan['abi'], 'features': features, 'logits': logits,
                'class': plan['labels'][winner(logits)], 'clipped': datapoint['clipped'],
                'probe_bias': PROBE_BIAS}


def make_server(host, port, db_path):
    service = ProbeService(db_path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.route('GET')

        def do_POST(self):
            self.route('POST')

        def route(self, verb):
            path = urlsplit(self.path).path
            try:
                if path == OPS_PREFIX + 'healthz' and verb == 'GET':
                    # 真实打开一次共享库连接，确认进程不只是端口在听。
                    with service.objects.database.session() as sql:
                        row = sql.execute('PRAGMA journal_mode').fetchone()
                    self.send_json(200, {'ok': True, 'journal_mode': row[0],
                                         'probe_bias': PROBE_BIAS, 'db': str(Path(db_path))})
                    return
                if path == OPS_PREFIX + 'candidate-probe' and verb == 'POST':
                    self.send_json(200, service.candidate_probe(self.body()))
                    return
                if not path.startswith(PREFIX):
                    raise Rejected('路径不存在', 404)
                parts = [part for part in path[len(PREFIX):].split('/') if part != '']
                data = read(service, parts) if verb == 'GET' else write(service, parts, self.body())
                self.send_json(200, data)
            except Rejected as error:
                self.send_json(error.status, {'error': str(error)})

        def body(self):
            if self.headers.get_content_type() != 'application/json':
                raise Rejected('需要 application/json 请求', 415)
            size = int(self.headers.get('Content-Length') or '0')
            if not 1 <= size <= 1_000_000:
                raise Rejected('请求体须在 1 字节至 1 MB 之间', 413)
            return json.loads(self.rfile.read(size))

        def send_json(self, status, value):
            raw = encode(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            # 访问日志由进程重定向文件统一收集，控制台保持安静。
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='晶渡本机实例（带部署侧探针）')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--db', required=True)
    args = parser.parse_args()
    with make_server('127.0.0.1', args.port, args.db) as server:
        print(f'晶渡实例 http://127.0.0.1:{args.port} db={args.db} probe_bias={PROBE_BIAS}', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
