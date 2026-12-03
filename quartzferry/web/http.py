"""Bounded same-origin HTTP adapter."""
import json
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from quartzferry.storage.encoding import encode
from quartzferry.values import Rejected, mapping
from quartzferry.web.routes import PREFIX, read, write


FILES = {'/': ('index.html', 'text/html'), '/quartz.css': ('quartz.css', 'text/css'),
         '/quartz.js': ('quartz.js', 'text/javascript'), '/tables.js': ('tables.js', 'text/javascript')}


def make_server(host, port, service):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.route_request('GET')

        def do_POST(self):
            self.route_request('POST')

        def route_request(self, verb):
            path = urlsplit(self.path).path
            if verb == 'GET' and path in FILES:
                filename, mime = FILES[path]
                self.send_bytes(200, mime, Path(__file__).with_name(filename).read_bytes())
                return
            try:
                if not path.startswith(PREFIX):
                    raise Rejected('路径不存在', 404)
                parts = [unquote(part) for part in path[len(PREFIX):].split('/')]
                if verb == 'GET':
                    data = read(service, parts)
                else:
                    data = write(service, parts, self.body())
                self.send_json(200, data)
            except Rejected as error:
                self.send_json(error.status, {'error': str(error)})
            except sqlite3.OperationalError as error:
                if error.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
                self.send_json(503, {'error': '状态库正在写入，请重试'})

        def body(self):
            if self.headers.get_content_type() != 'application/json':
                raise Rejected('需要 application/json 请求', 415)
            try:
                size = int(self.headers['Content-Length'] or '0')
            except ValueError as error:
                raise Rejected('内容长度不合法', 400) from error
            if not 1 <= size <= 1_000_000:
                raise Rejected('请求体须在 1 字节至 1 MB 之间', 413)
            try:
                return mapping(json.loads(self.rfile.read(size)), '请求体')
            except (ValueError, RecursionError) as error:
                raise Rejected('需要合法 JSON 对象', 400) from error

        def send_json(self, status, value):
            self.send_bytes(status, 'application/json', encode(value).encode())

        def send_bytes(self, status, mime, data):
            self.send_response(status)
            self.send_header('Content-Type', f'{mime}; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer((host, port), Handler)
