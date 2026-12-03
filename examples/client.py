"""Client for bounded live HTTP checks against an isolated application instance."""
import json
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from quartzferry.web.http import make_server
from quartzferry.web.service import Service


@contextmanager
def server(path):
    with make_server('127.0.0.1', 0, Service(path)) as http:
        runner = Thread(target=http.serve_forever, daemon=True)
        runner.start()
        try:
            yield Client(f'http://127.0.0.1:{http.server_port}')
        finally:
            http.shutdown()
            runner.join()


class Client:
    def __init__(self, url):
        self.url = url

    def send(self, path, body=None, status=200):
        url = self.url + (path if path.startswith('/') else '/qf/v1/' + path)
        data = json.dumps(body).encode() if body is not None else None
        request = Request(url, data, {'Content-Type': 'application/json'})
        try:
            response = urlopen(request, timeout=6)
        except HTTPError as error:
            response = error
        with response:
            raw = response.read()
            if response.status != status:
                raise RuntimeError(f'{path} HTTP {response.status}: {raw[:500]!r}')
            return json.loads(raw) if response.headers.get_content_type() == 'application/json' else raw.decode()


def isolated(operation):
    with TemporaryDirectory(prefix='crystal-walk-') as directory:
        with server(f'{directory}/walk.sqlite3') as client:
            return operation(client)
