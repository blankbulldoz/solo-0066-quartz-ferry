"""最小 JSON/HTTP 客户端，只用标准库。"""
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PREFIX = '/qf/v1/'


class HttpError(RuntimeError):
    def __init__(self, status, body, url):
        super().__init__(f'{url} -> HTTP {status}: {body}')
        self.status = status
        self.body = body


def request(base, path, body=None, method=None, headers=None, timeout=8, expect=None):
    """对实例或入口发请求。path 以 / 开头时按原样使用，否则加 /qf/v1/ 前缀。"""
    url = base + (path if path.startswith('/') else PREFIX + path)
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data, {'Content-Type': 'application/json', **(headers or {})}, method=method)
    try:
        with urlopen(req, timeout=timeout) as response:
            raw = response.read()
            status = response.status
            ctype = response.headers.get_content_type()
    except HTTPError as error:
        raw = error.read()
        status = error.code
        ctype = error.headers.get_content_type() if error.headers else ''
    except URLError as error:
        raise HttpError(0, f'连接失败：{error.reason}', url) from error
    text = raw.decode()
    value = json.loads(text) if ctype == 'application/json' else text
    if expect is not None and status != expect:
        raise HttpError(status, value, url)
    return status, value


def api(base, path, body=None, **kwargs):
    status, value = request(base, path, body, **kwargs)
    if status >= 400:
        raise HttpError(status, value, base + path)
    return value
