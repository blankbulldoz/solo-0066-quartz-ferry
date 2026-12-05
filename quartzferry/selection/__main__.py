"""Command line entry for calibration sample selection.

Examples
--------
``python3 -m quartzferry.selection select --request pick.json --output result.json``
``python3 -m quartzferry.selection select --request pick.json --corpus-out fit.json``
``python3 -m quartzferry.selection demo``

The request schema is documented in ``quartzferry/selection/engine.py`` and
``examples/selection_demo.py``.  A processed request always exits 0 when the
selection computation ran (a ``feasible: false`` conflict report is a normal,
reviewable answer); malformed input exits 1 with a JSON error on stderr.
"""

import argparse
import json
import sys
from pathlib import Path

from quartzferry.selection.engine import select_calibration
from quartzferry.storage.encoding import encode
from quartzferry.values import Rejected


def _load_request(path):
    if path == '-':
        raw = sys.stdin.read()
    else:
        try:
            raw = Path(path).read_text(encoding='utf-8')
        except OSError as error:
            raise Rejected(f'无法读取请求文件 {path}：{error}', 400) from error
    try:
        body = json.loads(raw)
    except ValueError as error:
        raise Rejected(f'请求文件不是合法 JSON：{error}', 400) from error
    if not isinstance(body, dict):
        raise Rejected('请求必须是 JSON 对象', 400)
    return body


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python3 -m quartzferry.selection',
        description='晶渡标定样本挑选：尾部覆盖约束下的最少行集合')
    sub = parser.add_subparsers(dest='command', required=True)

    select_parser = sub.add_parser('select', help='按请求 JSON 执行挑选')
    select_parser.add_argument('--request', required=True,
                                help='挑选请求 JSON 路径（- 表示标准输入）')
    select_parser.add_argument('--output', help='完整结果 JSON 输出路径（默认标准输出）')
    select_parser.add_argument('--corpus-out',
                              help='把可直接拟合的选中语料写到该 JSON 路径')
    select_parser.add_argument('--strict-conflict', action='store_true',
                                help='存在覆盖/预算冲突时以退出码 3 结束')

    sub.add_parser('demo', help='运行内置构造样本演示（含断言）')

    args = parser.parse_args(argv)

    if args.command == 'demo':
        from examples.selection_demo import run_demo
        run_demo()
        return 0

    try:
        request = _load_request(args.request)
        result = select_calibration(request)
    except Rejected as error:
        sys.stderr.write(json.dumps({'error': str(error)}, ensure_ascii=False) + '\n')
        return 1

    text = encode(result)
    if args.output:
        Path(args.output).write_text(text + '\n', encoding='utf-8')
    else:
        sys.stdout.write(text + '\n')

    if args.corpus_out and result.get('corpus'):
        Path(args.corpus_out).write_text(encode(result['corpus']) + '\n', encoding='utf-8')
    elif args.corpus_out and not result.get('corpus'):
        sys.stderr.write('结果中没有可直接拟合的 corpus（可能是冲突或缺少特征/图）\n')

    if args.strict_conflict and not result.get('feasible'):
        return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
