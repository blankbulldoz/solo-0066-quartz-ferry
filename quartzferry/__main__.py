"""Start the Quartz Ferry HTTP application."""
import argparse
import os

from quartzferry.web.http import make_server
from quartzferry.web.service import Service


def main():
    parser = argparse.ArgumentParser(description='晶渡 CPU 推理验收台')
    parser.add_argument('--port', type=int, default=8676)
    parser.add_argument('--db', default=os.getenv('QUARTZ_FERRY_DB', '.quartzferry/crystal.sqlite3'))
    args = parser.parse_args()
    with make_server('127.0.0.1', args.port, Service(args.db)) as server:
        print(f'晶渡 http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
