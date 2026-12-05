"""经入口持续发推理请求，记录每个请求回显的版本与计划，用于切流与排空核对。"""
import argparse
import time

from ops import config, evidence

GATEWAY = f'http://127.0.0.1:{config.GATEWAY_PORT}'


def stream(run_name, count, interval, hold=0.0, label='traffic'):
    lines = []
    for index in range(count):
        features = config.CHANNEL_FEATURES if index % 2 == 0 else config.PROBE_FEATURES[0]
        headers = {'X-QF-Hold': str(hold)} if hold else None
        started = config.now_iso()
        try:
            result = evidence.score(GATEWAY, config.BERTH_NAME, features, headers=headers)
            line = {'label': label, 'seq': index, 'sent_at': started, 'done_at': config.now_iso(),
                    'revision': result['revision'], 'plan': result['plan'],
                    'class': result['class'], 'logits': result['logits'], 'hold': hold}
        except Exception as error:  # 演示期把失败也留下来，不静默吞掉
            line = {'label': label, 'seq': index, 'sent_at': started, 'done_at': config.now_iso(),
                    'error': str(error)}
        lines.append(line)
        print(f"traffic[{index}] r{line.get('revision')} plan={str(line.get('plan'))[:22]} "
              f"class={line.get('class')} hold={hold}", flush=True)
        if interval and index < count - 1:
            time.sleep(interval)
    return lines


def main():
    parser = argparse.ArgumentParser(description='入口持续推理流量')
    parser.add_argument('--run', required=True)
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--interval', type=float, default=0.25)
    parser.add_argument('--hold', type=float, default=0.0)
    parser.add_argument('--label', default='traffic')
    args = parser.parse_args()
    stream(args.run, args.count, args.interval, args.hold, args.label)


if __name__ == '__main__':
    main()
