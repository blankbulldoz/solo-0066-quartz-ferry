"""命令行审计：共享库版本链 vs 网关访问日志中每个请求实际使用的计划。"""
import argparse
import json

from ops import audit


def main():
    parser = argparse.ArgumentParser(description='核对通道版本与请求计划一致性')
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    report = audit.audit(args.run)
    snapshot = report['snapshot']
    print(f"运行 {report['run']}：通道 {snapshot['name']} 当前 r{snapshot['current_revision']}，"
          f"只追加={report['append_only']}，请求数={report['request_count']}")
    for version in snapshot['versions']:
        print(f"  r{version['revision']} 资格 {version['qualification'][:24]}… "
              f"计划 {version['plan']} 恢复自={version['restored_from']}")
    print(f"切换事件 {len(report['switch_events'])} 次：")
    for switch in report['switch_events']:
        print(f"  {switch['at']} {switch['from']} -> {switch['to']}（{switch['reason']}）")
    mismatches = [f for f in report['findings'] if f.get('match') is False]
    for finding in report['findings']:
        if 'revision' in finding:
            print(f"  {finding['at'][11:23]} {finding['group']}:{finding['port']} "
                  f"r{finding['revision']} match={finding['match']} status={finding['status']}"
                  + (f" hold={finding['hold_s']}s" if finding['hold_s'] else ''))
        else:
            print(f"  {finding['at'][11:23]} {finding.get('group')}:{finding.get('port')} "
                  f"{finding['path']} {finding['status']}（无版本回显）")
    verdict = '通过' if report['every_request_matches_shared_db'] and not mismatches else '失败'
    print(f'审计结论：{verdict}')
    print(json.dumps({'every_request_matches_shared_db': report['every_request_matches_shared_db'],
                      'mismatches': len(mismatches)}, ensure_ascii=False))
    return 0 if verdict == '通过' else 1


if __name__ == '__main__':
    raise SystemExit(main())
