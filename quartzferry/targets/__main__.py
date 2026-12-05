"""Command-line entry for target release files.

Examples:
    python3 -m quartzferry.targets list
    python3 -m quartzferry.targets verify --release .quartzferry/releases/jingdu-b/target_release-<hash>.json
    python3 -m quartzferry.targets run --release <file> --features '[0.7, 0.2, 0.33]'
"""
import argparse
import json

from quartzferry.graph.floating import winner
from quartzferry.storage.encoding import identity
from quartzferry.targets.runtime import run_artifact_file
from quartzferry.targets.specs import SPECS


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python3 -m quartzferry.targets',
                                     description='晶渡双目标发布件执行与身份核验')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='列出两个边端目标契约')
    verify = sub.add_parser('verify', help='重算发布件的确定身份')
    verify.add_argument('--release', required=True, help='发布件 JSON 文件路径')
    run = sub.add_parser('run', help='用目标执行器运行发布件')
    run.add_argument('--release', required=True)
    run.add_argument('--features', required=True, help='JSON 数值向量，如 "[0.7, 0.2]"')
    args = parser.parse_args(argv)

    if args.command == 'list':
        print(json.dumps([spec.public() for spec in SPECS.values()], ensure_ascii=False, indent=2))
        return 0
    if args.command == 'verify':
        import json as _json
        from pathlib import Path
        release = _json.loads(Path(args.release).read_text(encoding='utf-8'))
        release_id = identity('target_release', release)
        print(json.dumps({'release_file': args.release, 'target': release.get('target'),
                          'identity': release_id, 'abi': release.get('abi'),
                          'instructions': len(release.get('instructions', []))},
                         ensure_ascii=False, indent=2))
        return 0
    features = json.loads(args.features)
    result, release = run_artifact_file(args.release, features)
    labels = release['contract']['labels']
    print(json.dumps({'identity': identity('target_release', release),
                      'target': release['target'], 'executor': result['executor'],
                      'logits': result['logits'], 'class': labels[winner(result['logits'])],
                      'class_index': result['class_index'], 'clipped_total': result['clipped_total'],
                      'clipped_by_tensor': result['clipped_by_tensor'],
                      'output_integers': result['trace'][release['contract']['output']]['integers']},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
