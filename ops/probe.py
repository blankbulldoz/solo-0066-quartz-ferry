"""候选实例就绪判定：先存活检查，再跑带预期数值、计划与版本的真实推理探针。"""
import math

from ops import config, evidence
from ops.httpcli import HttpError, request


def _close(actual, expected, tol=1e-12):
    return len(actual) == len(expected) and all(
        isinstance(a, (int, float)) and math.isclose(a, b, rel_tol=1e-12, abs_tol=tol)
        for a, b in zip(actual, expected))


def check_instance(port, qualification_id, expected_plan, expectations):
    base = f'http://127.0.0.1:{port}'
    result = {'port': port, 'liveness': None, 'probes': [], 'ready': False, 'reasons': []}
    try:
        status, health = request(base, '/ops/healthz', timeout=4)
        result['liveness'] = {'ok': status == 200, 'detail': health}
        if status != 200 or not health.get('ok'):
            result['reasons'].append('存活检查失败')
            return result
    except HttpError as error:
        result['liveness'] = {'ok': False, 'detail': str(error)}
        result['reasons'].append(f'存活检查失败：{error}')
        return result

    for expected in expectations:
        probe_record = {'features': expected['features'], 'ok': False}
        try:
            probe = evidence.candidate_probe(base, qualification_id, expected['features'])
            probe_record['actual'] = probe
            mismatches = []
            if probe['plan'] != expected_plan:
                mismatches.append(f"计划身份 {probe['plan']} != 预期 {expected_plan}")
            if probe['plan'] != expected['plan']:
                mismatches.append('探针计划与预期快照不符')
            if not _close(probe['logits'], expected['logits']):
                mismatches.append(f"logits {probe['logits']} != 预期 {expected['logits']}")
            if probe['class'] != expected['class']:
                mismatches.append(f"类别 {probe['class']} != 预期 {expected['class']}")
            if probe['clipped'] != expected['clipped']:
                mismatches.append(f"裁剪计数 {probe['clipped']} != 预期 {expected['clipped']}")
            probe_record['ok'] = not mismatches
            probe_record['mismatches'] = mismatches
            if mismatches:
                result['reasons'].append(f"端口 {port} 输入 {expected['features']}：{'；'.join(mismatches)}")
        except HttpError as error:
            probe_record['mismatches'] = [f'探针请求失败：{error}']
            result['reasons'].append(f'端口 {port} 探针请求失败：{error}')
        result['probes'].append(probe_record)
    result['ready'] = result['liveness']['ok'] and all(item['ok'] for item in result['probes'])
    return result


def assess_group(group, qualification_id, expected_plan, expectations):
    return [check_instance(port, qualification_id, expected_plan, expectations)
            for port in config.GROUPS[group]]
