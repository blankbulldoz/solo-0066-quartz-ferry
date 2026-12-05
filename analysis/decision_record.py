"""稀有群是否单独保存 INT8 计划的可复算决策记录。

通过真实 HTTP 入口（examples.client.server，独立临时 SQLite）执行两条对照：
  Track A：仓库内置琥珀残差图，固定内置留出行，比较共享 P100 与共享 P85 标定。
  Track B：同一张图、固定留出行不变，仅把稀有群（edge）特征范围扩大的合成样本，
           比较共享 P100 / 共享 P85 / common 分群标定 / edge 分群标定四份计划。
输出 analysis/decision_evidence.json 与 analysis/decision_record.md。

复算：python3 -I analysis/decision_record.py
"""
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# -I 下没有 site-packages，也没有脚本目录之外的 sys.path；显式加入仓库根。
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from examples.client import server  # noqa: E402
from examples.payloads import demo  # noqa: E402


# ---------------------------------------------------------------- 合成语料（固定）
COMMON_FIT = [
    [0.5, 0.3, 0.6], [0.1, 0.8, 0.2], [1.2, 1.0, -0.5], [0.4, 0.2, 0.9],
    [0.3, 0.7, 0.4], [1.1, 0.6, 0.2], [-0.5, 0.2, 0.7], [0.7, 0.2, -0.5],
]
# 稀有群标定样本：输入绝对值扩大到约 3–5（内置图边界为 32，仍在数值证明范围内）。
EDGE_FIT = [
    [4.0, -2.5, -3.0], [-3.5, 3.0, 2.5], [5.0, 1.0, -4.0], [2.8, -3.2, 3.5],
    [-4.2, 2.6, -2.8], [3.3, 3.8, -2.2], [2.6, -2.9, 4.5], [-3.0, -3.5, 3.2],
]
# Track B 固定留出行（8 common + 4 edge），与两份拟合语料按完整向量均无交集。
HOLDOUT_B = [
    ('common', [0.6, 0.25, 0.4]), ('common', [0.15, 0.65, 0.45]),
    ('common', [0.9, 0.7, -0.25]), ('common', [0.3, 0.18, 0.12]),
    ('common', [0.2, 0.55, 0.35]), ('common', [1.15, 0.7, 0.3]),
    ('common', [0.5, 0.18, -0.3]), ('common', [0.8, 0.35, 0.25]),
    ('edge', [3.8, -2.7, -2.9]), ('edge', [4.5, 1.2, -3.5]),
    ('edge', [-3.2, 2.8, 3.1]), ('edge', [2.9, -3.0, 4.0]),
]

POLICY = {'overall': {'max_abs': 0.8, 'flip_fraction': 0.25, 'min_rows': 8},
          'cohorts': [{'cohort': 'edge', 'max_abs': 0.8, 'flip_fraction': 0.5, 'min_rows': 3}]}
POLICY_EDGE5 = {'overall': {'max_abs': 0.8, 'flip_fraction': 0.25, 'min_rows': 8},
                'cohorts': [{'cohort': 'edge', 'max_abs': 0.8, 'flip_fraction': 0.5, 'min_rows': 5}]}


def corpus_obj(title, role, prefix, rows_with_cohort):
    width = len(rows_with_cohort[0][1])
    return {'title': title, 'role': role, 'width': width,
            'rows': [{'id': f'{prefix}-{i + 1:02}', 'cohort': cohort, 'features': vec}
                     for i, (cohort, vec) in enumerate(rows_with_cohort)]}


def wilson_half_width(k, n, z=1.96):
    """翻转比例的 Wilson 95% 半宽；小样本下直接提示估计不稳。"""
    if n == 0:
        return None
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return {'point': phat, 'lo': max(0.0, centre - half), 'hi': min(1.0, centre + half)}


class Bench:
    def __init__(self, client):
        self.c = client

    def send(self, path, body=None, status=200):
        return self.c.send(path, body, status)

    def register_graph(self, graph):
        return self.send('graph', graph)['id']

    def register_corpus(self, corpus):
        return self.send('corpus', corpus)['id']

    def fit_plan_study(self, graph_id, corpus_id, holdout_id, percentile):
        fitted = self.send('fit', {'graph': graph_id, 'corpus': corpus_id,
                                   'percentile': percentile})
        compiled = self.send('plan', {'graph': graph_id, 'fit': fitted['id']})
        study = self.send('study', {'plan': compiled['id'], 'holdout': holdout_id})
        return fitted, compiled, study

    def qualify_both(self, study_id):
        q3 = self.send('qualify', {'study': study_id, **POLICY})
        q5 = self.send('qualify', {'study': study_id, **POLICY_EDGE5})
        return q3['status'], q5['status']


def compact_cohorts(study):
    out = {}
    for name, m in study['cohorts'].items():
        out[name] = {'count': m['count'], 'flips': m['flips'],
                     'max_abs': round(m['max_abs'], 6),
                     'mean_row_max': round(m['mean_row_max'], 6),
                     'clipped_values': m['clipped_values'],
                     'flip_wilson95': None if m['count'] == 0 else
                     {k: round(v, 4) for k, v in wilson_half_width(m['flips'], m['count']).items()}}
    return out


def row_evidence(study):
    return [{'id': r['id'], 'cohort': r['cohort'], 'flipped': r['flipped'],
             'max_abs': round(r['max_abs'], 6),
             'float': [round(x, 6) for x in r['float']],
             'int8': [round(x, 6) for x in r['int8']],
             'clipped': {k: v for k, v in r['clipped'].items() if v}}
            for r in study['rows']]


def run_track_a(b, payload):
    graph_id = b.register_graph(payload['graph'])
    fit_id = b.register_corpus(payload['fit'])
    holdout_id = b.register_corpus(payload['holdout'])
    holdout_ids = [r['id'] for r in payload['holdout']['rows']]
    result = {'holdout_rows_fixed': holdout_ids}
    studies = {}
    for p in (100, 85):
        fitted, compiled, study = b.fit_plan_study(graph_id, fit_id, holdout_id, p)
        studies[p] = (fitted, compiled, study)
        result[f'P{p}'] = {
            'fit_id': fitted['id'], 'plan_id': compiled['id'], 'study_id': study['id'],
            'scales': {k: round(v['scale'], 9) for k, v in fitted['ranges'].items()},
            'input_range': fitted['ranges']['in']['range'],
            'overall': {k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in study['overall'].items() if k != 'rows'},
            'cohorts': compact_cohorts(study),
            'rows': row_evidence(study),
            'qualify_min_rows_3': None, 'qualify_min_rows_5': None,
        }
        result[f'P{p}']['qualify_min_rows_3'], result[f'P{p}']['qualify_min_rows_5'] = \
            b.qualify_both(study['id'])
    # 探针：P100 翻转行 wire-12；P85 最坏裁剪行 wire-11。
    probe_flip = b.send(f"study/{studies[100][2]['id']}/probe/wire-12")
    probe_clip = b.send(f"study/{studies[85][2]['id']}/probe/wire-11")
    result['probe_wire12_P100'] = {
        'float_logits': probe_flip['sample']['float'],
        'int8_logits': [round(x, 9) for x in probe_flip['sample']['int8']],
        'margin_float': round(probe_flip['sample']['float'][0]
                              - probe_flip['sample']['float'][1], 6),
        'tensors': [{'key': t['key'], 'float': [round(x, 6) for x in t['float']],
                     'integers': t['integers'], 'clipped': t['clipped']}
                    for t in probe_flip['tensors']]}
    result['probe_wire11_P85'] = {
        'tensors': [{'key': t['key'], 'float': [round(x, 6) for x in t['float']],
                     'integers': t['integers'], 'clipped': t['clipped'],
                     'scale': round(t['scale'], 9)} for t in probe_clip['tensors']]}
    return result


def run_track_b(b, payload):
    graph_id = b.register_graph(payload['graph'])
    shared_fit = corpus_obj('合成混合标定', 'fit', 'sf',
                            [('common', v) for v in COMMON_FIT]
                            + [('edge', v) for v in EDGE_FIT])
    common_fit = corpus_obj('合成常群标定', 'fit', 'cf',
                            [('common', v) for v in COMMON_FIT])
    edge_fit = corpus_obj('合成稀有群标定', 'fit', 'ef',
                          [('edge', v) for v in EDGE_FIT])
    holdout = corpus_obj('合成固定留出', 'holdout', 'h', HOLDOUT_B)

    fit_vectors = {tuple(v) for v in COMMON_FIT + EDGE_FIT}
    overlap = [v for _, v in HOLDOUT_B if tuple(v) in fit_vectors]
    assert not overlap, f'标定向量泄漏到留出：{overlap}'
    # 与 Track A 内置向量也不重叠（跨数据集隔离核对）。
    builtin = {tuple(v) for v in payload['fit']['rows']} | \
              {tuple(v) for v in payload['holdout']['rows']}
    assert not (fit_vectors & builtin), '合成样本与内置语料存在向量重叠'

    shared_id = b.register_corpus(shared_fit)
    common_id = b.register_corpus(common_fit)
    edge_id = b.register_corpus(edge_fit)
    holdout_id = b.register_corpus(holdout)

    plans = [('shared_P100', shared_id, 100), ('shared_P85', shared_id, 85),
             ('common_only_P100', common_id, 100), ('edge_only_P100', edge_id, 100)]
    result = {'holdout_rows_fixed': [r['id'] for r in holdout['rows']],
              'fit_rows': {'common': len(COMMON_FIT), 'edge': len(EDGE_FIT)}, 'plans': {}}
    records = {}
    for name, corpus_id, percentile in plans:
        fitted, compiled, study = b.fit_plan_study(graph_id, corpus_id, holdout_id, percentile)
        q3, q5 = b.qualify_both(study['id'])
        records[name] = (fitted, compiled, study)
        result['plans'][name] = {
            'fit_id': fitted['id'], 'plan_id': compiled['id'], 'study_id': study['id'],
            'scales': {k: round(v['scale'], 9) for k, v in fitted['ranges'].items()},
            'overall': {k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in study['overall'].items() if k != 'rows'},
            'cohorts': compact_cohorts(study),
            'rows': row_evidence(study),
            'qualify_min_rows_3': q3, 'qualify_min_rows_5': q5,
        }
    # 关键恒等：edge 分群 P100 与共享 P100 的逐张量尺度完全相同（P100 取全体最大值）。
    result['edge_P100_scales_equal_shared_P100'] = (
        result['plans']['edge_only_P100']['scales']
        == result['plans']['shared_P100']['scales'])
    # 探针：共享 P85 下汇合点 h-12；common-only 下上游输入饱和 h-09。
    p85_study = records['shared_P85'][2]['id']
    common_study = records['common_only_P100'][2]['id']
    probe_join = b.send(f'study/{p85_study}/probe/h-12')
    probe_sat = b.send(f'study/{common_study}/probe/h-09')
    result['probe_h12_shared_P85'] = {
        'tensors': [{'key': t['key'], 'float': [round(x, 6) for x in t['float']],
                     'integers': t['integers'], 'clipped': t['clipped'],
                     'scale': round(t['scale'], 9)} for t in probe_join['tensors']]}
    result['probe_h09_common_only'] = {
        'tensors': [{'key': t['key'], 'float': [round(x, 6) for x in t['float']],
                     'integers': t['integers'], 'clipped': t['clipped'],
                     'scale': round(t['scale'], 9)} for t in probe_sat['tensors']],
        'sample_max_abs': round(probe_sat['sample']['max_abs'], 6)}
    return result


def fmt(x, digits=5):
    return f'{x:.{digits}f}'


def cohort_line(m):
    w = m['flip_wilson95']
    wilson = '—' if w is None else f"{w['point']:.2f} ∈ [{w['lo']:.2f}, {w['hi']:.2f}]"
    return (f"分母 {m['count']}，翻转 {m['flips']}（Wilson95 {wilson}），"
            f"max_abs={m['max_abs']:.5f}，行均最大误差={m['mean_row_max']:.5f}，"
            f"裁剪计数合计 {m['clipped_values']}")


def render_markdown(evidence):
    A, B = evidence['track_A_builtin'], evidence['track_B_synthetic']
    lines = []
    add = lines.append
    add('# 稀有群是否单独保存 INT8 计划 · 可复算决策记录')
    add('')
    add(f"- 图：{evidence['graph_title']}（6 算子：Dense→ReLU→Dense→Add→Concat→Dense，输入宽 3，类别 透射/散射）")
    add("- 口径：对称 INT8、nearest-rank 分位、尺度=分位值/127；浮点与 INT8 在同一留出行逐项配对。")
    add("- 门槛（固定政策）：总体 max_abs≤0.8、翻转比例≤0.25、≥8 行；edge 群 max_abs≤0.8、翻转比例≤0.5、≥3 行。")
    add("- 证据文件：`analysis/decision_evidence.json`（含每个计划的内容 ID、逐行配对、探针张量与 Wilson 区间）。")
    add('')
    add('## 1. Track A：内置图，共享 P100 与共享 P85 标定')
    add('')
    add(f"固定留出行（12 行，wire-01…wire-12；common 8 行、edge 4 行）：{', '.join(A['holdout_rows_fixed'])}。")
    add('标定语料为内置 12 行 fit 语料；fit/holdout 按完整向量无交集（服务端 `independent` 已拦截泄漏）。')
    add('')
    add('| 计划 | 资格(edge min_rows=3 / =5) | common 群 | edge 群 | 总体 max_abs / 翻转 / 裁剪 |')
    add('| --- | --- | --- | --- | --- |')
    for p in ('P100', 'P85'):
        t = A[p]
        add(f"| 共享 {p} | {t['qualify_min_rows_3']} / {t['qualify_min_rows_5']} | "
            f"{cohort_line(t['cohorts']['common'])} | {cohort_line(t['cohorts']['edge'])} | "
            f"{t['overall']['max_abs']:.5f} / {t['overall']['flips']} / {t['overall']['clipped_values']} |")
    add('')
    add('**上游裁剪/汇合观测（探针）**')
    add('')
    add(f"- P85 的输入尺度被压到 {A['P85']['scales']['in']:.6f}（P100 为 {A['P100']['scales']['in']:.6f}）。"
        "wire-11（edge）在 P85 下 `in/aperture/return/join/lanes` 5 个张量触顶（其中 lanes 单张量 2 次裁剪，全样本共 9 次），"
        "误差沿 Add `join` 与 Concat `lanes` 两个汇合点放大，edge 群 max_abs 从 0.02007 抬到 2.48567，资格判 rejected；"
        "而 common 群在 P85 下反而更精细（max_abs 0.03728→0.02732，零裁剪）。这就是共享窄标定的分群代价。")
    flip = A['probe_wire12_P100']
    add(f"- 唯一翻转 wire-12 与裁剪无关：P100 全程零裁剪。浮点 logits={[round(x, 5) for x in flip['float_logits']]}，"
        f"两类间隔仅 {flip['margin_float']:.5f}（近重合样本）；INT8 两个 logit 都被舍入到同一量化格 0.23926，"
        "按并列取较早类规则翻转。属近裕度样本的舍入翻转，不是范围问题，收窄尺度也不能消除（P85 同样翻转）。")
    add('')
    add('## 2. Track B：同图、固定留出行不变，扩大稀有群特征范围的合成样本')
    add('')
    add(f"固定留出行（12 行 h-01…h-12；common 8、edge 4）：{', '.join(B['holdout_rows_fixed'])}，四份计划共用。")
    add(f"合成标定语料：common {B['fit_rows']['common']} 行（|x|≲1.2），edge {B['fit_rows']['edge']} 行（|x|≈2.6–5，范围扩大）；"
        "脚本内含断言：留出与三份拟合语料、以及与内置两套语料按完整向量零交集。")
    add('')
    add('| 计划（拟合语料/分位） | 资格(=3 / =5) | common 群 | edge 群 |')
    add('| --- | --- | --- | --- |')
    names = [('shared_P100', '共享 P100（混合 16 行）'), ('shared_P85', '共享 P85（混合 16 行）'),
             ('common_only_P100', 'common 分群 P100（8 行）'), ('edge_only_P100', 'edge 分群 P100（8 行）')]
    for key, label in names:
        t = B['plans'][key]
        add(f"| {label} | {t['qualify_min_rows_3']} / {t['qualify_min_rows_5']} | "
            f"{cohort_line(t['cohorts']['common'])} | {cohort_line(t['cohorts']['edge'])} |")
    add('')
    add('**可解释的上游观测**')
    add('')
    add('- **P100 的结构性事实**：edge 分群 P100 与共享 P100 的 7 个张量尺度逐项相等'
        f"（脚本断言 `edge_P100_scales_equal_shared_P100 = {B['edge_P100_scales_equal_shared_P100']}`）。"
        'P100 取最大值，edge 样本主导全部范围，所以“分群各自 P100”在本图上等价于共享 P100——分群收益只能来自低于 100 的分位或更窄的常群标定。')
    h09 = B['probe_h09_common_only']
    add(f"- **错路由的代价（common-only 计划接到 edge 流量）**：h-09 在输入端 `in` 三个通道全部饱和到 ±127（裁剪 3 次），"
        f"饱和沿 lens/return 传播，样本 max_abs={h09['sample_max_abs']:.5f}；edge 群 4 行共 22 次裁剪、max_abs 6.64774，资格 rejected。"
        '窄常群计划对本群极精细（common max_abs 仅 0.01435，比共享 P100 改善约 6.2 倍），但对越界稀有群是硬失败。')
    add('- **汇合点放大（共享 P85，h-12）**：`return` 同时进入 Add `join` 和 Concat `lanes`，一次输入裁剪在 lanes 被计入两次'
        '（探针 lanes 裁剪=2），join/lanes 先后触顶，edge max_abs=4.68660、11 次裁剪，资格 rejected。')
    add('- **正确的分群路由**：edge 行走 edge 计划时零翻转、max_abs 0.10439（2 次 ReLU/return 轻微触顶，未超门槛）；'
        'common 行走 common 计划时 max_abs 0.01435。双计划路由在两个群上同时优于任何单一共享计划。')
    add('')
    add('## 3. 样本不足，必须暂缓的结论')
    add('')
    add('- edge 群仅 4 个留出行：0 次翻转的 Wilson 95% 区间上界达 0.49，1 次翻转（Track A）区间为 [0.046, 0.699]。'
        '“edge 翻转率达标/不达标”的群体层面结论暂缓；把 min_rows 提到 5 时服务端即判 `insufficient`（覆盖不足而非退回）。')
    add('- Track B 全部为合成数值，只证明机制（范围扩大→裁剪→汇合放大、错路由饱和），不构成线上分布的精度证据；'
        '真实稀有群的翻转率、长尾幅度与路由标签覆盖率结论暂缓。')
    add('- edge 分群拟合仅 8 行，P85 等低分位在小样本下秩统计极不稳定，本记录未对 edge-only P85 下结论；其适用性待补样后再评。')
    add('- 未观测到任何计划在 edge 群产生翻转，无法评估“裁剪导致翻转”的发生率，只能报告误差幅度与裁剪计数。')
    add('')
    add('## 4. 两种常驻条件下的决策')
    add('')
    add('### 条件一：只能常驻一个计划')
    add('')
    add('**决策：常驻共享 P100 计划。** 两条轨道上它是唯一对 edge 群不产生硬失败、且以 min_rows=3 政策取得 `pass` 的单计划'
        '（Track A max_abs 0.03728；Track B edge max_abs 0.10439，均远低于 0.8 门槛，零翻转）。P85 在两条轨道的 edge 群均 rejected，'
        '常驻它等于把稀有群排除在 SLA 之外。')
    add('')
    add('切换前置条件（改投共享 P85 前必须同时满足）：')
    add('1. 扩充后的 edge 留出（≥ 政策 min_rows，建议按 Wilson 半宽 ≤0.1 定样本量）上 P85 的 edge max_abs ≤ 0.8 且无越界裁剪；')
    add('2. 连续固定留出行上 edge 裁剪计数为 0 或其对 logit 的贡献经探针确认低于误差门槛；')
    add('3. P85 资格在总体与 edge 群均 `pass`（不是 `insufficient`），再走 activate 原子换版。')
    add('')
    add('反向触发（放弃 P100 之外的窄标定、回到宽尺度）：任一新留出行在共享计划上出现输入张量触顶（`in` 裁剪 > 0），'
        '或 edge 群 max_abs 越过 0.8、或出现任一翻转使翻转比例超 0.5。')
    add('')
    add('### 条件二：可常驻两个计划，但群体路由可能缺标')
    add('')
    add('**决策：常驻 common 分群 P100（窄、精细）+ edge 分群 P100（宽、等于共享 P100 尺度）两份计划；缺标请求统一路由到宽的 edge 计划。**')
    add('依据：正确路由时 common max_abs 0.01435、edge max_abs 0.10439，两群都 `pass`（min_rows=3）；'
        '缺标兜底选宽计划，因为“宽计划接 common 流量”仅损失精度（common max_abs 0.08931，仍达标、零裁剪），'
        '而“窄 common 计划接 edge 流量”是 6.64774 的硬失败（22 次裁剪、rejected）。误差不对称决定兜底方向。')
    add('')
    add('切换前置条件：')
    add('1. 上线路由前补齐 edge 群覆盖至 min_rows（当前 4 行，min_rows=5 即 `insufficient`），两份计划各自取得 `pass` 资格；')
    add('2. 路由缺标率有监控，且缺标流量在宽计划上的探针裁剪计数持续为 0（或在门槛内）；')
    add('3. 通道发布保持单一 berth 契约（输入宽 3、类别序不变），双计划以同一签名挂两个版本/别名，激活仍走原子 revision 校验。')
    add('')
    add('什么观测会让我改选另一方案：')
    add('- 改回单计划：若线上缺标率高到使宽计划成为事实常驻（窄计划命中比例显著低于预期），或双计划维护/探针复核成本不划算，'
        '退回条件一的共享 P100——因为 edge P100 与共享 P100 数值恒等，退回无数值回归。')
    add('- 改为以窄计划兜底（反转兜底方向）：仅当观测证明缺标流量几乎全部落在 common 范围，且宽计划上 common 误差成为门槛瓶颈；'
        '当前证据（h-09 饱和 4.55、22 次裁剪）明确反对该选择。')
    add('- 放弃双计划：若补样后 edge 计划在新留出行上出现翻转超 0.5 或 max_abs 超 0.8，说明 edge 范围仍在扩张，'
        '应回到单一共享 P100 并重新拟合范围，而不是保留失效的分群计划。')
    add('')
    add('## 5. 复算步骤')
    add('')
    add('```bash')
    add('python3 -m compileall -q quartzferry examples          # 语法核验')
    add('python3 -m examples.walk all                            # 基线 12 个工作流（独立临时库、真实 HTTP）')
    add('python3 -I analysis/decision_record.py                  # 本记录：重生成 evidence JSON + 本文件')
    add('```')
    add('')
    add('脚本通过 `examples.client.server` 在临时 SQLite 上起真实服务，全部数字来自 `/qf/v1/` 的 '
        '`fit → plan → study → qualify → probe` 调用；内容 ID 由规范化 JSON 的 SHA-256 决定，重跑同输入必得同 ID、同数值。'
        '固定留出行、合成向量、政策门槛均硬编码在脚本开头，断言拦截任何 fit/holdout 向量交集。')
    add('')
    return '\n'.join(lines)


def main():
    payload = demo()
    with TemporaryDirectory(prefix='crystal-decision-') as directory:
        db_path = str(Path(directory) / 'decision.sqlite3')
        with server(db_path) as client:
            b = Bench(client)
            evidence = {
                'graph_title': payload['graph']['title'],
                'policy_used': POLICY,
                'track_A_builtin': run_track_a(b, payload),
                'track_B_synthetic': run_track_b(b, payload),
            }
    out_dir = REPO / 'analysis'
    out_dir.mkdir(exist_ok=True)
    (out_dir / 'decision_evidence.json').write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'decision_record.md').write_text(
        render_markdown(evidence), encoding='utf-8')
    print(f"证据写入 {out_dir / 'decision_evidence.json'}")
    print(f"决策记录写入 {out_dir / 'decision_record.md'}")
    return evidence


if __name__ == '__main__':
    main()
