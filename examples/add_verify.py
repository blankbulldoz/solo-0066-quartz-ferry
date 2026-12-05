"""跨尺度 Add 的独立数值核验：可直接在仓库内运行。

运行方式（仅需 Python 3.11+ 标准库）::

    python3 -m examples.add_verify            # 构造电池 + 变异自检 + 真实 HTTP 探针审计
    python3 -m examples.add_verify --no-http  # 只走库内 compile_plan / study.probe 入口
    python3 -m unittest discover -s tests -v  # 同一套核验的 unittest 包装

核验的数值契约（见 ``PROJECT_SPEC.md``「图与数值契约」）
--------------------------------------------------------
Add 两侧整数 ``A``、``B`` 各自携带本张量尺度 ``sa``、``sb`` 到达汇合点；
参考内核先按各自尺度解释到同一实数轴 ``real = A*sa + B*sb``，再用汇合张量
尺度 ``sj`` 做**一次**半步远离零舍入，最后裁剪到 ``[-127, 127]``，裁剪计数
单独记录（``quartzferry/precision/kernel.py:apply`` 的 add 分支与
``quartzferry/precision/units.py:encode``）。

当 ``sa != sb`` 时，若错误地先把每一侧分别换到汇合网格、各自舍入后再相加
（两次舍入），汇合整数可能与正确次序相差 1；而下游 Dense + argmax 仍可能
给出完全相同的类别。因此本核验不只看最终类别，而是：

1. 用 ``fractions.Fraction`` 写**独立精确 oracle**，逐案手算汇合点
   ``q = (A*sa + B*sb) / sj`` 的一次舍入结果与「分别舍入再相加」对照值，
   覆盖正半步、负半步、相消、正负输出裁剪边界，以及一组次序区分用例；
2. 再用一份独立的浮点规格重放（自己的舍入/编码/指令遍历，不调用被测的
   ``units``/``kernel``）对 ``compile_plan`` 产出的指令清单重放整条图，
   与 ``study.probe.probe`` 重开的真实探针 trace 逐张量、逐通道比较，
   定位器按拓扑顺序报告**第一处失配**（张量键 + 通道 + 字段 + 期望值/实际值）；
3. 内置变异自检：把 ``quartzferry.precision.execute.apply`` 的 add 分支
   临时换成「分别舍入再相加」，重放区分用例，断言核验器必须在
   ``join[0]`` 捕获 ``3 vs 4`` 的首次失配——证明失败信号确实存在；
4. 另起真实 HTTP 服务，沿 ``POST graph/corpus/fit/plan/study`` 与
   ``GET study/{id}/probe/{row}`` 入口审计内置琥珀残差图的 12 条留出探针，
   在真实拟合尺度上复算汇合点。

输入如何让指定尺度与整数到达汇合点
----------------------------------
构造图 ``cross-add-junction``（``input_width=2``，四个节点
``arm_a -> join <- arm_b -> logits``）用两条稀疏 Dense 臂把两个输入通道
分别送到 Add 的两侧。尺度以与 ``POST /qf/v1/fit`` 落库 ``ranges`` 相同的
清单形状显式交给同一个 ``precision.plan.compile_plan`` 编译：

    s_in = 1/4, s_arm_a = 3/8, s_arm_b = 3/16, s_join = 1/4, s_logits = 1/4

臂权重取补偿增益 ``wa = s_arm_a / s_in = 3/2``（只压在通道 0）、
``wb = s_arm_b / s_in = 3/4``（只压在通道 1），偏置为 0。每个用例指定汇合
点想要的整数对 ``(A, B)``，输入特征取 ``[A*s_in, B*s_in]``——均为二进制
分数，除以 ``s_in`` 恰为整数 ``A, B``，所以输入编码零舍入、零裁剪。编译期
权重按各行最大绝对值 /127 量化为 ±127，累加单位为 ``s_in*(|w|/127)``，
整数累加还原的臂实数值恰为 ``A*s_arm_a``、``B*s_arm_b``；运行时逐案断言
探针里 ``in``/``arm_a``/``arm_b`` 的整数就是声明值，血缘不通会先在
``in`` 或臂张量处报首次失配，而不会把上游误差误记到汇合点。

次序区分用例 ``discrim-order``：``(A, B) = (1, 2)``，
``q = (1*3/8 + 2*3/16) / (1/4) = 3``（精确整数）。
正确一次舍入得 ``J = 3``；错误的分别舍入为
``round_away(3/2) + round_away(3/2) = 2 + 2 = 4``。
下游 ``logits`` 权重 ``[1],[-1]``、尺度 1/4，两种汇合值分别产生
``[3, -3]`` 与 ``[4, -4]``，有序 argmax 都是第 0 类「甲类」——最终类别
完全一致，但核验在 ``join[0]`` 就能给出清楚的失败信号。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import math
import sys
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from unittest import mock

# 既支持 `python3 -m examples.add_verify`（仓库根目录），也支持直接
# `python3 examples/add_verify.py`：脚本方式运行时把仓库根加入 sys.path。
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quartzferry.corpus import catalog
from quartzferry.graph import model
from quartzferry.precision import execute as execute_mod
from quartzferry.precision.kernel import apply as kernel_apply
from quartzferry.precision import plan as plan_mod
from quartzferry.study import probe as probe_mod

# ---------------------------------------------------------------------------
# 尺度与用例表：所有尺度都是二进制分数，设计的半步在 Python 浮点链上也精确落点
# ---------------------------------------------------------------------------

GRAPH_ID = 'cross-add-junction-verify'
GRAPH_TITLE = '跨尺度 Add 汇合数值核验图'
LABELS = ['甲类', '乙类']

SCALES = {'in': 0.25, 'arm_a': 0.375, 'arm_b': 0.1875, 'join': 0.25, 'logits': 0.25}
FRAC = {key: Fraction(value) for key, value in SCALES.items()}

LIMIT = 127


@dataclass(frozen=True)
class JunctionCase:
    """一条汇合点用例。

    ``a``/``b`` 是声明到达 Add 两侧的整数；``join_one`` 是一次舍入并裁剪后
    探针 ``join.integers`` 应有的值；``join_naive`` 是「分别舍入再相加」并
    裁剪后的对照值；``clipped`` 是一次舍入规则下的裁剪计数。
    """

    cid: str
    category: str
    a: int
    b: int
    join_one: int
    join_naive: int
    clipped: int
    discriminator: bool = False
    note: str = ''


JUNCTION_CASES: list[JunctionCase] = [
    JunctionCase('quarter-pos', '近零正侧（q=3/4 → 1，常规最近舍入）', 0, 1, 1, 1, 0,
                 note='B 路贡献 3/4 个汇合单位，最近舍入为 +1'),
    JunctionCase('quarter-neg', '近零负侧（q=-3/4 → -1，常规最近舍入）', 0, -1, -1, -1, 0,
                 note='负侧 -3/4 最近舍入为 -1'),
    JunctionCase('half-pos', '正半步（q=3/2 → +2，远离零）', 1, 0, 2, 2, 0,
                 note='A 路单独落在 1.5 半步，远离零到 2'),
    JunctionCase('half-neg', '负半步（q=-3/2 → -2，远离零）', -1, 0, -2, -2, 0,
                 note='负向 1.5 半步远离零到 -2'),
    JunctionCase('half-pos-wide', '正半步（q=9/2 → +5；区别于偶舍入 4）', 3, 0, 5, 5, 0,
                 note='4.5 恰为半步，远离零到 5（round-half-to-even 会得 4）'),
    JunctionCase('half-neg-wide', '负半步（q=-9/2 → -5；区别于偶舍入 -4）', -3, 0, -5, -5, 0,
                 note='-4.5 恰为半步，远离零到 -5'),
    JunctionCase('cancel-exact', '相消（1.5 与 -1.5 精确抵消）', 1, -2, 0, 0, 0,
                 note='A*sa + B*sb = 3/8 - 3/8 = 0，汇合整数为 0'),
    JunctionCase('discrim-order', '次序区分（q=3：一次舍入 3 vs 分别舍入 4）',
                 1, 2, 3, 4, 0, discriminator=True,
                 note='两路各落在 +3/2 半步；分别舍入各进 1 得 4，先求和恰为整数 3'),
    JunctionCase('bound-inside-pos', '输出边界内（q=126.75 → 127，不裁剪）',
                 84, 1, 127, 127, 0,
                 note='2*84+1=169 个 3/4 网格点，q=507/4'),
    JunctionCase('bound-tie-pos', '正输出裁剪阈值半步（q=127.5 → 128 → 裁剪 127）',
                 85, 0, 127, 127, 1,
                 note='半步先远离零舍入到 128，再被裁剪为 127，裁剪计数 1'),
    JunctionCase('bound-over-pos', '正输出越界（q=128.25 → 128 → 裁剪 127）',
                 85, 1, 127, 127, 1,
                 note='舍入原值 128 超过 INT8 上界，裁剪计数 1'),
    JunctionCase('bound-inside-neg', '负输出边界内（q=-126.75 → -127）',
                 -84, -1, -127, -127, 0,
                 note='负向对称，保留 -127'),
    JunctionCase('bound-tie-neg', '负输出裁剪阈值半步（q=-127.5 → -128 → 裁剪 -127）',
                 -85, 0, -127, -127, 1,
                 note='负半步远离零到 -128，裁剪为 -127，裁剪计数 1'),
]

DISCRIMINATOR = next(case for case in JUNCTION_CASES if case.discriminator)


# ---------------------------------------------------------------------------
# 独立 oracle：精确有理数契约 + 独立浮点规格重放
# ---------------------------------------------------------------------------

def round_away_fraction(value: Fraction) -> int:
    """半步远离零的精确有理数舍入（与 units.rounded 同一约定，独立实现）。"""
    if value >= 0:
        return math.floor(value + Fraction(1, 2))
    return -math.floor(-value + Fraction(1, 2))


def round_away_float(number: float) -> int:
    """Python 浮点比率下的半步远离零舍入（独立重写，供规格重放与 HTTP 审计）。"""
    magnitude = abs(number)
    base = math.floor(magnitude)
    rounded = base + (1 if magnitude - base >= 0.5 else 0)
    return -rounded if number < 0 else rounded


def clip_int(value: int) -> int:
    return max(-LIMIT, min(LIMIT, value))


def encode_spec(values, unit: float):
    """独立版 encode：一次舍入 + 裁剪，返回 (裁剪后整数, 裁剪计数)。"""
    raw = [round_away_float(value / unit) for value in values]
    clipped_count = sum(abs(value) > LIMIT for value in raw)
    return [clip_int(value) for value in raw], clipped_count


def argmax_first(values) -> int:
    """并列最大取较早通道（与 graph.floating.winner 同一契约，独立实现）。"""
    best = 0
    for index in range(1, len(values)):
        if values[index] > values[best]:
            best = index
    return best


def features_for(case: JunctionCase):
    return [case.a * SCALES['in'], case.b * SCALES['in']]


def junction_expectation(case: JunctionCase) -> 'JunctionExpectation':
    """从声明的上游整数对与尺度表，精确复算汇合点两种次序的结果。"""
    sa, sb, sj = FRAC['arm_a'], FRAC['arm_b'], FRAC['join']
    q = (Fraction(case.a) * sa + Fraction(case.b) * sb) / sj
    one_raw = round_away_fraction(q)
    one_clipped = clip_int(one_raw)
    one_count = sum(abs(v) > LIMIT for v in [one_raw])
    naive_raw = (round_away_fraction(Fraction(case.a) * sa / sj)
                 + round_away_fraction(Fraction(case.b) * sb / sj))
    naive_clipped = clip_int(naive_raw)
    naive_count = sum(abs(v) > LIMIT for v in [naive_raw])
    return JunctionExpectation(q=q, one_raw=one_raw, one_clipped=one_clipped,
                               one_clip_count=one_count, naive_raw=naive_raw,
                               naive_clipped=naive_clipped, naive_clip_count=naive_count)


@dataclass(frozen=True)
class JunctionExpectation:
    q: Fraction
    one_raw: int
    one_clipped: int
    one_clip_count: int
    naive_raw: int
    naive_clipped: int
    naive_clip_count: int


def spec_walk(plan: dict, features, overrides: dict | None = None) -> dict:
    """按编译清单独立重放整条整数图（不导入/调用 kernel 与 units）。

    ``overrides`` 可把某个张量的整数替换为反事实值（用于推算错误次序的下游
    argmax）；替换只影响其后继指令。
    """
    overrides = overrides or {}
    scales = plan['scales']
    integers, clipped = encode_spec(features, scales['in'])
    trace = {'in': {'integers': integers, 'clipped': clipped, 'scale': scales['in'],
                    'values': [item * scales['in'] for item in integers]}}
    for instruction in plan['instructions']:
        names = instruction['inputs']
        inputs = [trace[name]['integers'] for name in names]
        input_units = [scales[name] for name in names]
        kind = instruction['op']
        if kind == 'dense':
            left = inputs[0]
            numerators = [sum(weight * value for weight, value in zip(weights, left)) + bias
                          for weights, bias in zip(instruction['weights'], instruction['biases'])]
            real = [numerator * unit for numerator, unit in
                    zip(numerators, instruction['accumulation_units'])]
        elif kind == 'add':
            real = [a * input_units[0] + b * input_units[1]
                    for a, b in zip(inputs[0], inputs[1])]
        elif kind == 'relu':
            real = [max(0.0, value) * input_units[0] for value in inputs[0]]
        else:  # concat：保持输入序
            real = [value * unit for tensor, unit in zip(inputs, input_units) for value in tensor]
        integers, clipped = encode_spec(real, scales[instruction['key']])
        key = instruction['key']
        trace[key] = {'integers': integers, 'clipped': clipped, 'scale': scales[key],
                      'values': [item * scales[key] for item in integers]}
        if key in overrides:
            replaced = list(overrides[key])
            trace[key] = {'integers': replaced, 'clipped': 0, 'scale': scales[key],
                          'values': [item * scales[key] for item in replaced]}
    return trace


# ---------------------------------------------------------------------------
# 夹具：沿现有 graph 规范化与 plan 编译入口构造目标图
# ---------------------------------------------------------------------------

def build_graph() -> dict:
    return model.normalize({
        'title': GRAPH_TITLE,
        'input_width': 2,
        'output': 'logits',
        'labels': LABELS,
        'nodes': [
            # 补偿权重 wa = s_arm_a / s_in = 3/2：通道 0 的输入整数即 A
            {'key': 'arm_a', 'op': 'dense', 'inputs': ['in'],
             'weights': [[1.5, 0.0]], 'bias': [0.0]},
            # 补偿权重 wb = s_arm_b / s_in = 3/4：通道 1 的输入整数即 B
            {'key': 'arm_b', 'op': 'dense', 'inputs': ['in'],
             'weights': [[0.0, 0.75]], 'bias': [0.0]},
            {'key': 'join', 'op': 'add', 'inputs': ['arm_a', 'arm_b']},
            {'key': 'logits', 'op': 'dense', 'inputs': ['join'],
             'weights': [[1.0], [-1.0]], 'bias': [0.0, 0.0]},
        ],
    })


def build_plan(graph: dict | None = None) -> dict:
    graph = graph or build_graph()
    fit_record = {'graph': GRAPH_ID,
                  'ranges': {key: {'scale': scale} for key, scale in SCALES.items()}}
    return plan_mod.compile_plan(graph, GRAPH_ID, fit_record, 'add-verify-fit')


def build_holdout() -> dict:
    return catalog.normalize({
        'title': '跨尺度 Add 核验留出',
        'role': 'holdout',
        'width': 2,
        'rows': [{'id': case.cid, 'cohort': 'junction', 'features': features_for(case)}
                 for case in JUNCTION_CASES],
    })


def build_fixture():
    graph = build_graph()
    return graph, build_plan(graph), build_holdout()


# ---------------------------------------------------------------------------
# 失配定位与用例评估
# ---------------------------------------------------------------------------

@dataclass
class Mismatch:
    key: str
    channel: int | None
    field: str
    expected: object
    actual: object
    hint: str = ''

    def location(self) -> str:
        where = self.key if self.channel is None else f'{self.key}[{self.channel}]'
        return f'{where}.{self.field}'


def compare_traces(expected: dict, probe_tensors: list[dict]) -> Mismatch | None:
    """按探针给出的拓扑顺序逐张量、逐通道比较，返回第一处失配。"""
    actual = {item['key']: item for item in probe_tensors}
    for item in probe_tensors:
        key = item['key']
        if key not in expected:
            continue
        want = expected[key]
        if item.get('scale') != want['scale']:
            return Mismatch(key, None, 'scale', want['scale'], item.get('scale'))
        if item.get('clipped') != want['clipped']:
            return Mismatch(key, None, 'clipped', want['clipped'], item.get('clipped'))
        want_ints, got_ints = want['integers'], item['integers']
        if len(want_ints) != len(got_ints):
            return Mismatch(key, None, 'width', len(want_ints), len(got_ints))
        for channel, (wanted, observed) in enumerate(zip(want_ints, got_ints)):
            if wanted != observed:
                hint = ''
                if key == 'join':
                    hint = '汇合点应只做一次半步远离零舍入；若实际值等于「分别舍入再相加」对照，' \
                           '说明 Add 次序被改坏（详见 discrim-order 用例）。'
                return Mismatch(key, channel, 'integers', wanted, observed, hint)
        for channel, (wanted, observed) in enumerate(zip(want['values'], item['values'])):
            if not math.isclose(wanted, observed, rel_tol=1e-12, abs_tol=1e-12):
                return Mismatch(key, channel, 'values', wanted, observed)
    return None


@dataclass
class CaseResult:
    case: JunctionCase
    probe: dict
    expectation: JunctionExpectation
    mismatch: Mismatch | None
    argmax_one: int
    argmax_naive: int

    @property
    def ok(self) -> bool:
        return self.mismatch is None


def evaluate_case(case: JunctionCase, graph: dict, plan: dict, holdout: dict) -> CaseResult:
    """走现有探针入口重放单个用例，并与独立预期对拍。"""
    probe_doc = probe_mod.probe(graph, plan, holdout, case.cid)
    expectation = junction_expectation(case)
    expected_trace = spec_walk(plan, features_for(case))
    mismatch = compare_traces(expected_trace, probe_doc['tensors'])

    tensors = {item['key']: item for item in probe_doc['tensors']}
    join_actual = tensors['join']
    # 精确有理数契约兜底：即使浮点规格 oracle 与内核共享浮点习惯，精确 oracle 仍独立裁决
    if mismatch is None and (join_actual['integers'] != [expectation.one_clipped]
                            or join_actual['clipped'] != expectation.one_clip_count):
        mismatch = Mismatch('join', 0, 'integers/clipped',
                           (expectation.one_clipped, expectation.one_clip_count),
                           (join_actual['integers'], join_actual['clipped']))
    # 声明整数血缘：指定的 A/B 必须真的到达汇合点
    lineage = [('in', tensors['in']['integers'], [case.a, case.b]),
               ('arm_a', tensors['arm_a']['integers'], [case.a]),
               ('arm_b', tensors['arm_b']['integers'], [case.b])]
    if mismatch is None:
        for key, observed, wanted in lineage:
            if observed != wanted:
                channel = next((i for i, (x, y) in enumerate(zip(observed, wanted)) if x != y), 0)
                mismatch = Mismatch(key, channel, 'integers', wanted, observed,
                                    '上游整数未按构造到达汇合点，先于 join 失配。')
                break

    naive_trace = spec_walk(plan, features_for(case),
                            overrides={'join': [expectation.naive_clipped]})
    argmax_one = argmax_first(tensors['logits']['values'])
    argmax_naive = argmax_first(naive_trace['logits']['values'])
    return CaseResult(case=case, probe=probe_doc, expectation=expectation, mismatch=mismatch,
                      argmax_one=argmax_one, argmax_naive=argmax_naive)


@dataclass
class BatteryResult:
    results: list[CaseResult]

    @property
    def ok(self) -> bool:
        return all(result.ok for result in self.results)

    def failures(self) -> list[CaseResult]:
        return [result for result in self.results if not result.ok]


def run_battery(graph: dict, plan: dict, holdout: dict, verbose: bool = True) -> BatteryResult:
    results = [evaluate_case(case, graph, plan, holdout) for case in JUNCTION_CASES]
    if verbose:
        print('── 构造用例电池：compile_plan 编译 + study.probe.probe 逐案重放 ──')
        for result in results:
            case, ex = result.case, result.expectation
            status = 'PASS' if result.ok else 'FAIL'
            line = (f'  [{status}] {case.cid:20s} (A,B)=({case.a:4d},{case.b:4d}) '
                    f'q={str(ex.q):>9s} 一次J={ex.one_clipped:4d} 分别J={ex.naive_clipped:4d} '
                    f'裁剪={ex.one_clip_count}')
            if case.discriminator:
                line += f'  argmax 一次={result.argmax_one} / 分别={result.argmax_naive}（须相同）'
            print(line)
            if not result.ok:
                mm = result.mismatch
                print(f'         ✗ 首次失配定位：{mm.location()}  期望={mm.expected!r} '
                      f'实际={mm.actual!r}')
                if mm.hint:
                    print(f'         ↳ {mm.hint}')
        disc = next(r for r in results if r.case.discriminator)
        print(f'  次序区分用例 {DISCRIMINATOR.cid}: 一次舍入 join={disc.expectation.one_clipped}，'
              f'分别舍入 join={disc.expectation.naive_clipped}；'
              f'下游 argmax 均为 {disc.argmax_one}（{graph["labels"][disc.argmax_one]}），'
              f'join 张量差值即失败信号落点。')
    return BatteryResult(results)


# ---------------------------------------------------------------------------
# 变异自检：把 Add 换成错误的「分别舍入再相加」，核验器必须在 join 捕获
# ---------------------------------------------------------------------------

def naive_separate_round_apply(instruction, inputs, input_units, output_unit):
    """错误次序的影子 Add：每侧先换到汇合输出网格并各自舍入，再相加、裁剪。

    非 Add 指令委托真实内核，保证变异只作用于汇合次序。
    """
    if instruction['op'] != 'add':
        return kernel_apply(instruction, inputs, input_units, output_unit)
    left, right = inputs
    unit_left, unit_right = input_units
    summed = []
    for a, b in zip(left, right):
        aligned_left = round_away_float(a * unit_left / output_unit)
        aligned_right = round_away_float(b * unit_right / output_unit)
        summed.append(aligned_left + aligned_right)
    clipped_count = sum(abs(value) > LIMIT for value in summed)
    return [clip_int(value) for value in summed], clipped_count


@dataclass
class MutationResult:
    case: JunctionCase
    mismatch: Mismatch | None
    mutated_join: list
    detected: bool


def run_mutation_check(graph: dict, plan: dict, holdout: dict, verbose: bool = True) -> MutationResult:
    case = DISCRIMINATOR
    with mock.patch.object(execute_mod, 'apply', naive_separate_round_apply):
        mutated_probe = probe_mod.probe(graph, plan, holdout, case.cid)
    expected_trace = spec_walk(plan, features_for(case))
    mismatch = compare_traces(expected_trace, mutated_probe['tensors'])
    mutated_join = {item['key']: item for item in mutated_probe['tensors']}['join']['integers']
    detected = (mismatch is not None and mismatch.key == 'join' and mismatch.channel == 0
                and mismatch.expected == case.join_one and mismatch.actual == case.join_naive)
    if verbose:
        print('── 变异自检：Add 内核被替换为「分别舍入再相加」后重放 discrim-order ──')
        if detected:
            print(f'  ✓ 核验器捕获变异：首次失配 {mismatch.location()} '
                  f'期望一次舍入={mismatch.expected}，变异实际={mismatch.actual}；'
                  f'变异 trace 的 join={mutated_join}，下游 argmax 仍可能相同，'
                  f'张量级定位给出明确失败信号。')
        else:
            print(f'  ✗ 核验器未能按预期定位变异：mismatch={mismatch}，mutated_join={mutated_join}')
    return MutationResult(case=case, mismatch=mismatch, mutated_join=mutated_join, detected=detected)


# ---------------------------------------------------------------------------
# 真实 HTTP 探针入口审计（内置琥珀残差图 + 真实拟合尺度）
# ---------------------------------------------------------------------------

@dataclass
class DiscChannel:
    row_id: str
    channel: int
    left_int: int
    right_int: int
    one_round: int
    separate: int
    int8_class: str
    float_class: str


@dataclass
class HttpAuditResult:
    rows_audited: int
    tensor_count: int
    mismatches: list[Mismatch] = field(default_factory=list)
    discriminating: list[DiscChannel] = field(default_factory=list)
    entry_consistent: bool = True

    @property
    def ok(self) -> bool:
        return not self.mismatches and self.entry_consistent


def audit_probe_document(plan: dict, probe_doc: dict, row: dict) -> tuple[list[Mismatch], list[DiscChannel]]:
    tensors = {item['key']: item for item in probe_doc['tensors']}
    add_instruction = next(item for item in plan['instructions'] if item['op'] == 'add')
    left_key, right_key = add_instruction['inputs']
    join_key = add_instruction['key']
    left, right, join = tensors[left_key], tensors[right_key], tensors[join_key]
    mismatches: list[Mismatch] = []
    discriminating: list[DiscChannel] = []
    for channel, (a, b) in enumerate(zip(left['integers'], right['integers'])):
        sa, sb, sj = left['scale'], right['scale'], join['scale']
        q = (a * sa + b * sb) / sj
        one_raw = round_away_float(q)
        one = clip_int(one_raw)
        if join['integers'][channel] != one:
            mismatches.append(Mismatch(join_key, channel, 'integers', one,
                                       join['integers'][channel],
                                       'HTTP 探针 join 与独立一次舍入复算不一致'))
        separate = clip_int(round_away_float(a * sa / sj) + round_away_float(b * sb / sj))
        if one != separate:
            discriminating.append(DiscChannel(
                row_id=row['id'], channel=channel, left_int=a, right_int=b,
                one_round=one, separate=separate,
                int8_class=row.get('int8_class', ''), float_class=row.get('float_class', '')))
    return mismatches, discriminating


def run_http_track(verbose: bool = True) -> HttpAuditResult:
    from examples.client import server
    from examples.payloads import demo

    payload = demo()
    result = HttpAuditResult(rows_audited=0, tensor_count=0)
    logs = io.StringIO()
    try:
        with tempfile.TemporaryDirectory(prefix='add-verify-http-') as directory:
            db_path = Path(directory) / 'add-verify.sqlite3'
            with contextlib.redirect_stderr(logs):
                with server(str(db_path)) as client:
                    graph_id = client.send('graph', payload['graph'])['id']
                    fit_corpus_id = client.send('corpus', payload['fit'])['id']
                    holdout_id = client.send('corpus', payload['holdout'])['id']
                    fit_record = client.send('fit', {'graph': graph_id, 'corpus': fit_corpus_id,
                                                     'percentile': 100})
                    compiled = client.send('plan', {'graph': graph_id, 'fit': fit_record['id']})
                    study = client.send('study', {'plan': compiled['id'], 'holdout': holdout_id})
                    result.tensor_count = 1 + len(compiled['instructions'])
                    for row in study['rows']:
                        probe_doc = client.send(f"study/{study['id']}/probe/{row['id']}")
                        result.rows_audited += 1
                        if probe_doc['tensors'][-1]['values'] != row['int8']:
                            result.entry_consistent = False
                        mismatches, discriminating = audit_probe_document(compiled, probe_doc, row)
                        result.mismatches.extend(mismatches)
                        result.discriminating.extend(discriminating)
    except Exception:
        if logs.getvalue().strip():
            print(logs.getvalue(), file=sys.stderr)
        raise

    if verbose:
        print('── 真实 HTTP 入口审计：examples.payloads 琥珀残差图（fit→plan→study→probe）──')
        print(f'  审计留出样本 {result.rows_audited} 行，每行探针张量 {result.tensor_count} 个；'
              f'末张量 values 与冻结试验 int8 一致：{result.entry_consistent}')
        if result.mismatches:
            for mm in result.mismatches[:10]:
                print(f'  ✗ {mm.location()} 期望={mm.expected!r} 实际={mm.actual!r}')
        else:
            print('  ✓ 全部探针的 join 整数与独立一次舍入复算逐项一致（含真实拟合尺度）')
        if result.discriminating:
            print(f'  真实数据中 {len(result.discriminating)} 个汇合通道可区分两种舍入次序'
                  f'（最终类别仍可能相同）：')
            for item in result.discriminating:
                print(f'    · {item.row_id} ch{item.channel}: 上游整数 '
                      f'({item.left_int},{item.right_int}) → 一次舍入={item.one_round}，'
                      f'分别舍入={item.separate}；试验类别 {item.int8_class} / 浮点类别 '
                      f'{item.float_class}')
        else:
            print('  真实 demo 数据未出现次序分歧通道（构造电池已保证区分用例）。')
    return result


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def table_self_check() -> None:
    """用精确 oracle 复核用例表内嵌的手算预期，防止表格与公式漂移。"""
    for case in JUNCTION_CASES:
        ex = junction_expectation(case)
        if (ex.one_clipped != case.join_one or ex.naive_clipped != case.join_naive
                or ex.one_clip_count != case.clipped):
            raise RuntimeError(
                f'用例表 {case.cid} 的内嵌预期与精确 oracle 不一致：'
                f'table=({case.join_one},{case.join_naive},{case.clipped}) '
                f'oracle=({ex.one_clipped},{ex.naive_clipped},{ex.one_clip_count})')
    discriminators = [c for c in JUNCTION_CASES if c.join_one != c.join_naive]
    if not discriminators:
        raise RuntimeError('用例电池缺少能区分两种舍入次序的数据')
    disc = DISCRIMINATOR
    ex = junction_expectation(disc)
    if ex.one_clipped == ex.naive_clipped:
        raise RuntimeError('discrim-order 用例未能区分两种舍入次序')


def run_suite(include_http: bool = True, verbose: bool = True):
    table_self_check()
    graph, plan, holdout = build_fixture()
    if verbose:
        print('=' * 78)
        print('晶渡 Quartz Ferry · 跨尺度 Add 数值核验')
        print('规则：两侧整数按各自尺度对齐 → 先求和 → 一次半步远离零舍入 → 裁剪')
        print(f'构造图 {GRAPH_ID}：尺度 in={SCALES["in"]} arm_a={SCALES["arm_a"]} '
              f'arm_b={SCALES["arm_b"]} join={SCALES["join"]} logits={SCALES["logits"]}')
        print('输入特征 = [A*s_in, B*s_in]，臂补偿权重 wa=sa/s_in=1.5、wb=sb/s_in=0.75，'
              '指定整数经真实编译与探针到达 join')
        print('=' * 78)
    battery = run_battery(graph, plan, holdout, verbose=verbose)
    mutation = run_mutation_check(graph, plan, holdout, verbose=verbose)
    http_result = run_http_track(verbose=verbose) if include_http else None

    ok = battery.ok and mutation.detected and (http_result is None or http_result.ok)
    passed = sum(result.ok for result in battery.results)
    if verbose:
        print('-' * 78)
        print(f'构造电池：{passed}/{len(battery.results)} 逐张量一致；'
              f'变异定位：{"已在 join[0] 捕获" if mutation.detected else "未捕获"}；'
              f'HTTP 审计：'
              f'{("通过（" + str(http_result.rows_audited) + " 行）") if http_result and http_result.ok else ("跳过" if http_result is None else "失败")}')
        print('ADD_JUNCTION_VERIFY: PASS' if ok else 'ADD_JUNCTION_VERIFY: FAIL')
    return ok


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='跨尺度 Add 独立数值核验（compile/probe 入口 + 变异自检 + HTTP 探针审计）')
    parser.add_argument('--no-http', action='store_true', help='跳过真实 HTTP 服务探针审计，只跑库内入口')
    args = parser.parse_args(argv)
    try:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        ok = run_suite(include_http=not args.no_http)
    except Exception as error:  # 核验自身/环境异常也要给出清楚信号
        print(f'ADD_JUNCTION_VERIFY: ERROR {type(error).__name__}: {error}', file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
