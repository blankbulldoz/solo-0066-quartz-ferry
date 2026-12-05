"""Optional paired non-inferiority mode for the existing qualification.

The same frozen holdout batch is scored by the in-use (baseline) plan and the
candidate plan.  A row's flip is always decided against the *common floating
point winner class* of that row, so the two plans are compared on exactly the
same category contract.

Callers assign a device id to every holdout row.  Rows reported by one device
(even dozens of repeats) form a single cluster: for device ``j`` we first take
the mean paired flip difference over its own rows, then average the device
increments with equal weight across the ``D`` independent devices.  The one
sided bounds are Student-t bounds on those device-level increments.

The module is deliberately stdlib-only and deterministic so the acceptance
walk and the task verification can reproduce every number.
"""
import math
from collections import defaultdict

from quartzferry.values import Rejected, integer, key, mapping, number, sequence

MODE = 'paired_noninferior'
INTERVAL_KIND = 'student_t_one_sided'
DEFAULT_CONFIDENCE = 0.95

# Reason codes for the three-way scope decision.
REASON_PASS = 'upper_bound_within_margin'
REASON_REJECT = 'lower_bound_above_margin'
REASON_COVERAGE = 'device_coverage_below_floor'
REASON_STRADDLE = 'interval_straddles_margin'
REASON_SINGLE_DEVICE = 'interval_needs_at_least_two_devices'

#: Human-readable caliber statement carried by every NI qualification.
METHODOLOGY = {
    'estimand': (
        '同一批留出行上，令 F_p(r) 表示计划 p 的整数类别相对该行两计划共同'
        '浮点类别的翻转指示（0/1），逐行配对差 d(r)=F_candidate(r)-F_baseline(r)'
        '∈{-1,0,+1}。先在每个设备 j 的全部上报行内取均值得到设备增量 '
        'δ_j=mean(d(r))，再对 D 个独立设备等权平均：Δ=(1/D)·Σ_j δ_j。'
        'Δ>0 表示候选计划的类别翻转率高于在用计划。'
    ),
    'independent_unit': (
        '独立证据单位是设备，不是行。同一设备重复上报的数十行只贡献一个设备'
        '增量 δ_j；设备分母 D（而非行数）决定覆盖门槛、方差自由度与区间宽度。'
    ),
    'interval': (
        '对设备增量计算样本标准差 s=sqrt(Σ(δ_j-Δ)^2/(D-1)) 与标准误 '
        'SE=s/√D；在政策给定的单侧置信水平 c（默认 0.95）下取 Student-t 临界值 '
        't_{c,D-1}，给出单侧上界 U=Δ+t·SE 与单侧下界 L=Δ-t·SE。'
    ),
    'assumptions': [
        '区间把各设备视为相互独立的抽样单位，D 为独立设备数；同一设备的重复'
        '行彼此相关，不能按行数当作独立样本，否则高频设备会被重复计权。',
        '行级配对差只取 -1/0/+1，是离散结果；设备增量 δ_j 是若干离散值的平均，'
        '仍然离散且有界于 [-1,1]。t 区间以设备增量独立、同分布且近似连续'
        '（近似正态）为前提，D 很小时真实覆盖率只是近似；政策的独立设备数下限'
        '与比正态临界更保守的 t 临界值用于控制小样本风险。',
        '各设备上报行数不同会造成设备增量异方差；设备等权估计不按行数加权，'
        '区间方差取自设备之间的离散，而不是行级二项方差。',
    ],
    'decision_rule': (
        '逐范围（总体与每个指定群体）判定：D≥min_devices 且 U≤非劣界 margin '
        '才 pass；D<min_devices 一律 insufficient（低覆盖群体保持待补）；'
        '覆盖足够且 L>margin 判 rejected，已有充分证据的退回原样保留；'
        'L≤margin<U（区间跨界）判 insufficient，等待补充独立设备证据。'
        '汇总时任一范围 rejected 则资格 rejected，否则任一范围 insufficient '
        '则资格 insufficient，全部范围 pass 才为 pass；发布通道只接受 pass。'
    ),
    'replication': (
        '复制某台设备的全部行（每行按相同比例复制）不会改变该设备的行均值 '
        'δ_j，也不改变独立设备数 D 与设备间样本方差，因此 Δ、SE、L、U 和'
        '结论完全不变；增加的只是行计数。设备等权口径下一台设备永远只有一票，'
        '所以复制该设备的全部行不会提高证据重量。'
    ),
}


# ---------------------------------------------------------------------------
# Student-t one-sided quantile.  The degrees of freedom D-1 is always an
# integer, so the t CDF has an exact trigonometric closed form: with
# theta = atan(t/sqrt(nu)) and J_n(theta) = integral_theta^(pi/2) cos^n u du,
# F_t(t; nu) = 1 - K_nu * J_{nu-1}(theta), K_nu = Gamma((nu+1)/2) /
# (sqrt(pi) Gamma(nu/2)).  J is evaluated by its integration-by-parts
# recurrence; the quantile is found by bisection on t.
# ---------------------------------------------------------------------------

def _cos_tail_integral(n, theta):
    """J_n(theta) = ∫_theta^{π/2} cos^n u du for integer n >= 0."""
    j0 = math.pi / 2.0 - theta
    if n == 0:
        return j0
    sin_theta = math.sin(theta)
    j1 = 1.0 - sin_theta
    if n == 1:
        return j1
    cos_theta = math.cos(theta)
    j_km2, j_km1 = j0, j1
    for k in range(2, n + 1):
        jk = ((k - 1) / k) * j_km2 - (cos_theta ** (k - 1)) * sin_theta / k
        j_km2, j_km1 = j_km1, jk
    return j_km1


def _t_cdf(t, degrees_of_freedom):
    if t <= 0.0:
        return 0.5
    nu = degrees_of_freedom
    theta = math.atan(t / math.sqrt(nu))
    j = _cos_tail_integral(nu - 1, theta)
    log_constant = (math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0)
                     - 0.5 * math.log(math.pi))
    constant = math.exp(log_constant)
    return 1.0 - constant * j


def t_quantile(p, degrees_of_freedom):
    """One-sided Student-t critical value with P(T <= t) = p."""
    if type(degrees_of_freedom) is not int or degrees_of_freedom < 1:
        raise Rejected('t 区间需要至少 2 个独立设备（自由度 ≥ 1）')
    if not 0.5 < p < 1.0:
        raise Rejected('单侧置信水平须在 0.5 与 1 之间')
    low, high = 0.0, 1.0e6
    for _ in range(110):
        mid = (low + high) / 2.0
        if _t_cdf(mid, degrees_of_freedom) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


# ---------------------------------------------------------------------------
# Request contracts
# ---------------------------------------------------------------------------

def _pick(raw, names, default=None):
    for name in names:
        if name in raw and raw[name] is not None:
            return raw[name]
    return default


def normalize_policy(raw):
    """Validate the NI policy: margin, one-sided confidence, device floor."""
    mapping(raw, '成对非劣政策')
    margin = number(_pick(raw, ('margin', 'ni_margin', 'noninferior_margin')), '非劣界', 0.0, 1.0)
    confidence = number(_pick(raw, ('confidence', 'confidence_level', 'level'),
                              DEFAULT_CONFIDENCE), '单侧置信水平', 0.5, 0.9999)
    min_devices = integer(_pick(raw, ('min_devices', 'min_device_count',
                                      'min_independent_devices')), '独立设备数下限', 1, 512)
    cohorts = []
    seen = set()
    for item in sequence(raw.get('cohorts', []), '非劣分群政策', 0, 16):
        if isinstance(item, str):
            item = {'cohort': item}
        mapping(item, '非劣分群政策')
        name = key(_pick(item, ('cohort', 'name')), '群体')
        if name in seen:
            raise Rejected('非劣分群有重复')
        seen.add(name)
        cohorts.append({
            'cohort': name,
            'margin': number(_pick(item, ('margin',), margin), '分群非劣界', 0.0, 1.0),
            'confidence': number(_pick(item, ('confidence', 'confidence_level'), confidence),
                                 '分群单侧置信水平', 0.5, 0.9999),
            'min_devices': integer(_pick(item, ('min_devices', 'min_device_count'), min_devices),
                                   '分群独立设备数下限', 1, 512),
        })
    cohorts.sort(key=lambda item: item['cohort'])
    return {'margin': margin, 'confidence': confidence, 'min_devices': min_devices,
            'interval': INTERVAL_KIND, 'cohorts': cohorts}


def normalize_devices(raw, row_ids):
    """Validate the row-id -> device-id assignment for the paired batch.

    Accepts either a mapping ``{row_id: device_id}`` or a list of
    ``{row|row_id|id, device|device_id}`` entries.
    """
    if isinstance(raw, list):
        converted = {}
        for entry in sequence(raw, '设备映射', 1, 4096):
            mapping(entry, '设备映射条目')
            row_id = _pick(entry, ('row', 'row_id', 'id'))
            device_id = _pick(entry, ('device', 'device_id'))
            if row_id is None or device_id is None:
                raise Rejected('设备映射条目须包含行 ID 与设备 ID')
            converted[str(row_id)] = device_id
        raw = converted
    mapping(raw, '设备映射')
    if not raw:
        raise Rejected('设备映射不能为空：须为每个留出行指定设备 ID')
    row_id_set = set(row_ids)
    devices = {}
    for raw_row, raw_device in raw.items():
        row_id = key(raw_row, '留出行 ID')
        if row_id not in row_id_set:
            raise Rejected(f'设备映射包含对照中不存在的行：{row_id}')
        devices[row_id] = key(raw_device, '设备 ID')
    missing = sorted(row_id_set - set(devices))
    if missing:
        preview = '、'.join(missing[:5])
        suffix = ' 等' if len(missing) > 5 else ''
        raise Rejected(f'以下留出行未指定设备：{preview}{suffix}')
    return devices


def _class(row, field, row_id):
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise Rejected(f'对照行 {row_id} 缺少类别记录 {field}')
    return value


def align_pairs(candidate, baseline, devices):
    """Align the two frozen studies by row id and build common-float pairs."""
    candidate_rows = candidate.get('rows')
    baseline_rows = baseline.get('rows')
    if not isinstance(candidate_rows, list) or not isinstance(baseline_rows, list):
        raise Rejected('两份对照都必须包含逐行证据')
    candidate_by_id = {}
    for row in candidate_rows:
        rid = row.get('id')
        if not isinstance(rid, str) or rid in candidate_by_id:
            raise Rejected('候选试验的行 ID 缺失或重复')
        candidate_by_id[rid] = row
    baseline_by_id = {}
    for row in baseline_rows:
        rid = row.get('id')
        if not isinstance(rid, str) or rid in baseline_by_id:
            raise Rejected('在用计划试验的行 ID 缺失或重复')
        baseline_by_id[rid] = row
    if set(candidate_by_id) != set(baseline_by_id):
        raise Rejected('在用计划与候选计划必须对照同一批留出行（行 ID 集合一致）')
    pairs = []
    for rid in (row['id'] for row in candidate_rows):
        current = candidate_by_id[rid]
        old = baseline_by_id[rid]
        cohort = key(current.get('cohort'), f'行 {rid} 的群体')
        if old.get('cohort') != cohort:
            raise Rejected(f'行 {rid} 的群体在两份试验中不一致')
        float_class = _class(current, 'float_class', rid)
        if _class(old, 'float_class', rid) != float_class:
            raise Rejected(f'行 {rid} 的共同浮点类别在两份试验中不一致，不能配对')
        candidate_class = _class(current, 'int8_class', rid)
        baseline_class = _class(old, 'int8_class', rid)
        candidate_flip = candidate_class != float_class
        baseline_flip = baseline_class != float_class
        if bool(current.get('flipped', candidate_flip)) != candidate_flip:
            raise Rejected(f'行 {rid} 候选计划的翻转记录与类别不一致')
        if bool(old.get('flipped', baseline_flip)) != baseline_flip:
            raise Rejected(f'行 {rid} 在用计划的翻转记录与类别不一致')
        pairs.append({
            'id': rid,
            'cohort': cohort,
            'device': devices[rid],
            'float_class': float_class,
            'baseline_class': baseline_class,
            'candidate_class': candidate_class,
            'baseline_flipped': bool(baseline_flip),
            'candidate_flipped': bool(candidate_flip),
            'difference': int(candidate_flip) - int(baseline_flip),
        })
    return pairs


# ---------------------------------------------------------------------------
# Device-equal-weighted analysis
# ---------------------------------------------------------------------------

def scope_analysis(name, label, pairs, policy):
    """One scope (overall or one cohort): device equal-weight NI bounds."""
    scoped = [pair for pair in pairs if name == 'overall' or pair['cohort'] == name]
    grouped = defaultdict(list)
    for pair in scoped:
        grouped[pair['device']].append(pair)

    device_detail = []
    deltas = []
    for device in sorted(grouped):
        rows = grouped[device]
        baseline_rate = sum(pair['baseline_flipped'] for pair in rows) / len(rows)
        candidate_rate = sum(pair['candidate_flipped'] for pair in rows) / len(rows)
        delta = candidate_rate - baseline_rate
        deltas.append(delta)
        device_detail.append({
            'device': device,
            'rows': len(rows),
            'cohorts': sorted({pair['cohort'] for pair in rows}),
            'baseline_flip_rate': baseline_rate,
            'candidate_flip_rate': candidate_rate,
            'delta': delta,
        })

    device_count = len(deltas)
    row_count = len(scoped)
    candidate_rate = sum(item['candidate_flip_rate'] for item in device_detail) / device_count if device_count else 0.0
    baseline_rate = sum(item['baseline_flip_rate'] for item in device_detail) / device_count if device_count else 0.0
    delta = sum(deltas) / device_count if device_count else 0.0

    coverage = device_count >= policy['min_devices']
    if device_count >= 2:
        variance = sum((value - delta) ** 2 for value in deltas) / (device_count - 1)
        device_std = math.sqrt(variance)
        standard_error = device_std / math.sqrt(device_count)
        degrees_of_freedom = device_count - 1
        critical = t_quantile(policy['confidence'], degrees_of_freedom)
        lower_bound = delta - critical * standard_error
        upper_bound = delta + critical * standard_error
    else:
        device_std = standard_error = critical = lower_bound = upper_bound = None
        degrees_of_freedom = max(device_count - 1, 0)

    if not coverage:
        verdict, reason = 'insufficient', REASON_COVERAGE
    elif upper_bound is None:
        verdict, reason = 'insufficient', REASON_SINGLE_DEVICE
    elif upper_bound <= policy['margin']:
        verdict, reason = 'pass', REASON_PASS
    elif lower_bound > policy['margin']:
        verdict, reason = 'rejected', REASON_REJECT
    else:
        verdict, reason = 'insufficient', REASON_STRADDLE

    return {
        'scope': 'overall' if name == 'overall' else 'cohort',
        'name': label,
        'verdict': verdict,
        'reason': reason,
        'margin': policy['margin'],
        'confidence': policy['confidence'],
        'min_devices': policy['min_devices'],
        'coverage': coverage,
        'device_count': device_count,
        'count': row_count,
        'row_count': row_count,
        'candidate_flip_rate': candidate_rate,
        'baseline_flip_rate': baseline_rate,
        'delta': delta,
        'device_std': device_std,
        'standard_error': standard_error,
        'degrees_of_freedom': degrees_of_freedom,
        'critical_value': critical,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'paired_counts': {
            'candidate_worse': sum(pair['difference'] == 1 for pair in scoped),
            'candidate_better': sum(pair['difference'] == -1 for pair in scoped),
            'unchanged': sum(pair['difference'] == 0 for pair in scoped),
        },
        'breaches': ['noninferiority_margin'] if verdict == 'rejected' else [],
        'insufficient': verdict == 'insufficient',
        'device_detail': device_detail,
    }


def analyze(candidate, baseline, body):
    """Pure analysis of two frozen studies + NI request body."""
    raw_policy = body.get('noninferiority')
    if not isinstance(raw_policy, dict):
        raw_policy = body.get('ni')
    if not isinstance(raw_policy, dict):
        raise Rejected('成对非劣模式需要 noninferiority 政策对象')
    policy = normalize_policy(raw_policy)
    row_ids = [row['id'] for row in candidate['rows']]
    devices = normalize_devices(body.get('devices'), row_ids)
    pairs = align_pairs(candidate, baseline, devices)

    findings = [scope_analysis('overall', '总体', pairs, policy)]
    for cohort_policy in policy['cohorts']:
        findings.append(scope_analysis(cohort_policy['cohort'], cohort_policy['cohort'],
                                      pairs, cohort_policy))

    if any(finding['verdict'] == 'rejected' for finding in findings):
        status = 'rejected'
    elif any(finding['verdict'] == 'insufficient' for finding in findings):
        status = 'insufficient'
    else:
        status = 'pass'

    return {
        'policy': policy,
        'status': status,
        'findings': findings,
        'devices': findings[0]['device_detail'],
        'pairs': pairs,
        'methodology': METHODOLOGY,
    }


def evaluate(study, study_id, body, objects):
    """Load the in-use study and produce the storable NI qualification."""
    baseline_id = (_pick(body, ('baseline_study', 'inuse_study', 'in_use_study',
                                'reference_study', 'baseline')))
    if not isinstance(baseline_id, str) or not baseline_id:
        raise Rejected('成对非劣模式需要 baseline_study（在用计划对照试验 ID）')
    baseline = objects.get('study', baseline_id)
    result = analyze(study, baseline, body)
    return {
        'mode': MODE,
        'study': study_id,
        'baseline_study': baseline_id,
        'plan': study.get('plan'),
        'baseline_plan': baseline.get('plan'),
        **result,
    }
