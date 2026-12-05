import {diagram, display, item, table} from './tables.js';

const el = id => document.getElementById(id);
const value = id => el(id).value;
const short = id => id ? id.split('-').at(-1).slice(0, 10) : '—';
const json = id => JSON.parse(value(id));
const verdict = {pass:'通过', rejected:'退回', insufficient:'待补证据'};
let preview;

async function api(path, body) {
  const options = body === undefined ? {} : {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body),
  };
  const request = await fetch(`/qf/v1/${path}`, options);
  const result = await request.json();
  if (!request.ok) throw new Error(result.error);
  return result;
}

function message(text, error = false) {
  el('message').textContent = text;
  el('message').dataset.error = error;
}

let busy = false;
async function work(action, label) {
  if (busy) return;
  busy = true;
  document.querySelectorAll('main button, #demo').forEach(button => {button.disabled = true;});
  try {
    await action();
    if (label) message(label);
  } catch (error) {
    message(error.message, true);
  } finally {
    busy = false;
    document.querySelectorAll('main button, #demo').forEach(button => {button.disabled = false;});
  }
}

function on(id, action, label) {
  el(id).addEventListener('click', () => work(action, label));
}

function onTarget(id, action) {
  el(id).addEventListener('click', () => work(action));
}

const targetVerdict = {pass:'通过', rejected:'退回', insufficient:'待补证据'};
let targetStudy = null;

function select(id, records, label, picked) {
  const field = el(id);
  const previous = picked ?? field.value;
  field.replaceChildren(item('option', '请选择'));
  field.firstChild.value = '';
  for (const record of records) {
    const option = item('option', label(record));
    option.value = record.id;
    field.append(option);
  }
  if ([...field.options].some(option => option.value === previous)) field.value = previous;
}

async function refresh(pick = {}) {
  const [graphs, corpora, fits, plans, studies, qualifications, berths,
         targetSpecs, targetReleases, targetQuals] = await Promise.all(
    ['graph','corpus','fit','plan','study','qualification','berths',
     'targets','target_release','target_qualification'].map(path => api(path)),
  );
  select('graph', graphs, row => row.title, pick.graph);
  select('fit-corpus', corpora.filter(row => row.role === 'fit'), row => row.title, pick.fitCorpus);
  select('holdout', corpora.filter(row => row.role === 'holdout'), row => row.title, pick.holdout);
  select('fit-record', fits.filter(row => row.graph === value('graph')),
         row => `P${row.percentile} · ${short(row.id)}`, pick.fit);
  select('plan', plans, row => `${graphs.find(g => g.id === row.graph)?.title ?? short(row.graph)} · ${short(row.id)}`, pick.plan);
  select('study-record', studies, row => `${row.overall.count} 行 · ${short(row.id)}`, pick.study);
  select('qualification', qualifications, row => `${verdict[row.status]} · ${short(row.id)}`, pick.qualify);
  el('known-berths').replaceChildren(...berths.map(record => item('option', record.name)));
  select('target-id', targetSpecs, row => `${row.name} · ${row.weight_scale === 'per_layer' ? '整层尺度' : '逐通道尺度'}`,
         pick.target || 'jingdu-a');
  select('target-plan', plans, row => `${graphs.find(g => g.id === row.graph)?.title ?? short(row.graph)} · ${short(row.id)}`,
         pick.targetPlan ?? pick.plan);
  select('target-holdout', corpora.filter(row => row.role === 'holdout'), row => row.title,
         pick.targetHoldout ?? pick.holdout);
  select('target-release', targetReleases, row => `${row.target} · ${short(row.id)}`, pick.targetRelease);
  select('target-qualification', targetQuals,
         row => `${targetVerdict[row.status] ?? row.status} · ${row.target} · ${short(row.id)}`, pick.targetQual);
  table(el('target-contracts'),
        ['目标', 'Dense 权重尺度', '偏置存储', '累加', '每次重舍入半步', 'Add 汇合'],
        targetSpecs.map(s => [
          s.name,
          s.weight_scale === 'per_output_channel' ? '逐输出通道' : '整层一个',
          s.bias_storage === 'signed_int16' ? '有符号 INT16' : '累加单位 INT32 偏移',
          `INT${s.accumulator_bits}`,
          s.requant_rounding === 'half_to_even' ? '取偶数' : '远离零',
          s.add_rule === 'split_round_then_add_clip' ? '两侧先各自舍入到输出尺度，再相加裁剪' : '对齐求和后统一舍入一次',
        ]));
  await Promise.all([showGraph(), showFit(), showStudy(), showQualification()]);
}

async function showGraph() {
  const selected = value('graph');
  const graph = selected ? await api(`graph/${selected}`) : preview.graph;
  el('graph-title').textContent = graph.title;
  diagram(el('topology'), graph);
  el('plan-state').textContent = selected ? `图 ${short(selected)}` : '示例预览';
}

async function showFit() {
  const selected = value('fit-record');
  let rows = [];
  if (selected) {
    const fit = await api(`fit/${selected}`);
    rows = Object.entries(fit.ranges).map(([name, data]) => [name, data.observations, data.range, data.max, data.scale]);
  }
  table(el('ranges'), ['张量','观测值','拟合范围','峰值','尺度'], rows, '拟合后可查看各张量的样本量、范围和量化尺度。');
}

async function showStudy() {
  const selected = value('study-record');
  const study = selected ? await api(`study/${selected}`) : null;
  el('study-state').textContent = study ? short(selected) : '等待对照';
  const stats = study ? [['留出行',study.overall.count],['类别翻转',study.overall.flips],['最大绝对误差',study.overall.max_abs]] : [];
  el('metrics').replaceChildren(...stats.map(([label, reading]) => {
    const box = item('div', '', 'metric');
    box.append(item('span', label), item('strong', display(reading)));
    return box;
  }));
  const cohorts = Object.entries(study?.cohorts ?? {}).map(([name, m]) => [name, m.count, m.flips, m.max_abs, m.clipped_values]);
  table(el('cohorts'), ['群体','行数','翻转','最大误差','裁剪值'], cohorts);
  const rows = (study?.rows ?? []).map(row => {
    const button = item('button', row.id, 'neutral');
    button.addEventListener('click', () => {
      el('row').value = row.id;
      work(showProbe, `已展开 ${row.id}`);
    });
    return [button, row.cohort, row.float_class, row.int8_class, row.max_abs];
  });
  table(el('rows'), ['样本','群体','浮点类别','INT8 类别','最大误差'], rows);
  select('row', study?.rows ?? [], row => row.id);
  table(el('probe-detail'), [], [], '选择试验中的一条样本，查看量化前后的张量。');
}

async function showProbe() {
  if (!value('study-record') || !value('row')) throw new Error('请先选择试验和一条探针样本');
  const probe = await api(`study/${value('study-record')}/probe/${encodeURIComponent(value('row'))}`);
  table(el('probe-detail'), ['张量','浮点','INT8 整数','解量化','尺度','裁剪'],
    probe.tensors.map(t => [t.key,t.float,t.integers,t.values,t.scale,t.clipped]));
}

async function showQualification() {
  const selected = value('qualification');
  const record = selected ? await api(`qualification/${selected}`) : null;
  table(el('qdetail'), ['范围','证据行数','结论','超限项'], (record?.findings ?? []).map(row => [
    row.scope === 'overall' ? '总体' : row.name, row.count,
    row.breaches.length ? '超限' : row.insufficient ? '待补' : '通过', row.breaches.join('、') || '—',
  ]), '先在留出试验中签发验收结论。');
}

async function history() {
  const rows = await api(`berths/${encodeURIComponent(value('berth'))}`);
  const current = rows[0]?.revision ?? 0;
  el('revision').value = current;
  el('channel-state').textContent = current ? `当前 v${current}` : '未启用';
  select('prior', rows.slice(1).map(row => ({id:row.revision, ...row})), row => `v${row.revision}`);
  table(el('versions'), ['通道','版本','资格','恢复自'], rows.map(row => [row.name, row.revision, short(row.qualification), row.restored_from]));
  table(el('result'), [], [], '运行试跑后显示类别、输出数值与固定版本。');
}

function berthRequest() {
  return {name:value('berth'), expected_revision:Number(value('revision'))};
}

function showTab(id) {
  for (const tab of document.querySelectorAll('.tabs button')) {
    const section = tab.getAttribute('aria-controls');
    tab.setAttribute('aria-pressed', section === id);
    el(section).hidden = section !== id;
  }
}

for (const button of document.querySelectorAll('.tabs button')) {
  button.addEventListener('click', () => showTab(button.getAttribute('aria-controls')));
}

el('graph').addEventListener('change', () => work(refresh));
el('fit-record').addEventListener('change', () => work(showFit));
el('study-record').addEventListener('change', () => work(showStudy));
el('qualification').addEventListener('change', () => work(showQualification));
el('berth').addEventListener('change', () => work(history));

on('register', async () => {
  const kind = value('upload-kind');
  const result = await api(kind, json('upload'));
  const field = kind === 'graph' ? 'graph' : result.role === 'fit' ? 'fitCorpus' : 'holdout';
  await refresh({[field]:result.id});
}, '对象已登记');
on('fit', async () => {
  const result = await api('fit', {graph:value('graph'), corpus:value('fit-corpus'), percentile:Number(value('percentile'))});
  await refresh({fit:result.id});
}, '激活尺度已拟合');
on('compile', async () => {
  const result = await api('plan', {graph:value('graph'), fit:value('fit-record')});
  await refresh({plan:result.id});
}, 'INT8 计划已编译');
on('study', async () => {
  const result = await api('study', {plan:value('plan'), holdout:value('holdout')});
  await refresh({study:result.id});
}, '留出对照已保存');
on('probe', showProbe, '已展开逐张量证据');
on('qualify', async () => {
  const result = await api('qualify', {...json('policy'), study:value('study-record')});
  await refresh({qualify:result.id});
  message(`资格已封存 · ${verdict[result.status]}`);
});
on('lookup', history, '已读取通道');
on('activate', async () => {
  await api('activate', {...berthRequest(), qualification:value('qualification')});
  await history();
}, '资格已激活');
on('restore', async () => {
  await api('restore', {...berthRequest(), restore_revision:Number(value('prior'))});
  await history();
}, '已追加恢复版本');
on('score', async () => {
  const reply = await api('score', {name:value('berth'), features:json('features')});
  table(el('result'), ['版本','计划','类别','logits','输出裁剪'], [[reply.revision, short(reply.plan), reply.class, reply.logits, reply.clipped]]);
}, '推理已完成');

on('demo', async () => {
  const graph = await api('graph', preview.graph);
  const fitCorpus = await api('corpus', preview.fit);
  const holdout = await api('corpus', preview.holdout);
  const fit = await api('fit', {graph:graph.id, corpus:fitCorpus.id});
  const plan = await api('plan', {graph:graph.id, fit:fit.id});
  const study = await api('study', {plan:plan.id, holdout:holdout.id});
  const qualify = await api('qualify', {study:study.id, ...preview.policy});
  await refresh({graph:graph.id, fitCorpus:fitCorpus.id, holdout:holdout.id, fit:fit.id, plan:plan.id, study:study.id, qualify:qualify.id});
  showTab('compare');
  message(`演练已生成 ${study.overall.count} 行对照 · 资格${verdict[qualify.status]}`);
});

work(async () => {
  preview = await api('demo');
  el('policy').value = JSON.stringify(preview.policy, null, 2);
  el('features').value = JSON.stringify(preview.features);
  el('target-policy').value = JSON.stringify({
    overall: {max_abs: 0.8, flip_fraction: 0.25, min_rows: 8},
    cohorts: [{cohort: 'edge', max_abs: 0.8, flip_fraction: 0.5, min_rows: 3}],
  }, null, 2);
  await refresh();
  await history();
  await showTargetVerify();
});

// ---- 双目标适配 / 资格核验 / 通道核对 -------------------------------------

function renderTargetReport(reply) {
  if (reply.outcome === 'blocked') {
    el('target-state').textContent = '约束阻挡';
    table(el('target-report'), ['阻挡代码', '算子', '通道', '说明', '定位细节'],
      reply.blockers.map(b => [b.code, b.node, b.channel ?? '—', b.message, JSON.stringify(b.details)]));
    message(`目标 ${reply.target} 适配被算子约束挡住：${reply.blockers[0]?.code ?? '未知约束'}`, true);
    return false;
  }
  const r = reply.release;
  el('target-state').textContent = `发布件 ${short(r.id)}`;
  table(el('target-report'), ['项', '内容'], [
    ['目标', `${r.target} · ${r.target_name}`],
    ['发布身份', r.id],
    ['ABI / 执行器', `${r.abi} · ${r.executor}`],
    ['指令数', r.instructions.length],
    ['尺度策略', reply.report.scale_policy],
    ['INT32 核验', reply.report.checks.map(c => `${c.name.replace(/^.*:/, '')}：上界 ${c.bound} / ${c.limit} ${c.ok ? '通过' : '溢出'}`).join('；')],
    ['警告', reply.report.warnings.length ? reply.report.warnings.map(w => w.message).join('；') : '无'],
    ['确定性发布文件', reply.release_file],
  ]);
  message(`发布件已生成：${r.id}`);
  return true;
}

onTarget('target-adapt-btn', async () => {
  const target = value('target-id');
  const planId = value('target-plan');
  if (!planId) throw new Error('请先在「图与编译」中编译计划，或先运行合成演练');
  let options = {};
  try {
    options = JSON.parse(value('target-options') || '{}');
  } catch {
    throw new Error('B 尺度选项 JSON 不合法');
  }
  const reply = await api('target-adapt', {plan: planId, target, options});
  if (renderTargetReport(reply)) {
    targetStudy = null;
    await refresh({targetRelease: reply.release.id, target: target});
  }
});

onTarget('target-study-btn', async () => {
  const releaseId = value('target-release');
  const holdoutId = value('target-holdout');
  if (!releaseId) throw new Error('请先适配并选择目标发布件');
  if (!holdoutId) throw new Error('请选择固定留出集');
  const study = await api('target-study', {release: releaseId, holdout: holdoutId});
  targetStudy = study;
  el('target-state').textContent = `对照 ${study.overall.count} 行 · ${short(study.id)}`;
  const box = el('target-study');
  box.replaceChildren();
  const cohortArea = item('div');
  cohortArea.style.marginBottom = '12px';
  table(cohortArea, ['群体', '行数', '翻转', '最大误差', '裁剪值'],
    Object.entries(study.cohorts).map(([name, m]) => [name, m.count, m.flips, display(m.max_abs), m.clipped_values]));
  const rowArea = item('div');
  const rowCells = study.rows.map(row => {
    const button = item('button', '探针', 'neutral');
    button.addEventListener('click', () => work(() => showTargetProbe(study.id, row.id), `已展开 ${row.id} 的目标张量`));
    return [button, row.id, row.cohort, row.float_class, row.int8_class, display(row.max_abs), row.flipped ? '是' : '否'];
  });
  table(rowArea, ['探针', '样本', '群体', '浮点类别', '目标类别', '最大误差', '翻转'], rowCells);
  box.append(cohortArea, rowArea);
  message(`目标执行器完成 ${study.overall.count} 行留出对照，翻转 ${study.overall.flips}`);
});

async function showTargetProbe(studyId, rowId) {
  const probe = await api(`target-study/${studyId}/probe/${encodeURIComponent(rowId)}`);
  table(el('target-probe-detail'), ['张量', '浮点', 'INT 整数', '解量化', '尺度', '裁剪'],
    probe.tensors.map(t => [t.key, t.float, t.integers, t.values, t.scale, t.clipped]));
}

onTarget('target-qualify-btn', async () => {
  if (!targetStudy) throw new Error('请先执行「目标执行器留出对照」');
  let policy;
  try {
    policy = JSON.parse(value('target-policy'));
  } catch {
    throw new Error('验收门槛 JSON 不合法');
  }
  const verdict = await api('target-qualify', {study: targetStudy.id, ...policy});
  table(el('target-qual-detail'), ['范围', '证据行数', '结论', '超限项'], verdict.findings.map(f => [
    f.scope === 'overall' ? '总体' : f.name, f.count,
    f.breaches.length ? '超限' : f.insufficient ? '待补' : '通过', f.breaches.join('、') || '—',
  ]));
  await refresh({targetQual: verdict.id});
  message(`目标资格已封存 · ${targetVerdict[verdict.status]}`);
});

onTarget('target-activate-btn', async () => {
  const qualificationId = value('target-qualification');
  if (!qualificationId) throw new Error('请先签发并选择一份目标资格');
  const reply = await api('target-activate', {
    name: value('target-berth'), expected_revision: Number(value('target-revision')),
    qualification: qualificationId,
  });
  el('target-revision').value = reply.revision;
  message(`目标通道已激活 v${reply.revision} · ${reply.target} · ${short(reply.release)}`);
  await showTargetVerify();
});

async function showTargetVerify() {
  const name = value('target-berth');
  if (!name) return;
  try {
    const v = await api(`target-verification/${encodeURIComponent(name)}`);
    table(el('target-verify'), ['核对项', '值'], [
      ['通道 / 版本', `${v.name} · v${v.revision}`],
      ['正在使用的目标', `${v.target}（${v.target_name}）`],
      ['发布件身份', v.release_id],
      ['身份重算一致', v.identity_ok ? '一致 ✓' : '不一致 ✗'],
      ['绑定资格', `${v.qualification} · ${targetVerdict[v.qualification_status] ?? v.qualification_status}`],
      ['舍入 / Add 规则', `${v.rounding} / ${v.add_rule}`],
      ['谱系（图→尺度→计划）', `${v.lineage.graph} → ${v.lineage.fit} → ${v.lineage.plan}`],
    ]);
  } catch (error) {
    table(el('target-verify'), ['核对项', '值'], [['通道状态', error.message]]);
  }
}

el('target-verify-btn').addEventListener('click', () => work(showTargetVerify, '已核验通道正在使用的目标与发布件'));

onTarget('target-score-btn', async () => {
  let features;
  try {
    features = JSON.parse(value('target-features'));
  } catch {
    throw new Error('试跑向量 JSON 不合法');
  }
  const reply = await api('target-score', {name: value('target-berth'), features});
  table(el('target-result'), ['通道版本', '目标', '发布件', '类别', 'logits', '输出裁剪'], [
    [`${reply.name} v${reply.revision}`, reply.target, short(reply.release.id), reply.class,
     reply.logits, reply.clipped],
  ]);
  el('target-state').textContent = `推理完成 · ${reply.target} · ${short(reply.release.id)}`;
  message(`目标通道推理：${reply.class}（${reply.target} / ${short(reply.release.id)}）`);
});
