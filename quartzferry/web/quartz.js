import {diagram, display, item, table} from './tables.js';

const el = id => document.getElementById(id);
const value = id => el(id).value;
const short = id => id ? id.split('-').at(-1).slice(0, 10) : '—';
const json = id => JSON.parse(value(id));
const verdict = {pass:'通过', rejected:'退回', insufficient:'待补证据'};
const niVerdict = {pass:'通过', rejected:'退回', insufficient:'待补'};
const niReason = {
  upper_bound_within_margin: '上界 ≤ 非劣界',
  lower_bound_above_margin: '下界 > 非劣界',
  device_coverage_below_floor: '独立设备数不足',
  interval_straddles_margin: '区间跨界，待补设备',
  interval_needs_at_least_two_devices: '仅一台设备，无法估方差',
};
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
  const [graphs, corpora, fits, plans, studies, qualifications, berths] = await Promise.all(
    ['graph','corpus','fit','plan','study','qualification','berths'].map(path => api(path)),
  );
  select('graph', graphs, row => row.title, pick.graph);
  select('fit-corpus', corpora.filter(row => row.role === 'fit'), row => row.title, pick.fitCorpus);
  select('holdout', corpora.filter(row => row.role === 'holdout'), row => row.title, pick.holdout);
  select('fit-record', fits.filter(row => row.graph === value('graph')),
         row => `P${row.percentile} · ${short(row.id)}`, pick.fit);
  select('plan', plans, row => `${graphs.find(g => g.id === row.graph)?.title ?? short(row.graph)} · ${short(row.id)}`, pick.plan);
  select('study-record', studies, row => `${row.overall.count} 行 · ${short(row.id)}`, pick.study);
  select('ni-baseline-study', studies, row => `${row.overall.count} 行 · ${short(row.id)}`, pick.niBaseline);
  select('qualification', qualifications, row => `${verdict[row.status]} · ${short(row.id)}`, pick.qualify);
  el('known-berths').replaceChildren(...berths.map(record => item('option', record.name)));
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

function verdictTag(state) {
  return item('span', niVerdict[state] ?? state, `verdict-${state}`);
}

function renderNiQualification(record) {
  el('ni-extra').hidden = false;
  table(el('qdetail'),
    ['范围', '结论', '设备 D', '行 N', '翻转率 在用→候选', '设备等权 Δ', 'SE',
     '单侧下界 L', '单侧上界 U', '非劣界', '置信', '判定口径'],
    record.findings.map(finding => [
      finding.scope === 'overall' ? '总体' : finding.name,
      verdictTag(finding.verdict),
      finding.device_count, finding.row_count,
      `${display(finding.baseline_flip_rate)} → ${display(finding.candidate_flip_rate)}`,
      display(finding.delta), display(finding.standard_error),
      display(finding.lower_bound), display(finding.upper_bound),
      display(finding.margin), display(finding.confidence),
      niReason[finding.reason] ?? finding.reason,
    ]), '成对非劣范围证据。');
  table(el('ni-device-table'),
    ['设备 ID', '上报行数', '涉及群体', '在用翻转率', '候选翻转率', '设备增量 δ'],
    record.devices.map(device => [
      device.device, device.rows, device.cohorts.join('、'),
      display(device.baseline_flip_rate), display(device.candidate_flip_rate),
      item('span', display(device.delta),
           device.delta > 0 ? 'ni-delta-pos' : device.delta < 0 ? 'ni-delta-neg' : '')]),
    '每台设备先对自身全部行取均值，设备之间等权。');
  table(el('ni-pairs'),
    ['留出行', '设备', '群体', '共同浮点类', '在用类别', '候选类别', '在用翻转', '候选翻转', '配对差 d'],
    record.pairs.map(pair => [
      pair.id, pair.device, pair.cohort, pair.float_class, pair.baseline_class,
      pair.candidate_class, pair.baseline_flipped ? '翻转' : '一致',
      pair.candidate_flipped ? '翻转' : '一致',
      item('span', String(pair.difference),
           pair.difference > 0 ? 'ni-delta-pos' : pair.difference < 0 ? 'ni-delta-neg' : '')]),
    '两计划在同一留出行上的类别对照，翻转以共同浮点类别为准。');
  const methodology = record.methodology ?? {};
  const note = el('ni-method');
  note.replaceChildren();
  const paragraph = (title, text) => {
    const node = item('p');
    node.append(item('strong', `${title}：`), document.createTextNode(text ?? ''));
    note.append(node);
  };
  paragraph('估计量', methodology.estimand);
  paragraph('独立单位', methodology.independent_unit);
  paragraph('区间口径', methodology.interval);
  const assumptions = item('ul');
  for (const text of methodology.assumptions ?? []) assumptions.append(item('li', text));
  note.append(assumptions);
  paragraph('判定规则', methodology.decision_rule);
  paragraph('重复行权重', methodology.replication);
}

function clearNiEvidence() {
  el('ni-extra').hidden = true;
  for (const id of ['ni-device-table', 'ni-pairs', 'ni-method']) el(id).replaceChildren();
}

async function showQualification() {
  const selected = value('qualification');
  const record = selected ? await api(`qualification/${selected}`) : null;
  if (record?.mode === 'paired_noninferior') {
    renderNiQualification(record);
    return;
  }
  clearNiEvidence();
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
on('ni-fill-devices', async () => {
  const studyId = value('study-record');
  if (!studyId) throw new Error('请先选择候选计划试验');
  const study = await api(`study/${studyId}`);
  const devices = {};
  study.rows.forEach((row, index) => {
    devices[row.id] = `device-${String((index % 6) + 1).padStart(2, '0')}`;
  });
  el('ni-devices').value = JSON.stringify(devices, null, 2);
  message(`已按 ${study.rows.length} 行生成 6 台示例设备映射，请按真实设备 ID 修改`);
});
on('ni-qualify', async () => {
  const study = value('study-record');
  const baseline = value('ni-baseline-study');
  if (!study) throw new Error('请先选择候选计划试验');
  if (!baseline) throw new Error('请选择在用计划试验（同一批留出行的另一份对照）');
  let devices;
  let noninferiority;
  try {
    devices = JSON.parse(value('ni-devices'));
  } catch {
    throw new Error('设备映射不是合法 JSON');
  }
  try {
    noninferiority = JSON.parse(value('ni-policy'));
  } catch {
    throw new Error('非劣政策不是合法 JSON');
  }
  const result = await api('qualify', {study, baseline_study: baseline, devices, noninferiority});
  await refresh({qualify: result.id});
  message(`成对非劣资格已封存 · ${niVerdict[result.status]}（${result.findings.length} 个范围）`);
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
  el('ni-policy').value = JSON.stringify({
    margin: 0.1, confidence: 0.95, min_devices: 6,
    cohorts: [{cohort: 'edge', margin: 0.2, confidence: 0.95, min_devices: 3}],
  }, null, 2);
  el('features').value = JSON.stringify(preview.features);
  await refresh();
  await history();
});
