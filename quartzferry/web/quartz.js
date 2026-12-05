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
  const junctions = graph.nodes.filter(node => node.op === 'add');
  const field = el('cut-junction');
  const previous = field.value;
  field.replaceChildren(...junctions.map(node => {
    const option = item('option', node.key);
    option.value = node.key;
    return option;
  }));
  if (junctions.some(node => node.key === previous)) field.value = previous;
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
  table(el('intervention-detail'), [], [], '选择样本与切入点后，对比原计划、单侧替换和两侧替换。');
}

async function showProbe() {
  if (!value('study-record') || !value('row')) throw new Error('请先选择试验和一条探针样本');
  const probe = await api(`study/${value('study-record')}/probe/${encodeURIComponent(value('row'))}`);
  table(el('probe-detail'), ['张量','浮点','INT8 整数','解量化','尺度','裁剪'],
    probe.tensors.map(t => [t.key,t.float,t.integers,t.values,t.scale,t.clipped]));
}

function cuts() {
  let parsed;
  try {
    parsed = JSON.parse(value('cut-list'));
  } catch (error) {
    throw new Error('切入点不是合法 JSON');
  }
  if (!Array.isArray(parsed)) throw new Error('切入点须为数组');
  return parsed;
}

function addCut() {
  const cut = {junction:value('cut-junction'), left:value('cut-left'), right:value('cut-right')};
  if (!cut.junction || !cut.left || !cut.right) throw new Error('请填写汇合点及两侧上游张量');
  const list = cuts();
  if (list.length >= 16) throw new Error('一次探查最多提交 16 对切入点');
  list.push(cut);
  el('cut-list').value = JSON.stringify(list);
  el('cut-hint').textContent = `已排队 ${list.length} 对切入点`;
}

const routeNames = {original:'原计划', left:'仅左', right:'仅右', joint:'联合'};

async function showIntervention() {
  if (!value('study-record') || !value('row')) throw new Error('请先选择试验和一条探针样本');
  const list = cuts();
  if (!list.length) throw new Error('请先加入至少一对切入点');
  const report = await api('intervene', {study:value('study-record'), row:value('row'), cuts:list});
  el('cut-hint').textContent = `${report.sample.flipped ? '翻转样本' : '未翻转样本'} · 参考 ${report.sample.reference_class} · 原计划 ${report.sample.original_class}`;
  const summary = report.cuts.map(cut => [cut.junction, `${cut.left} / ${cut.right}`,
    cut.classification.reference, cut.classification.original, cut.classification.left,
    cut.classification.right, cut.classification.joint, cut.classification.label]);
  table(el('intervention-detail'),
    ['汇合点','上游','参考','原计划','仅左','仅右','联合','结论'], summary);
  const extras = [];
  for (const cut of report.cuts) {
    const ranking = cut.probe_errors.probe_ranking_misleads
      ? '只看探针排行榜会选错支路'
      : cut.probe_errors.recovering_sides.length ? '探针排行榜方向与恢复侧一致' : '单侧都不能恢复，探针排行榜不足以定论';
    extras.push(`探针最大误差：左 ${display(cut.probe_errors.left)}，右 ${display(cut.probe_errors.right)}，更大侧为 ${cut.probe_errors.larger_side}（${ranking}）；单侧效应相加得 ${cut.effects.additive_class}${cut.effects.additive_matches_joint ? '（与联合一致）' : '（与联合不一致，不能相加）'}`);
  }
  const hint = item('p', '', 'empty');
  hint.textContent = extras.join(' ｜ ');
  el('intervention-detail').append(hint);
  const detail = item('details', '', '');
  detail.append(item('summary', '各路 logits 与汇合增量'));
  const routesArea = item('div', '', 'table-area');
  table(routesArea, ['汇合点','路线','类别','logits 增量','汇合增量'],
    report.cuts.flatMap(cut => ['original','left','right','joint'].map(route => [
      cut.junction, routeNames[route], cut.routes[route].class,
      route === 'original' ? '—' : display(cut.effects[route]),
      route === 'original' ? '—' : display(cut.effects.junction[route]),
    ]).concat([['additive','单侧相加',cut.effects.additive_class,display(cut.effects.additive),'—']])));
  detail.append(routesArea);
  detail.append(item('summary', '干预波及与复用'));
  const reuseArea = item('div', '', 'table-area');
  table(reuseArea, ['汇合点','侧','替换','额外消费者','下游变化','复用前缀','重算'],
    report.cuts.flatMap(cut => ['left','right','joint'].map(side => {
      const entry = cut.accounting[side];
      const replaced = Array.isArray(entry.replaced) ? entry.replaced.join('、') : entry.replaced;
      return [cut.junction, routeNames[side], replaced, entry.other_consumers.join('、') || '—',
        entry.downstream_changed.join('、') || '—', entry.reused.join('、') || '—',
        entry.recomputed.join('、') || '—'];
    })));
  detail.append(reuseArea);
  el('intervention-detail').append(detail);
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
on('add-cut', async () => { addCut(); }, '切入点已加入队列');
on('intervene', showIntervention, '干预对照已完成');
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

on('demo-branch', async () => {
  const fixture = await api('demo/branch');
  const graph = await api('graph', fixture.graph);
  const fitCorpus = await api('corpus', fixture.fit);
  const holdout = await api('corpus', fixture.holdout);
  const fit = await api('fit', {graph:graph.id, corpus:fitCorpus.id});
  const plan = await api('plan', {graph:graph.id, fit:fit.id});
  const study = await api('study', {plan:plan.id, holdout:holdout.id});
  await refresh({graph:graph.id, fitCorpus:fitCorpus.id, holdout:holdout.id, fit:fit.id, plan:plan.id, study:study.id});
  el('cut-junction').value = fixture.cut.junction;
  el('cut-left').value = fixture.cut.left;
  el('cut-right').value = fixture.cut.right;
  el('cut-list').value = JSON.stringify([fixture.cut]);
  el('row').value = fixture.witness.right_only;
  showTab('compare');
  message(`支路演练已生成 ${study.overall.count} 行；已预填 join 切入点，可运行干预对照`);
});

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
  await refresh();
  await history();
});