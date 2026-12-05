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

// ---- Calibration row selection (tail-coverage constrained pick) ----------
async function loadSelectDemo() {
  const request = await api('select-demo');
  el('select-request').value = JSON.stringify(request, null, 2);
  el('select-state').textContent = '构造样例已载入';
}

function renderSelection(result) {
  const state = el('select-state');
  if (result.feasible) {
    state.textContent = `已选 ${result.selected_ids.length} 行 · 预算上限 ${result.max_rows}`;
    state.className = 'badge ok';
    table(el('select-summary'), ['状态','最少行数','预算上限','预算余量','字典序稳定集合'],
      [[result.status, result.minimum_rows, result.max_rows, result.budget_slack,
        result.selected_ids.join('，')]], '暂无结果');
  } else {
    state.textContent = result.conflict_stage === 'budget' ? '预算冲突' : '覆盖冲突';
    state.className = 'badge bad';
    const first = result.conflicts?.[0] || {};
    table(el('select-summary'), ['冲突阶段','类型','说明'],
      [[result.conflict_stage || 'conflict', first.kind || '—', first.message || '']], '暂无结果');
  }
  const witnessItems = new Map((result.witness?.requirements ?? []).map(row => [row.id, row]));
  table(el('select-items'),
    ['要求', '群体', '中间张量', '尾部', '深度', '窗口行数', '至少命中', '命中数', '命中行', '满足'],
    (result.requirements || []).map(r => {
      const witness = witnessItems.get(r.id);
      const hits = r.hit_ids ?? witness?.hit_ids ?? [];
      const hitCount = r.hit_count ?? witness?.hit_count ?? 0;
      const satisfied = r.satisfied !== undefined
        ? (r.satisfied ? '是' : '否')
        : (witness?.satisfied ? '见证集满足' : '—');
      return [r.id, r.cohort, r.tensor, r.sign === 'positive' ? '正尾' : '负尾',
        r.depth, r.window_size, r.min_hits, hitCount, hits.join('，'), satisfied];
    }), '没有覆盖要求');
  const rankRows = [];
  for (const requirement of result.requirements || []) {
    for (const entry of requirement.ranking || []) {
      rankRows.push([requirement.id, entry.id, entry.rank, entry.position,
        Number(entry.metric.toPrecision(8)), entry.in_window ? '纳入窗口' : '']);
    }
  }
  table(el('select-ranking'), ['要求', '行 ID', '排名', '稳定位次', '尾部分数', '窗口'],
    rankRows, '执行挑选后显示同群排名与边界同值纳入情况');
  const conflictRows = (result.conflicts || []).map(conflict => [
    conflict.kind, conflict.message,
    conflict.deficit ?? '', conflict.minimum_rows_required ?? conflict.min_hits ?? '']);
  table(el('select-conflicts'), ['冲突类型', '可复核说明', '缺口', '关键数值'],
    conflictRows, result.feasible ? '无冲突：全部尾部覆盖、群体下限与预算均满足' : '');
}

on('select-load-demo', async () => {
  await loadSelectDemo();
}, '构造样例已载入：ember/tide 两群体在 6 行预算下竞争');

on('select-run', async () => {
  const result = await api('select', json('select-request'));
  renderSelection(result);
  showTab('selection');
  message(result.feasible
    ? `挑选完成：字典序稳定最少集合 ${result.selected_ids.length} 行`
    : '挑选不可行：请查看冲突报告（预算或覆盖）', !result.feasible);
});

on('select-fit', async () => {
  const request = json('select-request');
  const graphId = request.graph && typeof request.graph === 'object'
    ? (await api('graph', request.graph)).id : request.graph;
  const result = await api('select', {...request, graph: graphId, register_corpus: true});
  renderSelection(result);
  if (!result.feasible) {
    throw new Error(`挑选未满足约束，不能交接拟合：${result.conflicts?.[0]?.message ?? '冲突'}`);
  }
  const fitted = await api('fit', {graph: graphId, corpus: result.corpus_id, percentile: 100});
  await refresh({graph: graphId, fitCorpus: result.corpus_id, fit: fitted.id});
  showTab('selection');
  message(`选中语料 ${result.selected_ids.length} 行已登记并拟合 P100；vein 范围=${fitted.ranges.vein.range}`);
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
  try {
    const selectDemo = await api('select-demo');
    el('select-request').value = JSON.stringify(selectDemo, null, 2);
  } catch (error) {
    el('select-request').placeholder = '可点击「载入构造样例」或粘贴挑选请求 JSON';
  }
  await refresh();
  await history();
});
