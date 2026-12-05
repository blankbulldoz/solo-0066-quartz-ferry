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
  const [graphs, corpora, fits, plans, studies, qualifications, berths, mixedPlans] = await Promise.all(
    ['graph','corpus','fit','plan','study','qualification','berths','mixed_plan'].map(path => api(path)),
  );
  select('graph', graphs, row => row.title, pick.graph);
  select('fit-corpus', corpora.filter(row => row.role === 'fit'), row => row.title, pick.fitCorpus);
  select('holdout', corpora.filter(row => row.role === 'holdout'), row => row.title, pick.holdout);
  select('fit-record', fits.filter(row => row.graph === value('graph')),
         row => `P${row.percentile} · ${short(row.id)}`, pick.fit);
  select('plan', plans, row => `${graphs.find(g => g.id === row.graph)?.title ?? short(row.graph)} · ${short(row.id)}`, pick.plan);
  select('study-record', studies, row => `${row.overall.count} 行 · ${short(row.id)}`, pick.study);
  select('qualification', qualifications, row => `${verdict[row.status]} · ${short(row.id)}`, pick.qualify);
  select('mix-graph', graphs, row => row.title, pick.mixGraph);
  select('mix-fit', fits.filter(row => row.graph === value('mix-graph')),
         row => `P${row.percentile} · ${short(row.id)}`, pick.mixFit);
  select('mix-holdout', corpora.filter(row => row.role === 'holdout'), row => row.title, pick.mixHoldout);
  select('mix-plan', mixedPlans, row => `${short(row.id)} · ${row.selection.status} · ${row.byte_budget}B`, pick.mixPlan);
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

const mixStatusText = {selected:'已选出（穷尽最优）', truncated:'已选出（截断，未证明最优）',
  infeasible:'已证实预算内无解', unfinished:'搜索未结束'};

async function showMixPlan() {
  const selected = value('mix-plan');
  if (!selected) return;
  const plan = await api(`mixed_plan/${selected}`);
  table(el('mix-assignment'), ['算子', '表示', '拓扑序'],
    plan.precision_sequence.map((rep, i) => [i + 1, rep.toUpperCase(), rep]));
  const bill = plan.bill;
  table(el('mix-bill'), ['项目', '表示', '元素', '字节', '复用消费者'], [
    ...bill.native.map(t => [`张量 ${t.key}`, t.representation.toUpperCase(), t.elements, t.bytes, '—']),
    ...bill.conversions.map(c => [`转换 ${c.key}`, `${c.from}→${c.to}`, c.elements, c.bytes,
      c.consumers.length > 1 ? `${c.consumers.join('、')}（复用）` : c.consumers.join('、')]),
    ['原生张量合计', '—', '—', bill.tensor_bytes, '—'],
    ['转换产物合计', '—', '—', bill.conversion_bytes, `复用 ${bill.reused_conversions} 个`],
    ['总字节 / 预算', '—', '—', `${bill.total_bytes} / ${plan.byte_budget}`,
      bill.total_bytes <= plan.byte_budget ? '预算内' : '超预算'],
  ]);
}

async function mixSearch() {
  if (!value('mix-graph') || !value('mix-fit') || !value('mix-holdout')) {
    throw new Error('请先选择模型图、尺度表和留出样本');
  }
  const optionalText = value('mix-optional').trim();
  const body = {graph: value('mix-graph'), fit: value('mix-fit'), holdout: value('mix-holdout'),
    byte_budget: Number(value('mix-budget')), cap: Number(value('mix-cap')),
    ...json('mix-policy')};
  if (optionalText) body.optional = JSON.parse(optionalText);
  const result = await api('mixplan', body);
  el('mix-state').textContent = mixStatusText[result.status] ?? result.status;
  el('mix-metrics').replaceChildren();
  if (result.status === 'infeasible' || result.status === 'unfinished') {
    const boxes = [['搜索状态', mixStatusText[result.status]], ['检查候选', `${result.examined} / ${result.space}`],
      ['超预算', result.over_budget], ['未达门槛', result.failed_policy]];
    el('mix-metrics').replaceChildren(...boxes.map(([label, reading]) => {
      const box = item('div', '', 'metric');
      box.append(item('span', label), item('strong', display(reading)));
      return box;
    }));
    table(el('mix-assignment'), [], [], '没有可冻结的计划。');
    table(el('mix-bill'), [], [], '无解或搜索未结束，无布局账单。');
    return;
  }
  const boxes = [['计划字节', result.bill.total_bytes], ['最坏 logit 误差', result.selection.max_abs],
    ['复用转换', result.bill.reused_conversions], ['穷尽', result.exhaustive ? '是' : '否']];
  el('mix-metrics').replaceChildren(...boxes.map(([label, reading]) => {
    const box = item('div', '', 'metric');
    box.append(item('span', label), item('strong', display(reading)));
    return box;
  }));
  await refresh({mixGraph: value('mix-graph'), mixFit: value('mix-fit'),
    mixHoldout: value('mix-holdout'), mixPlan: result.id});
  await showMixPlan();
}

async function mixRun() {
  if (!value('mix-plan')) throw new Error('请先选择已冻结的混合计划');
  const reply = await api('mixrun', {mixed_plan: value('mix-plan'), features: json('mix-features')});
  table(el('mix-run'), ['计划', '类别', 'logits', '账单字节', '预算内', '转换缓存'],
    [[short(reply.mixed_plan), reply.class, reply.logits, reply.bill_total_bytes,
      reply.within_budget ? '是' : '否', reply.conversion_cache.map(c => c.join(':')).join('，')]]);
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
el('mix-graph').addEventListener('change', () => work(refresh));
el('mix-plan').addEventListener('change', () => work(showMixPlan));
on('mix-search', mixSearch, '混合精度搜索已完成');
on('mix-run-btn', mixRun, '混合计划已执行并复核账单');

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
  const mixed = await api('demo/mixed');
  el('mix-policy').value = JSON.stringify(mixed.policy, null, 2);
  el('mix-features').value = JSON.stringify(mixed.features);
  el('mix-budget').value = mixed.budget;
  el('mix-optional').value = JSON.stringify(mixed.optional);
  await refresh();
  await history();
});
