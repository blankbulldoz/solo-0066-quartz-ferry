export const item = (tag, text, className) => {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
};

export const display = value => {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'number') return String(Number(value.toPrecision(6)));
  if (Array.isArray(value)) return value.map(display).join('，');
  return String(value);
};

export function table(container, headers, rows, blank = '暂无记录') {
  if (!rows.length) {
    container.replaceChildren(item('p', blank, 'empty'));
    return;
  }
  const grid = document.createElement('table');
  const heading = grid.createTHead().insertRow();
  headers.forEach(label => {
    const cell = item('th', label);
    cell.scope = 'col';
    heading.append(cell);
  });
  const body = grid.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) {
      const cell = row.insertCell();
      if (value instanceof HTMLElement) cell.append(value);
      else cell.textContent = display(value);
    }
  }
  container.replaceChildren(grid);
}

export function diagram(container, graph) {
  container.replaceChildren();
  const nodes = [{key:'in', op:'input', width:graph.input_width, inputs:[]}, ...graph.nodes];
  for (const node of nodes) {
    const card = item('div', '', 'node');
    card.dataset.op = node.op;
    card.append(item('span', `${node.op.toUpperCase()} / ${node.width}`), item('strong', node.key),
                item('span', node.inputs.length ? `← ${node.inputs.join(' + ')}` : '输入向量'));
    container.append(card);
  }
}
