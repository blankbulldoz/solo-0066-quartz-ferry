"""Vectors, cohort membership and fixed fit/holdout roles."""
from quartzferry.values import Rejected, integer, key, mapping, sequence, title, vector


def normalize(body):
    mapping(body, '样本集')
    role = body.get('role')
    if role not in ('fit', 'holdout'):
        raise Rejected('样本用途需要 fit 或 holdout')
    width = integer(body.get('width'), '样本宽度', 1, 32)
    rows = []
    row_ids = set()
    for raw in sequence(body.get('rows'), '样本行', 1, 512):
        mapping(raw, '样本行')
        row_id = key(raw.get('id'), '样本 ID')
        if row_id in row_ids:
            raise Rejected(f'样本 ID 重复：{row_id}')
        row_ids.add(row_id)
        rows.append({'id': row_id, 'cohort': key(raw.get('cohort'), '群体'),
                     'features': vector(raw.get('features'), width)})
    return {'title': title(body.get('title'), '样本集名称'), 'role': role, 'width': width, 'rows': rows}
