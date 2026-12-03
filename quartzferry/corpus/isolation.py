"""Prevent reuse of fitting features as independent error evidence."""
from quartzferry.values import Rejected


def check_role(graph, corpus, expected):
    if corpus['role'] != expected or corpus['width'] != graph['input_width']:
        raise Rejected(f'计算图需要对应宽度的 {expected} 样本集')


def independent(fit, holdout):
    features = {tuple(row['features']) for row in fit['rows']}
    overlap = [row['id'] for row in holdout['rows'] if tuple(row['features']) in features]
    if overlap:
        raise Rejected(f'留出向量已参与拟合：{", ".join(overlap[:6])}')
