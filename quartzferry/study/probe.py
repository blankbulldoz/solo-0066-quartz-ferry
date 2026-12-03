"""Re-open one observed sample with ordered tensors and representation details."""
from quartzferry.study.paired import sample
from quartzferry.values import Rejected


def probe(graph, plan, holdout, row_id):
    row = next((row for row in holdout['rows'] if row['id'] == row_id), None)
    if row is None:
        raise Rejected('试验中没有该样本', 404)
    evidence, floats, quantized = sample(graph, plan, row)
    tensors = [{'key': name, 'float': floats[name], **item} for name, item in quantized.items()]
    return {'sample': evidence, 'features': row['features'], 'tensors': tensors}
