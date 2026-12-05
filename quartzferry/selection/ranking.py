"""Signed tail ranking inside one cohort and one intermediate tensor.

For a positive-tail item each row's score is its largest strictly positive
float in the named tensor; for a negative-tail item the score is its most
negative (smallest) float.  Rows that have no observation of the requested
sign do not enter that item's ranking at all.

The truncation window is the top ``depth`` ranks, with every row sharing the
boundary score included.  Ties are decided by exact float equality on the
computed row score (the same convention as the floating interpreter).
"""

POSITIVE = 'positive'
NEGATIVE = 'negative'

SIGN_ALIASES = {
    'positive': POSITIVE, 'pos': POSITIVE, '+': POSITIVE,
    'upper': POSITIVE, 'max': POSITIVE, '正': POSITIVE,
    '正尾': POSITIVE, '正向': POSITIVE, 'positive_tail': POSITIVE,
    'negative': NEGATIVE, 'neg': NEGATIVE, '-': NEGATIVE,
    'lower': NEGATIVE, 'min': NEGATIVE, '负': NEGATIVE,
    '负尾': NEGATIVE, '负向': NEGATIVE, 'negative_tail': NEGATIVE,
}


def normalize_sign(value):
    if not isinstance(value, str):
        return None
    return SIGN_ALIASES.get(value.strip().lower())


def row_score(tensors, tensor, sign):
    """Return the row's signed-extreme score, or None when no signed obs."""
    values = tensors.get(tensor) if isinstance(tensors, dict) else None
    if not isinstance(values, list) or not values:
        return None
    if sign == POSITIVE:
        positive = [value for value in values if value > 0]
        return max(positive) if positive else None
    negative = [value for value in values if value < 0]
    return min(negative) if negative else None


def _better(left, right, sign):
    """True when score ``left`` is a deeper tail score than ``right``."""
    return left > right if sign == POSITIVE else left < right


def rank_tail(rows, cohort, tensor, sign, depth):
    """Rank candidate rows of one cohort for one tail item.

    ``rows`` is an iterable of ``{'id', 'cohort', 'tensors': {name: [...]}}``
    (``tensors`` may also be the raw per-row observation map under the key
    ``observations``).  Returns a dict with the ordered ranking, the boundary
    score and the tie-expanded window ids in ranking order.
    """
    sign = normalize_sign(sign) or sign
    population = []
    for row in rows:
        if row.get('cohort') != cohort:
            continue
        tensors = row.get('tensors')
        if tensors is None:
            tensors = row.get('observations') or {}
        score = row_score(tensors, tensor, sign)
        if score is None:
            continue
        population.append({'id': row['id'], 'metric': score})

    # Deterministic tie order only for assigning stable positions; the window
    # itself is defined by the boundary score and is independent of it.
    population.sort(key=lambda entry: (
        -entry['metric'] if sign == POSITIVE else entry['metric'], entry['id']))

    ranked = []
    for position, entry in enumerate(population, start=1):
        better = sum(1 for other in population if _better(other['metric'], entry['metric'], sign))
        ranked.append({'id': entry['id'], 'metric': entry['metric'],
                       'rank': better + 1, 'position': position})

    if not population:
        return {'cohort': cohort, 'tensor': tensor, 'sign': sign, 'depth': depth,
                'eligible_count': 0, 'boundary_metric': None, 'ranking': ranked,
                'window_ids': [], 'window_size': 0, 'tie_expanded': False}

    cutoff_position = min(depth, len(population))
    boundary = population[cutoff_position - 1]['metric']
    window = [entry for entry in population if entry['metric'] == boundary
              or _better(entry['metric'], boundary, sign)]
    window_ids = [entry['id'] for entry in window]
    window_set = set(window_ids)
    # Boundary ties expand the truncation only when the tie block reaches past
    # the nominal depth (or past the whole population when depth is larger).
    tie_expanded = len(window_ids) > cutoff_position
    for item in ranked:
        item['in_window'] = item['id'] in window_set
    return {'cohort': cohort, 'tensor': tensor, 'sign': sign, 'depth': depth,
            'eligible_count': len(population), 'boundary_metric': boundary,
            'ranking': ranked, 'window_ids': window_ids,
            'window_size': len(window_ids), 'tie_expanded': tie_expanded}


def hits(selected_ids, window_ids):
    """Sorted intersection; each row counts at most once for one item."""
    chosen = set(selected_ids)
    return sorted(row_id for row_id in window_ids if row_id in chosen)
