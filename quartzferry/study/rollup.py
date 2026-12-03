"""Group denominators, flip counts and worst paired errors."""
from collections import defaultdict
from math import fsum


def summary(rows):
    return {'count': len(rows), 'flips': sum(row['flipped'] for row in rows),
            'max_abs': max(row['max_abs'] for row in rows),
            'mean_row_max': fsum(row['max_abs'] for row in rows) / len(rows),
            'clipped_values': sum(sum(row['clipped'].values()) for row in rows)}


def by_cohort(rows):
    grouped = defaultdict(list)
    for item in rows:
        grouped[item['cohort']].append(item)
    return {key: summary(values) for key, values in sorted(grouped.items())}
