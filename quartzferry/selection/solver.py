"""Exact minimum-row solver for coverage requirements.

The selection problem is a small multi-cover problem: each constraint demands
``demand`` chosen rows from its eligible bit-mask (a tail window or a whole
cohort).  One row may cover several constraints; each constraint counts a row
at most once.

The solver is stdlib-only and exact:

* cardinality is searched with iterative deepening from the simple lower
  bound ``max(demand)``; the first feasible cardinality is the minimum;
* for a fixed cardinality, rows are decided in ascending id/index order with
  the *include* branch explored first.  The first complete feasible leaf is
  therefore the lexicographically smallest membership vector with inclusion
  preferred at the earliest index, which for equal-size sets is exactly the
  lexicographically smallest sorted tuple of selected ids
  (``(len(set), tuple(sorted(ids)))`` minimized);
* pruning is sound: remaining-slot and remaining-eligible-row counts can never
  rule out a feasible completion incorrectly.

Zero-cover rows (in no constraint mask) are never part of a minimum-cardinality
answer and are forced excluded.
"""


def optimal_lex(n, demands, masks):
    """Return ``(minimum_cardinality, tuple_of_selected_indices)``.

    ``n`` is the number of candidate rows in sorted-id order, ``demands[j]``
    the required hit count of constraint ``j`` and ``masks[j]`` the bit mask of
    rows eligible for that constraint.  Returns ``None`` when no feasible set
    exists.
    """
    lower_bound = max(demands, default=0)
    for target in range(lower_bound, n + 1):
        answer = lex_at_k(n, demands, masks, target)
        if answer is not None:
            return target, answer
    return None


def lex_at_k(n, demands, masks, target):
    """Return the lexicographically smallest index tuple of size ``target``.

    The tuple is the first feasible leaf of an ascending-position DFS that
    explores inclusion before exclusion.  Returns ``None`` when no size-target
    feasible set exists.
    """
    m = len(demands)
    row_cover = [0] * n
    for constraint, mask in enumerate(masks):
        bit = 1 << constraint
        rest = mask
        while rest:
            lowest = rest & -rest
            row_cover[lowest.bit_length() - 1] |= bit
            rest ^= lowest

    full_mask = (1 << n) - 1
    failed = set()
    return _search(0, 0, (0,) * m, target, n, demands, masks, row_cover, full_mask, failed)


def _search(pos, chosen, coverage, target, n, demands, masks, row_cover, full_mask, failed):
    if chosen > target or n - pos < target - chosen:
        return None

    remaining_slots = target - chosen
    future_mask = full_mask & ~((1 << pos) - 1) if pos else full_mask
    for j, demand in enumerate(demands):
        need = demand - coverage[j]
        if need <= 0:
            continue
        if need > remaining_slots:
            return None
        if (masks[j] & future_mask).bit_count() < need:
            return None

    state = (pos, chosen, coverage)
    if state in failed:
        return None

    if pos == n:
        return ()

    cover_bits = row_cover[pos]
    if cover_bits:
        next_coverage = list(coverage)
        bits = cover_bits
        while bits:
            lowest = bits & -bits
            j = lowest.bit_length() - 1
            if next_coverage[j] < demands[j]:
                next_coverage[j] += 1
            bits ^= lowest
        included = _search(pos + 1, chosen + 1, tuple(next_coverage), target, n,
                           demands, masks, row_cover, full_mask, failed)
        if included is not None:
            return (pos,) + included

    excluded = _search(pos + 1, chosen, coverage, target, n,
                       demands, masks, row_cover, full_mask, failed)
    if excluded is not None:
        return excluded

    failed.add(state)
    return None
