"""Calibration row selection with signed tail-coverage requirements.

Public entry points:

* :func:`select_calibration` — full request dict in / full result dict out;
* :func:`select_rows` — keyword-friendly wrapper;
* :func:`evaluate_selection` — independently re-check any proposed row set;
* :func:`rank_tail` — the per-item cohort tensor ranking and tie window.

The HTTP entry is ``POST /qf/v1/select`` and the command line is
``python3 -m quartzferry.selection select --request request.json``.
"""

from quartzferry.selection.engine import (
    evaluate_selection,
    select_calibration,
    select_rows,
)
from quartzferry.selection.ranking import (
    NEGATIVE,
    POSITIVE,
    normalize_sign,
    rank_tail,
    row_score,
)

__all__ = ['select_calibration', 'select_rows', 'evaluate_selection',
           'rank_tail', 'normalize_sign', 'row_score', 'POSITIVE', 'NEGATIVE']
