"""Top-level convenience entry for calibration sample selection.

The implementation lives in :mod:`quartzferry.selection`; this module gives the
feature a domain-named import path::

    from quartzferry.calibration import select_calibration, select_rows
"""

from quartzferry.selection.engine import (
    evaluate_selection,
    select_calibration,
    select_rows,
)
from quartzferry.selection.ranking import rank_tail

__all__ = ['select_calibration', 'select_rows', 'evaluate_selection', 'rank_tail']
