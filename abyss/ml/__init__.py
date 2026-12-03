"""ABYSS Phase 4 — machine learning layer.

Modules:
    labels   — forward-looking label construction (per day, no cross-day lookahead)
    dataset  — load features, join labels, time-based splits, leakage checks
"""

from abyss.ml.labels import (  # noqa: F401
    forward_midprice,
    forward_return_bps,
    midprice_direction,
    tie_fraction,
)
from abyss.ml.dataset import (  # noqa: F401
    ALL_DAYS,
    SplitConfig,
    build_splits,
    check_no_leakage,
    feature_columns,
    walk_forward_folds,
)
