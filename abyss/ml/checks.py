"""Lookahead checks for the Phase 4 ML pipeline.

The Phase 3 check_lookahead_bias only checks fill timestamps. These cover
the ways an ML pipeline actually leaks:

    check_prediction_causality   does a prediction at row t change when rows
                                 after t change? (it must not)
    check_out_of_sample          was any model trained on a day it's now being
                                 evaluated on?
    label leakage                abyss.ml.dataset.check_no_leakage (Session 1)

Each check is run against a deliberately leaky version too (canaries), so a
PASS means "the check works and found nothing", not "the check never fires".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class MLCheck:
    name: str
    detected: bool
    details: str
    extra: dict = field(default_factory=dict)


def check_prediction_causality(predict: Callable[[pd.DataFrame], pd.DataFrame],
                               df: pd.DataFrame, cut_frac: float = 0.5,
                               columns: list[str] | None = None, seed: int = 0) -> MLCheck:
    """Scramble every row after the cut; predictions before the cut must not move."""
    cut = int(len(df) * cut_frac)
    base = predict(df)
    scrambled = df.copy()
    rng = np.random.default_rng(seed)
    num = [c for c in df.columns if c != "recv_ts_ns" and pd.api.types.is_numeric_dtype(df[c])]
    idx = scrambled.index[cut:]
    for c in num:
        vals = scrambled.loc[idx, c].to_numpy()
        scrambled.loc[idx, c] = rng.permutation(vals) * rng.uniform(0.5, 1.5)
    after = predict(scrambled)
    cols = columns or [c for c in base.columns if c != "recv_ts_ns"]
    changed = {}
    for c in cols:
        a = base[c].to_numpy()[:cut]
        b = after[c].to_numpy()[:cut]
        changed[c] = int(np.sum(~((a == b) | (pd.isna(a) & pd.isna(b)))))
    detected = any(v > 0 for v in changed.values())
    return MLCheck("prediction_causality", detected,
                   ("future rows changed past predictions: " + str({k: v for k, v in changed.items() if v}))
                   if detected else f"{cut:,} rows before the cut unchanged after scrambling the rest",
                   {"changed": changed, "cut": cut})


def check_out_of_sample(predictions_meta: dict, eval_days: list[str]) -> MLCheck:
    """Flag any model whose training days include a day being evaluated."""
    hits = {name: sorted(set(m.get("train_days", [])) & set(eval_days))
            for name, m in predictions_meta.get("models", {}).items()}
    hits = {k: v for k, v in hits.items() if v}
    missing = [k for k, m in predictions_meta.get("models", {}).items() if not m.get("train_days")]
    detected = bool(hits) or bool(missing)
    if hits:
        details = f"in-sample: {hits}"
    elif missing:
        details = f"train_days not recorded for {missing}; can't prove out-of-sample"
    else:
        details = f"no model trained on {eval_days}"
    return MLCheck("out_of_sample", detected, details, {"hits": hits, "missing": missing})


def centered_rolling_canary(df: pd.DataFrame, col: str = "imbalance_bps", window: int = 21) -> pd.DataFrame:
    """A deliberately leaky 'model': centred rolling mean looks at future rows."""
    return pd.DataFrame({"recv_ts_ns": df["recv_ts_ns"].to_numpy(),
                         "leaky": df[col].rolling(window, center=True, min_periods=1).mean().to_numpy()})
