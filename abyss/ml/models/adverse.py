"""Adverse-selection (markout) estimator (Phase 4 Session 4).

Replaces the planned "slippage estimator": in this engine, slippage is set by
the simulator (passive fills at the quote, aggressive at best +/- 1 bps), so
there is nothing real to learn. What costs a market maker money is the mid
moving against it after a fill, and that comes from real market data.

Label, per fill:
    markout_bps(h) = side * (mid[first snapshot >= fill_ts + h] / mid_before - 1) * 1e4
    side = +1 for BUY, -1 for SELL; mid_before = last snapshot strictly before the fill.
Positive = the mid moved in our favour after we were filled. Measured against
the mid (not the fill price), so it doesn't depend on where we quoted:
expected edge of a passive fill ~= half_spread_bps + markout_bps - fee_bps.

Features: the 51 snapshot features at mid_before's snapshot + side. Strictly
before the fill, so no lookahead.

Models (LightGBM): mean (L2), and quantiles 0.5 and 0.1 (bad-case markout).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

BASE_PARAMS: dict = {
    "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 200,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
    "lambda_l2": 1.0, "seed": 42, "deterministic": True, "force_row_wise": True,
    "num_threads": 4, "verbose": -1,
}
HEADS = {"mean": {"objective": "regression"},
         "q50": {"objective": "quantile", "alpha": 0.5},
         "q10": {"objective": "quantile", "alpha": 0.1}}
SIDE_COL = "side_sign"


def build_markout_dataset(fills: pd.DataFrame, features_by_day: dict[str, pd.DataFrame],
                          feature_cols: list[str], horizons_ms=(5_000, 30_000)) -> pd.DataFrame:
    """One row per fill: features before the fill + markouts at each horizon."""
    out = []
    for date, f in fills.groupby("date"):
        date = str(date)
        if date not in features_by_day:
            continue
        snap = features_by_day[date].sort_values("recv_ts_ns").reset_index(drop=True)
        f = f.sort_values("recv_ts_ns").copy()
        f[SIDE_COL] = np.where(f["side"].str.upper() == "BUY", 1.0, -1.0)
        cols = ["recv_ts_ns", "midprice", *feature_cols]
        before = pd.merge_asof(
            f[["recv_ts_ns", SIDE_COL, "price", "qty"]],
            snap[cols].rename(columns={"recv_ts_ns": "snap_ts", "midprice": "mid_before"})
                      .assign(recv_ts_ns=snap["recv_ts_ns"]),
            on="recv_ts_ns", direction="backward", allow_exact_matches=False,
        )
        ts = snap["recv_ts_ns"].to_numpy(np.int64)
        mid = snap["midprice"].to_numpy(float)
        for h in horizons_ms:
            idx = np.searchsorted(ts, before["recv_ts_ns"].to_numpy(np.int64) + int(h * 1_000_000), side="left")
            fut = np.full(len(idx), np.nan)
            ok = idx < len(ts)
            fut[ok] = mid[idx[ok]]
            before[f"markout_bps_{int(h / 1000)}s"] = (
                before[SIDE_COL] * (fut / before["mid_before"] - 1.0) * 1e4)
        before["date"] = date
        out.append(before)
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    return df[df["mid_before"].notna()].reset_index(drop=True)


class MarkoutEstimator:
    def __init__(self, features: list[str], label: str = "markout_bps_5s",
                 params: Optional[dict] = None):
        self.features = list(features)
        self.inputs = self.features + [SIDE_COL]
        self.label = label
        self.params = {**BASE_PARAMS, **(params or {})}
        self.boosters: dict[str, lgb.Booster] = {}
        self.rounds: dict[str, int] = {}
        self.metadata: dict = {}

    def _xy(self, df):
        return df[self.inputs].to_numpy(np.float32), df[self.label].to_numpy(np.float32)

    def fit(self, train: pd.DataFrame, val: Optional[pd.DataFrame] = None,
            rounds: Optional[dict] = None, max_rounds: int = 1000) -> "MarkoutEstimator":
        x, y = self._xy(train)
        for head, extra in HEADS.items():
            p = {**self.params, **extra}
            dtr = lgb.Dataset(x, y, feature_name=self.inputs, free_raw_data=False)
            if val is not None:
                xv, yv = self._xy(val)
                dva = lgb.Dataset(xv, yv, reference=dtr)
                b = lgb.train(p, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(50, verbose=False)])
                self.rounds[head] = int(b.best_iteration or max_rounds)
            else:
                n = int((rounds or {}).get(head, 200))
                b = lgb.train(p, dtr, num_boost_round=n)
                self.rounds[head] = n
            self.boosters[head] = b
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.inputs].to_numpy(np.float32)
        return pd.DataFrame({h: b.predict(x, num_iteration=self.rounds[h])
                             for h, b in self.boosters.items()}, index=df.index)

    def predict_for_side(self, snapshots: pd.DataFrame, side: float, head: str = "mean") -> np.ndarray:
        """Predicted markout if we were filled on `side` (+1 bid / -1 ask) right now."""
        x = snapshots[self.features].to_numpy(np.float32)
        x = np.column_stack([x, np.full(len(x), side, dtype=np.float32)])
        return self.boosters[head].predict(x, num_iteration=self.rounds[head])

    def feature_importance(self, head: str = "mean") -> pd.Series:
        b = self.boosters[head]
        s = pd.Series(b.feature_importance("gain", iteration=self.rounds[head]),
                      index=self.inputs, dtype=float).sort_values(ascending=False)
        return s / s.sum() if s.sum() > 0 else s

    def save(self, out_dir: Path, extra_metadata: Optional[dict] = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for h, b in self.boosters.items():
            b.save_model(str(out_dir / f"model_{h}.txt"), num_iteration=self.rounds[h])
        self.metadata = {"model": "MarkoutEstimator", "features": self.features,
                         "label": self.label, "params": self.params, "rounds": self.rounds,
                         **(extra_metadata or {})}
        (out_dir / "metadata.json").write_text(json.dumps(self.metadata, indent=2))

    @classmethod
    def load(cls, model_dir: Path) -> "MarkoutEstimator":
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "metadata.json").read_text())
        obj = cls(meta["features"], meta["label"], meta["params"])
        obj.rounds = {k: int(v) for k, v in meta["rounds"].items()}
        obj.boosters = {h: lgb.Booster(model_file=str(model_dir / f"model_{h}.txt")) for h in HEADS}
        obj.metadata = meta
        return obj
