"""Midprice direction predictor (Phase 4 Session 2).

Predicts P(midprice up over the horizon | midprice moves), from the 51
snapshot features built in Session 1. Rows where the mid didn't move were
dropped at label time, so the output is conditional on a move: use it to
skew quotes, not to decide whether to quote.

Training protocol (keeps the val day clean):
    1. walk_forward_cv over days 1-5: 4 expanding folds, early stopping on
       each fold's val day.
    2. Final model: trained on days 1-4 with num_boost_round = median best
       iteration of the folds whose val day is in days 2-4. Day 5 is never
       used to choose anything, so its AUC is an honest holdout and it can be
       used later to tune the strategy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from abyss.ml.dataset import walk_forward_folds

DEFAULT_PARAMS: dict = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
    "verbose": -1,
}

LABEL = "y_dir"


class MidpriceDirectionPredictor:
    def __init__(self, features: list[str], params: Optional[dict] = None,
                 num_boost_round: int = 1000, early_stopping_rounds: int = 50):
        self.features = list(features)
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.booster: Optional[lgb.Booster] = None
        self.best_iteration: int = 0
        self.metadata: dict = {}

    # --- training -----------------------------------------------------------

    def _dataset(self, df: pd.DataFrame, reference=None) -> lgb.Dataset:
        return lgb.Dataset(
            df[self.features].to_numpy(dtype=np.float32),
            label=df[LABEL].to_numpy(dtype=np.float32),
            feature_name=self.features,
            reference=reference,
            free_raw_data=True,
        )

    def fit(self, train: pd.DataFrame, val: Optional[pd.DataFrame] = None,
            num_boost_round: Optional[int] = None) -> "MidpriceDirectionPredictor":
        """Early stopping on `val` if given, else a fixed number of rounds."""
        dtrain = self._dataset(train)
        rounds = num_boost_round or self.num_boost_round
        if val is not None:
            dval = self._dataset(val, reference=dtrain)
            self.booster = lgb.train(
                self.params, dtrain, num_boost_round=rounds, valid_sets=[dval],
                callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
            )
            self.best_iteration = int(self.booster.best_iteration or rounds)
        else:
            self.booster = lgb.train(self.params, dtrain, num_boost_round=rounds)
            self.best_iteration = rounds
        return self

    # --- inference ----------------------------------------------------------

    def predict_proba(self, df_or_array) -> np.ndarray:
        if isinstance(df_or_array, pd.DataFrame):
            x = df_or_array[self.features].to_numpy(dtype=np.float32)
        else:
            x = np.asarray(df_or_array, dtype=np.float32)
        return self.booster.predict(x, num_iteration=self.best_iteration)

    def predict_one(self, row: np.ndarray) -> float:
        """Single-row path used for the latency check (one thread, no pandas)."""
        return float(self.booster.predict(
            row.reshape(1, -1), num_iteration=self.best_iteration, num_threads=1,
        )[0])

    def feature_importance(self, kind: str = "gain") -> pd.Series:
        imp = pd.Series(
            self.booster.feature_importance(importance_type=kind,
                                            iteration=self.best_iteration),
            index=self.features, dtype=float,
        ).sort_values(ascending=False)
        total = imp.sum()
        return imp / total if total > 0 else imp

    # --- persistence --------------------------------------------------------

    def save(self, out_dir: Path, extra_metadata: Optional[dict] = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(out_dir / "model.txt"), num_iteration=self.best_iteration)
        self.metadata = {
            "model": "MidpriceDirectionPredictor",
            "features": self.features,
            "params": self.params,
            "best_iteration": self.best_iteration,
            "lightgbm_version": lgb.__version__,
            **(extra_metadata or {}),
        }
        (out_dir / "metadata.json").write_text(json.dumps(self.metadata, indent=2))

    @classmethod
    def load(cls, model_dir: Path) -> "MidpriceDirectionPredictor":
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "metadata.json").read_text())
        obj = cls(meta["features"], params=meta["params"])
        obj.booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
        obj.best_iteration = int(meta["best_iteration"])
        obj.metadata = meta
        return obj


# ---------------------------------------------------------------------------
# Walk-forward CV
# ---------------------------------------------------------------------------

@dataclass
class FoldResult:
    fold: int
    train_days: tuple
    val_day: str
    n_train: int
    n_val: int
    base_rate: float
    auc: float
    logloss: float
    accuracy: float
    best_iteration: int


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "auc": float(roc_auc_score(y, p)),
        "logloss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
        "accuracy": float(np.mean((p >= 0.5) == (y == 1))),
        "base_rate": float(np.mean(y)),
    }


def walk_forward_cv(trainval: pd.DataFrame, days: tuple, features: list[str],
                    params: Optional[dict] = None) -> list[FoldResult]:
    out = []
    for k, (tr_days, va_day) in enumerate(walk_forward_folds(days)):
        tr = trainval[trainval["date"].isin(tr_days)]
        va = trainval[trainval["date"] == va_day]
        m = MidpriceDirectionPredictor(features, params).fit(tr, va)
        p = m.predict_proba(va)
        ev = evaluate(va[LABEL].to_numpy(), p)
        out.append(FoldResult(k, tuple(tr_days), va_day, len(tr), len(va),
                              ev["base_rate"], ev["auc"], ev["logloss"],
                              ev["accuracy"], m.best_iteration))
    return out
