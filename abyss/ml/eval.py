"""Shared evaluation utilities for Phase 4 models."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd


def auc_edge(auc: float) -> float:
    """Distance above a coin flip. AUC 0.55 -> 0.05."""
    return auc - 0.5


def folds_table(folds) -> pd.DataFrame:
    return pd.DataFrame([{
        "fold": f.fold, "train_days": "+".join(f.train_days), "val_day": f.val_day,
        "n_train": f.n_train, "n_val": f.n_val, "base_rate": round(f.base_rate, 4),
        "auc": round(f.auc, 4), "logloss": round(f.logloss, 4),
        "accuracy": round(f.accuracy, 4), "best_iteration": f.best_iteration,
    } for f in folds])


def feature_importance_report(importance: pd.Series, top: int = 20) -> pd.DataFrame:
    """Normalised gain importance with cumulative share, top-N rows."""
    df = importance.rename("gain_share").to_frame()
    df["cumulative"] = df["gain_share"].cumsum()
    df["rank"] = np.arange(1, len(df) + 1)
    return df.head(top)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs observed up-rate per probability decile."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    df = pd.DataFrame({"p": p, "y": y, "bin": q})
    return df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"),
                                 observed=("y", "mean")).reset_index()


def latency_benchmark(predict_one: Callable[[np.ndarray], float], rows: np.ndarray,
                      n: int = 1000, warmup: int = 50) -> dict:
    """Time n sequential single-row predictions. Returns microseconds."""
    rows = np.asarray(rows, dtype=np.float32)
    for i in range(min(warmup, len(rows))):
        predict_one(rows[i])
    times = np.empty(n)
    for i in range(n):
        r = rows[i % len(rows)]
        t0 = time.perf_counter_ns()
        predict_one(r)
        times[i] = (time.perf_counter_ns() - t0) / 1_000.0
    return {
        "n": n,
        "mean_us": float(times.mean()),
        "p50_us": float(np.percentile(times, 50)),
        "p99_us": float(np.percentile(times, 99)),
        "max_us": float(times.max()),
    }


def predictions_identical(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))
