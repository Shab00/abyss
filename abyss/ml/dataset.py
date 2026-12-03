"""ML dataset: load per-day features, attach labels, split by time.

Split (default):
    train: 20260919 - 20260922   (days 1-4)
    val:   20260923              (day 5)
    test:  20260924              (day 6)   <- never touched until Session 5

Walk-forward CV runs over train+val days only (expanding window, 4 folds):
    fold 0: train [d1]          val d2
    fold 1: train [d1, d2]      val d3
    fold 2: train [d1..d3]      val d4
    fold 3: train [d1..d4]      val d5
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from abyss.ml.labels import (
    forward_return_bps,
    midprice_direction,
    tie_fraction,
)

ALL_DAYS = ("20260919", "20260920", "20260921", "20260922", "20260923", "20260924")

TS_COL = "recv_ts_ns"
LABEL_COLS = ("y_dir", "fwd_ret_bps")
META_COLS = (TS_COL, "date")

# Raw price levels drift across days: a tree model will memorise them and
# fail out of sample. Keep relative features (spread_bps, imbalance, ...) only.
# Columns from the real 67-column feature Parquet that are price LEVELS
# (absolute USD) or broken, rather than relative features.
EXCLUDED_FEATURES = frozenset({
    "midprice", "microprice", "spread", "vwap",
    "timestamp_ns",   # written with ts=0 by pipeline.py:64 -> constant, meaningless
})
EXCLUDED_PATTERNS = (
    re.compile(r"^depth_l\d+_(bid|ask)_price$"),   # depth_l1..l5 bid/ask prices
)

# Any column whose name suggests it looks forward is refused as a feature.
FORWARD_MARKERS = ("fwd", "future", "label", "target")
FORWARD_PREFIXES = ("y_",)


@dataclass(frozen=True)
class SplitConfig:
    train_days: tuple[str, ...] = ALL_DAYS[:4]
    val_days: tuple[str, ...] = (ALL_DAYS[4],)
    test_days: tuple[str, ...] = (ALL_DAYS[5],)
    horizon_ms: float = 100.0
    tie_policy: str = "drop"
    tie_eps_bps: float = 0.0
    features_dir: Path = field(default=Path("data/features"))

    def all_days(self) -> tuple[str, ...]:
        return self.train_days + self.val_days + self.test_days


# ---------------------------------------------------------------------------
# Loading + labels
# ---------------------------------------------------------------------------

def load_day(features_dir: Path, date: str) -> pd.DataFrame:
    path = Path(features_dir) / f"depth_trades_{date}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Features not found: {path}")
    df = pd.read_parquet(path)
    if TS_COL not in df.columns or "midprice" not in df.columns:
        raise KeyError(f"{path} needs '{TS_COL}' and 'midprice' columns")
    df = df.sort_values(TS_COL, kind="stable").reset_index(drop=True)
    df["date"] = date
    return df


def add_labels(df: pd.DataFrame, cfg: SplitConfig) -> pd.DataFrame:
    """Attach labels to ONE day's frame. Never call on a multi-day concat."""
    if df["date"].nunique() != 1:
        raise ValueError("add_labels must be called per day (found multiple dates)")
    ts = df[TS_COL].to_numpy(np.int64)
    mid = df["midprice"].to_numpy(np.float64)
    out = df  # labels added in place: the real days are ~860k rows x 67 cols
    out["y_dir"] = midprice_direction(ts, mid, cfg.horizon_ms, cfg.tie_policy, cfg.tie_eps_bps)
    out["fwd_ret_bps"] = forward_return_bps(ts, mid, cfg.horizon_ms)
    return out


def load_labelled_day(cfg: SplitConfig, date: str) -> tuple[pd.DataFrame, dict]:
    raw = load_day(cfg.features_dir, date)
    ts = raw[TS_COL].to_numpy(np.int64)
    mid = raw["midprice"].to_numpy(np.float64)
    stats = {
        "rows_raw": int(len(raw)),
        "tie_fraction": tie_fraction(ts, mid, cfg.horizon_ms, cfg.tie_eps_bps),
    }
    lab = add_labels(raw, cfg)
    lab = lab[lab["y_dir"].notna()].reset_index(drop=True)
    stats["rows_labelled"] = int(len(lab))
    stats["positive_rate"] = float(lab["y_dir"].mean()) if len(lab) else float("nan")
    return lab, stats


def build_splits(cfg: SplitConfig) -> tuple[dict[str, pd.DataFrame], dict]:
    """Return {'train','val','test'} frames + metadata. Labels are per day."""
    per_day: dict[str, pd.DataFrame] = {}
    day_stats: dict[str, dict] = {}
    for d in cfg.all_days():
        per_day[d], day_stats[d] = load_labelled_day(cfg, d)

    splits = {
        name: pd.concat([per_day[d] for d in days], ignore_index=True)
        for name, days in (("train", cfg.train_days), ("val", cfg.val_days), ("test", cfg.test_days))
    }
    check_no_leakage(splits, cfg)

    feats = feature_columns(splits["train"])
    meta = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "label": {
            "y_dir": f"1 if midprice at first snapshot >= t+{cfg.horizon_ms}ms is higher, "
                     f"0 if lower; ties -> {cfg.tie_policy}",
            "fwd_ret_bps": "forward midprice return in bps (diagnostic only)",
        },
        "per_day": day_stats,
        "splits": {
            name: {
                "rows": int(len(df)),
                "positive_rate": float(df["y_dir"].mean()) if len(df) else float("nan"),
                "ts_min": int(df[TS_COL].min()) if len(df) else None,
                "ts_max": int(df[TS_COL].max()) if len(df) else None,
                "hash": frame_hash(df, feats),
            }
            for name, df in splits.items()
        },
        "feature_columns": feats,
        "n_features": len(feats),
    }
    return splits, meta


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric, scalar, non-label, non-meta, non-price-level columns."""
    cols = []
    for c in df.columns:
        if c in META_COLS or c in LABEL_COLS or c in EXCLUDED_FEATURES:
            continue
        if any(p.match(c) for p in EXCLUDED_PATTERNS):
            continue
        name = c.lower()
        if any(m in name for m in FORWARD_MARKERS) or name.startswith(FORWARD_PREFIXES):
            continue
        if not (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])):
            continue  # drops list columns like bid_depth / ask_depth, strings
        col = df[c]
        if len(col) and (col.isna().all() or col.min() == col.max()):
            continue  # constant / empty -> no information (e.g. disabled feature)
        cols.append(c)
    return sorted(cols)


# ---------------------------------------------------------------------------
# Leakage checks
# ---------------------------------------------------------------------------

class LeakageError(AssertionError):
    pass


def check_no_leakage(splits: dict[str, pd.DataFrame], cfg: SplitConfig) -> None:
    """Raise LeakageError on any violation. Called automatically by build_splits."""
    # 1. Days are disjoint and ordered train < val < test
    days = {k: set(v["date"].unique()) for k, v in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if days[a] & days[b]:
            raise LeakageError(f"days overlap between {a} and {b}: {days[a] & days[b]}")

    # 2. Time ordering by DATE: every train day before every val day before
    #    every test day. recv_ts_ns is a monotonic clock (machine uptime from
    #    record_stream.py), not wall-clock, and can reset on a reboot, so it
    #    is only compared WITHIN a day, never across days.
    for a, b in (("train", "val"), ("val", "test")):
        if days[a] and days[b] and max(days[a]) >= min(days[b]):
            raise LeakageError(f"{a} has days at/after the first day of {b}")

    # 3. Labels never offered as features
    feats = set(feature_columns(splits["train"]))
    if feats & set(LABEL_COLS):
        raise LeakageError(f"label columns in features: {feats & set(LABEL_COLS)}")

    # 4. Labels come from inside their own day (add_labels runs per day and
    #    rows past the end of day are NaN and dropped). Here: every kept row
    #    has a finite label and timestamps are sorted within each day.
    for name, df in splits.items():
        for d, g in df.groupby("date"):
            if not np.isfinite(g["fwd_ret_bps"]).all():
                raise LeakageError(f"{name}/{d}: non-finite forward return in labelled rows")
            if (g[TS_COL].diff().dropna() < 0).any():
                raise LeakageError(f"{name}/{d}: timestamps not sorted")

    # 5. No feature is (near-)identical to the forward return -> leaked label
    tr = splits["train"]
    if len(tr) > 100:
        sample = tr.sample(min(len(tr), 200_000), random_state=0)
        y = sample["fwd_ret_bps"].to_numpy()
        for c in feats:
            x = sample[c].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 100 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
                continue
            r = np.corrcoef(x[ok], y[ok])[0, 1]
            if abs(r) > 0.95:
                raise LeakageError(f"feature {c!r} correlates {r:.3f} with forward return")


# ---------------------------------------------------------------------------
# Walk-forward CV
# ---------------------------------------------------------------------------

def walk_forward_folds(days: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    """Expanding window: [(train_days, val_day), ...]. len(days)=5 -> 4 folds."""
    if len(days) < 2:
        raise ValueError("need at least 2 days for walk-forward")
    return [(tuple(days[:i]), days[i]) for i in range(1, len(days))]


def fold_frames(
    trainval: pd.DataFrame, days: tuple[str, ...]
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Materialise walk-forward folds from a combined train+val frame."""
    out = []
    for tr_days, va_day in walk_forward_folds(days):
        tr = trainval[trainval["date"].isin(tr_days)]
        va = trainval[trainval["date"] == va_day]
        out.append((tr, va))
    return out


# ---------------------------------------------------------------------------
# Hashing (determinism)
# ---------------------------------------------------------------------------

def frame_hash(df: pd.DataFrame, feats: list[str]) -> str:
    cols = [TS_COL, *LABEL_COLS, *[c for c in feats if c in df.columns]]
    h = pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()[:16]
