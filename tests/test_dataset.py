"""Time-based split integrity and leakage checks, on synthetic per-day Parquet."""

import json

import numpy as np
import pandas as pd
import pytest

from abyss.ml.dataset import (
    ALL_DAYS,
    LeakageError,
    SplitConfig,
    add_labels,
    build_splits,
    check_no_leakage,
    feature_columns,
    fold_frames,
    walk_forward_folds,
)

MS = 1_000_000
DAY_NS = 86_400 * 1_000_000_000


def _fake_day(date: str, i: int, n: int = 3_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed + i)
    # recv_ts_ns is machine uptime in the real data (~5.9e14 ns), not epoch.
    # Day 4 simulates a reboot: its clock restarts BELOW day 3's.
    t0 = 590_000_000_000_000 + i * DAY_NS if i != 3 else 1_000_000_000
    ts = t0 + np.arange(n, dtype=np.int64) * 100 * MS
    # tick-sized steps, many zeros -> realistic ties
    steps = rng.choice([-0.01, 0.0, 0.0, 0.0, 0.01], size=n)
    mid = 115_000 + i * 500 + steps.cumsum()
    return pd.DataFrame({
        "recv_ts_ns": ts,
        "midprice": mid,
        "microprice": mid + rng.normal(0, 0.001, n),
        "spread_bps": rng.uniform(0.001, 0.01, n),
        "imbalance_bps": rng.normal(0, 50, n),
        "volatility_60": rng.uniform(0, 1e-4, n),
        "vpin": rng.uniform(0, 1, n),
        "cancel_intensity": rng.uniform(0, 5, n),
        "depth_l1_bid_price": mid - 0.005,  # price levels -> excluded
        "depth_l1_ask_price": mid + 0.005,
        "depth_l1_bid_vol": rng.uniform(0, 3, n),
        "vwap": mid,
        "spread": np.full(n, 0.01),
        "timestamp_ns": np.zeros(n, dtype=np.int64),  # constant in real data
        "return_1": np.r_[0.0, np.diff(mid) / mid[:-1]],  # backward-looking, allowed
        "bid_depth": [[1.0, 2.0]] * n,   # list column -> must be excluded
        "symbol": ["BTCUSDT"] * n,       # string -> excluded
    })


@pytest.fixture
def features_dir(tmp_path):
    for i, d in enumerate(ALL_DAYS):
        _fake_day(d, i).to_parquet(tmp_path / f"depth_trades_{d}.parquet", index=False)
    return tmp_path


@pytest.fixture
def cfg(features_dir):
    return SplitConfig(features_dir=features_dir)


def test_default_split_days():
    c = SplitConfig()
    assert c.train_days == ("20260919", "20260920", "20260921", "20260922")
    assert c.val_days == ("20260923",)
    assert c.test_days == ("20260924",)


def test_build_splits_disjoint_and_ordered(cfg):
    splits, meta = build_splits(cfg)
    assert set(splits["train"]["date"]) == set(cfg.train_days)
    assert set(splits["val"]["date"]) == set(cfg.val_days)
    assert set(splits["test"]["date"]) == set(cfg.test_days)
    assert max(splits["train"]["date"]) < min(splits["val"]["date"])
    assert max(splits["val"]["date"]) < min(splits["test"]["date"])
    for df in splits.values():
        assert df["y_dir"].isin([0.0, 1.0]).all()
    json.dumps(meta)  # metadata must be serialisable


def test_ties_dropped_and_reported(cfg):
    _, meta = build_splits(cfg)
    for s in meta["per_day"].values():
        assert 0.4 < s["tie_fraction"] < 0.8      # ~60% zero steps in fake data
        assert s["rows_labelled"] < s["rows_raw"]


def test_labels_never_cross_day_boundary(cfg):
    """Last row of each day must not be labelled from the next day."""
    splits, _ = build_splits(cfg)
    df = pd.concat(splits.values())
    for d, g in df.groupby("date"):
        raw = pd.read_parquet(cfg.features_dir / f"depth_trades_{d}.parquet")
        assert g["recv_ts_ns"].max() + 100 * MS <= raw["recv_ts_ns"].max()


def test_add_labels_refuses_multi_day(cfg):
    a = _fake_day("20260919", 0); a["date"] = "20260919"
    b = _fake_day("20260920", 1); b["date"] = "20260920"
    with pytest.raises(ValueError):
        add_labels(pd.concat([a, b]), cfg)


def test_feature_columns_exclude_labels_meta_prices_lists(cfg):
    splits, meta = build_splits(cfg)
    feats = feature_columns(splits["train"])
    assert feats == meta["feature_columns"]
    for bad in ("y_dir", "fwd_ret_bps", "recv_ts_ns", "date", "midprice",
                "microprice", "bid_depth", "symbol", "depth_l1_bid_price",
                "depth_l1_ask_price", "vwap", "spread", "timestamp_ns"):
        assert bad not in feats
    assert set(feats) == {"imbalance_bps", "spread_bps", "volatility_60", "vpin",
                          "cancel_intensity", "depth_l1_bid_vol", "return_1"}


def test_leaked_feature_is_caught(cfg):
    splits, _ = build_splits(cfg)
    splits["train"]["sneaky"] = splits["train"]["fwd_ret_bps"] * 2 + 1
    with pytest.raises(LeakageError, match="sneaky"):
        check_no_leakage(splits, cfg)


def test_forward_named_feature_is_refused(cfg):
    splits, _ = build_splits(cfg)
    splits["train"]["future_mid"] = 1.0
    assert "future_mid" not in feature_columns(splits["train"])


def test_overlapping_days_caught(cfg):
    splits, _ = build_splits(cfg)
    splits["val"] = pd.concat([splits["val"], splits["test"]])
    with pytest.raises(LeakageError, match="overlap"):
        check_no_leakage(splits, cfg)


def test_time_order_violation_caught(cfg):
    splits, _ = build_splits(cfg)
    splits["train"], splits["val"] = splits["val"], splits["train"]
    with pytest.raises(LeakageError):
        check_no_leakage(splits, cfg)


def test_walk_forward_folds_expanding():
    folds = walk_forward_folds(ALL_DAYS[:5])
    assert len(folds) == 4
    assert folds[0] == (("20260919",), "20260920")
    assert folds[3] == (ALL_DAYS[:4], "20260923")
    for tr, va in folds:
        assert max(tr) < va
        assert "20260924" not in tr and va != "20260924"   # test day never in CV


def test_fold_frames(cfg):
    splits, _ = build_splits(cfg)
    trainval = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    folds = fold_frames(trainval, ALL_DAYS[:5])
    assert len(folds) == 4
    for tr, va in folds:
        assert max(tr["date"]) < min(va["date"])


def test_clock_reset_between_days_is_not_a_false_alarm(cfg):
    """Day 4's uptime clock restarts below day 3's; split must still pass."""
    splits, _ = build_splits(cfg)
    tr = splits["train"]
    assert tr.loc[tr.date == "20260922", "recv_ts_ns"].max() < \
           tr.loc[tr.date == "20260921", "recv_ts_ns"].min()


def test_deterministic_hashes(cfg):
    _, m1 = build_splits(cfg)
    _, m2 = build_splits(cfg)
    for k in ("train", "val", "test"):
        assert m1["splits"][k]["hash"] == m2["splits"][k]["hash"]


def test_cli_end_to_end(features_dir, tmp_path, monkeypatch):
    import subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    out = tmp_path / "ml"
    r = subprocess.run(
        [sys.executable, str(root / "scripts/build_ml_dataset.py"),
         "--features-dir", str(features_dir), "--out-dir", str(out)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "leakage checks: PASS" in r.stdout
    for name in ("train", "val", "test"):
        assert (out / f"{name}.parquet").exists()
    meta = json.loads((out / "labels_metadata.json").read_text())
    assert meta["config"]["horizon_ms"] == 100.0
