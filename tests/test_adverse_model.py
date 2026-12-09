#!/usr/bin/env python3
"""Session 4: markout dataset (causality) and estimator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import pytest

from abyss.ml.models.adverse import SIDE_COL, MarkoutEstimator, build_markout_dataset

STEP = 100_000_000


def snaps(mids, t0=1_000 * STEP):
    n = len(mids)
    return pd.DataFrame({"recv_ts_ns": t0 + np.arange(n, dtype=np.int64) * STEP,
                         "midprice": np.asarray(mids, float),
                         "f1": np.arange(n, dtype=float)})


def fills_df(rows):
    return pd.DataFrame(rows, columns=["recv_ts_ns", "side", "price", "qty", "date"])


def test_features_come_from_strictly_before_the_fill():
    s = snaps([100.0] * 100)
    t = int(s.recv_ts_ns[10])                      # fill exactly at snapshot 10's ts
    d = build_markout_dataset(fills_df([[t, "BUY", 100.0, 0.01, "d"]]), {"d": s}, ["f1"])
    assert d["f1"].iloc[0] == 9.0                  # snapshot 9, not 10
    assert d["snap_ts"].iloc[0] < t


def test_markout_sign_and_horizon():
    mids = [100.0] * 20 + [100.01] * 200           # mid rises 1 bps at snapshot 20
    s = snaps(mids)
    t = int(s.recv_ts_ns[5]) + 1
    d = build_markout_dataset(
        fills_df([[t, "BUY", 100.0, 0.01, "d"], [t, "SELL", 100.0, 0.01, "d"]]),
        {"d": s}, ["f1"], horizons_ms=(1_000, 5_000))
    buy, sell = d[d[SIDE_COL] == 1].iloc[0], d[d[SIDE_COL] == -1].iloc[0]
    assert buy["markout_bps_1s"] == pytest.approx(0.0)     # 1 s later: still 100
    assert buy["markout_bps_5s"] == pytest.approx(1.0)     # 5 s later: up 1 bps
    assert sell["markout_bps_5s"] == pytest.approx(-1.0)   # adverse for the seller


def test_markout_past_end_of_day_is_nan():
    s = snaps([100.0] * 30)                        # 3 s of data
    t = int(s.recv_ts_ns[20]) + 1
    d = build_markout_dataset(fills_df([[t, "BUY", 100.0, 0.01, "d"]]), {"d": s}, ["f1"])
    assert np.isnan(d["markout_bps_5s"].iloc[0])


def test_fill_before_first_snapshot_dropped():
    s = snaps([100.0] * 30)
    t = int(s.recv_ts_ns[0]) - 5
    d = build_markout_dataset(fills_df([[t, "BUY", 100.0, 0.01, "d"]]), {"d": s}, ["f1"])
    assert len(d) == 0


def _toy(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    side = rng.choice([-1.0, 1.0], n)
    y = side * x * 0.5 + rng.normal(0, 1, n)       # markout depends on signal x side
    return pd.DataFrame({"x": x, SIDE_COL: side, "markout_bps_5s": y,
                         "date": np.repeat(["a", "b", "c"], n // 3)})


def test_estimator_learns_side_interaction_and_quantiles():
    df = _toy()
    tr, va = df[df.date != "c"], df[df.date == "c"]
    m = MarkoutEstimator(["x"]).fit(tr, rounds={"mean": 150, "q50": 150, "q10": 150})
    p = m.predict(va)
    assert np.corrcoef(p["mean"], va["markout_bps_5s"])[0, 1] > 0.2
    assert (p["q10"] < p["q50"]).mean() > 0.95
    snap = pd.DataFrame({"x": [2.0]})
    assert m.predict_for_side(snap, +1.0)[0] > m.predict_for_side(snap, -1.0)[0]


def test_save_load_identical(tmp_path):
    df = _toy(3000)
    m = MarkoutEstimator(["x"]).fit(df, rounds={"mean": 40, "q50": 40, "q10": 40})
    m.save(tmp_path / "a")
    r = MarkoutEstimator.load(tmp_path / "a")
    pd.testing.assert_frame_equal(m.predict(df), r.predict(df))
