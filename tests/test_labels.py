"""Labels must be strictly forward-looking and never cross the end of a day."""

import numpy as np
import pandas as pd
import pytest

from abyss.ml.labels import (
    forward_index,
    forward_midprice,
    forward_return_bps,
    midprice_direction,
    slippage_from_fills,
    tie_fraction,
)

MS = 1_000_000


def snaps(mids, step_ms=100, t0=1_000 * MS):
    ts = t0 + np.arange(len(mids), dtype=np.int64) * step_ms * MS
    return ts, np.asarray(mids, dtype=float)


def test_forward_index_is_strictly_after_t():
    ts, _ = snaps([1, 2, 3, 4])
    idx = forward_index(ts, 100)
    assert list(idx) == [1, 2, 3, 4]  # last row: no future -> len
    assert np.all(idx > np.arange(len(ts)))


def test_forward_midprice_values_and_end_of_day_nan():
    ts, mid = snaps([100, 101, 99, 102])
    fwd = forward_midprice(ts, mid, 100)
    assert fwd[:3].tolist() == [101, 99, 102]
    assert np.isnan(fwd[-1])


def test_horizon_longer_than_one_step():
    ts, mid = snaps([100, 101, 102, 103, 104])
    fwd = forward_midprice(ts, mid, 250)  # first ts >= t+250ms is 3 steps ahead
    assert fwd[0] == 103 and fwd[1] == 104
    assert np.isnan(fwd[2:]).all()


def test_irregular_timestamps_use_first_snapshot_at_or_after():
    ts = np.array([0, 40, 90, 210, 300], dtype=np.int64) * MS
    mid = np.array([10, 11, 12, 13, 14], dtype=float)
    fwd = forward_midprice(ts, mid, 100)
    assert fwd[0] == 13          # 0+100   -> first ts >= 100 is 210
    assert fwd[1] == 13          # 40+100  -> 210
    assert fwd[2] == 13          # 90+100  -> 210
    assert np.isnan(fwd[3])      # 210+100 = 310 > last ts 300 -> no label
    assert np.isnan(fwd[4])


def test_direction_labels_and_tie_drop():
    ts, mid = snaps([100, 101, 101, 100, 100])
    y = midprice_direction(ts, mid, 100, tie_policy="drop")
    assert y[0] == 1.0
    assert np.isnan(y[1])  # tie
    assert y[2] == 0.0
    assert np.isnan(y[3])  # tie
    assert np.isnan(y[4])  # end of day


def test_direction_tie_down_policy():
    ts, mid = snaps([100, 100, 101])
    y = midprice_direction(ts, mid, 100, tie_policy="down")
    assert y[0] == 0.0 and y[1] == 1.0 and np.isnan(y[2])


def test_label_does_not_depend_on_past_or_present_beyond_t():
    """Changing data at or before t (other than mid[t]) must not change label[t]."""
    rng = np.random.default_rng(0)
    ts, mid = snaps(100 + rng.normal(0, 1, 500).cumsum())
    y = midprice_direction(ts, mid, 100)
    mid2 = mid.copy()
    mid2[:200] += 1000  # perturb rows 0..199
    y2 = midprice_direction(ts, mid2, 100)
    np.testing.assert_array_equal(y[200:], y2[200:])


def test_label_changes_when_future_changes():
    ts, mid = snaps([100, 101, 102])
    mid2 = mid.copy()
    mid2[1] = 99
    assert midprice_direction(ts, mid, 100)[0] != midprice_direction(ts, mid2, 100)[0]


def test_bad_prices_give_nan():
    ts, mid = snaps([100, 0, 101, np.nan, 102])
    r = forward_return_bps(ts, mid, 100)
    assert np.isnan(r[0]) and np.isnan(r[1]) and np.isnan(r[2]) and np.isnan(r[3])


def test_forward_return_bps():
    ts, mid = snaps([100.0, 100.01])
    assert forward_return_bps(ts, mid, 100)[0] == pytest.approx(1.0)


def test_tie_fraction():
    ts, mid = snaps([1, 1, 1, 2, 2])  # labelable: 4 rows, ties: rows 0,1,3
    assert tie_fraction(ts, mid, 100) == pytest.approx(0.75)


def test_input_validation():
    ts, mid = snaps([1, 2])
    with pytest.raises(ValueError):
        forward_midprice(ts, mid, 0)
    with pytest.raises(ValueError):
        forward_midprice(ts[::-1].copy(), mid, 100)


def test_slippage_uses_mid_strictly_before_fill_and_filters_dates():
    feats = pd.DataFrame({"recv_ts_ns": [0, 100, 200], "midprice": [100.0, 110.0, 120.0]})
    fills = pd.DataFrame({
        "recv_ts_ns": [100, 200, 150],
        "price": [100.01, 109.989, 111.0],
        "side": ["BUY", "SELL", "BUY"],
        "date": ["20260919", "20260919", "20260924"],
    })
    s = slippage_from_fills(fills, feats, allowed_dates={"20260919"})
    assert len(s) == 2  # test-day fill removed
    assert s.loc[0] == pytest.approx(1.0)        # vs mid 100 (ts 0), not 110
    assert s.loc[1] == pytest.approx(1.0, abs=1e-6)  # SELL 109.989 vs mid 110
