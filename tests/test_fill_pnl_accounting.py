#!/usr/bin/env python3
"""Per-fill P&L must add up to the engine's per-day net P&L.

Phase 3's _attach_fill_pnl carried the position across days and ignored the
end-of-day open position, so the reported 6-day market_maker result was
-$5,817 while the engine's own accounting said -$9,500.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import pytest

import abyss.strategy.backtest as bt
from abyss.strategy.backtest import Backtest, BacktestConfig
from test_engine_real_schema import real_schema_df, T0, STEP

DATES = ["20260919", "20260920", "20260921"]


def _fake_day(date: str, config):
    """Trending day so the market maker ends with open inventory."""
    n = 3000
    seed = int(date)
    df = real_schema_df(n)
    drift = {"20260919": 0.5, "20260920": -0.5, "20260921": 1.0}[date]
    df["midprice"] = 84446.0 + np.random.default_rng(seed).normal(drift, 2.0, n).cumsum()
    rng = np.random.default_rng(seed + 1)
    m = 8000
    ts = np.sort(rng.integers(T0, T0 + n * STEP, m))
    trades = pd.DataFrame({
        "recv_ts_ns": ts,
        "price": np.interp(ts, df.recv_ts_ns, df.midprice) + rng.normal(0, 20, m),
        "qty": 0.004,
        "is_buyer_maker": rng.random(m) > 0.5,
    })
    return df, trades


@pytest.fixture
def result(monkeypatch):
    monkeypatch.setattr(bt, "_load_data_for_date", _fake_day)
    b = Backtest("market_maker", config=BacktestConfig(verbose=False))
    res = b.run(DATES)
    mids = {d: res.per_day_pnl[d]["final_mid"] for d in DATES}
    return b, res, b._attach_fill_pnl(res.fills, mids)


def test_some_day_ends_with_open_inventory(result):
    _, res, _ = result
    assert any(abs(res.per_day_pnl[d]["final_position"]) > 1e-9 for d in DATES)


def test_fill_pnl_sums_to_engine_net_per_day(result):
    _, res, f = result
    by_day = f.groupby("date")["fill_pnl_usd"].sum()
    for d in DATES:
        assert by_day[d] == pytest.approx(res.per_day_pnl[d]["net_usd"], abs=1e-6)


def test_net_equals_gross_minus_fees(result):
    _, res, _ = result
    for d in DATES:
        p = res.per_day_pnl[d]
        assert p["net_usd"] == pytest.approx(p["pnl_usd"] - p["fees_usd"])
        assert p["fees_usd"] > 0


def test_position_resets_each_day(result):
    """The first fill of a day can't realize P&L against the previous day's entry."""
    _, _, f = result
    for d in DATES:
        first = f[f.date == d].iloc[0]
        fee = first["notional"] * 2.0 / 10_000.0
        assert first["fill_pnl_usd"] == pytest.approx(-fee)


def test_fills_without_date_column_still_work():
    b = Backtest("market_maker", config=BacktestConfig(verbose=False))
    fills = pd.DataFrame({
        "recv_ts_ns": [1, 2], "side": ["BUY", "SELL"], "price": [100.0, 101.0],
        "qty": [1.0, 1.0], "notional": [100.0, 101.0], "is_maker": [True, True],
    })
    out = b._attach_fill_pnl(fills)
    assert out["fill_pnl_usd"].sum() == pytest.approx(1.0 - (100 + 101) * 2e-4)
