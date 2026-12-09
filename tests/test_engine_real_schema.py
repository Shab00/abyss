#!/usr/bin/env python3
"""Engine on a frame shaped like the real feature Parquet.

The real depth_trades_YYYYMMDD.parquet has flat depth_l{1..5}_{bid,ask}_{price,vol}
columns and NO bid_depth/ask_depth list columns. The older engine tests use
list-column fixtures, which is how "depth never reaches strategies" went
unnoticed. These tests use the real schema only.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from abyss.strategy import Engine, Strategy, register
from abyss.strategy.engine import TRADE_WINDOW_SNAPSHOTS

T0 = 590_000_000_000_000          # uptime-style clock, like the real data
STEP = 100_000_000                # 100 ms


def real_schema_df(n: int = 200) -> pd.DataFrame:
    """Columns/naming copied from a real row of depth_trades_20260924.parquet."""
    rng = np.random.default_rng(0)
    mid = 84446.0
    rows = {
        "recv_ts_ns": T0 + np.arange(n, dtype=np.int64) * STEP,
        "midprice": np.full(n, mid),
        "spread": np.full(n, 0.01),
        "spread_bps": np.full(n, 0.0012),
        "imbalance_bps": rng.normal(0, 50, n),
        "microprice": np.full(n, mid),
        "timestamp_ns": np.zeros(n),
        "trade_count": rng.integers(0, 4, n).astype(float),
        "trade_imbalance": rng.normal(0, 0.01, n),
        "imbalance_mean_60": np.linspace(-90, 90, n),
        "vpin": np.full(n, np.nan),
        "volatility_60": np.full(n, 6e-6),
        "trade_count_long_600": np.full(n, 2230.0),   # must NOT feed trade_count_60
    }
    for lvl in range(1, 6):
        rows[f"depth_l{lvl}_bid_price"] = np.full(n, mid - 0.005 - 0.01 * (lvl - 1))
        rows[f"depth_l{lvl}_ask_price"] = np.full(n, mid + 0.005 + 0.01 * (lvl - 1))
        rows[f"depth_l{lvl}_bid_vol"] = np.full(n, 0.5 * lvl)
        rows[f"depth_l{lvl}_ask_vol"] = np.full(n, 1.0 * lvl)
    df = pd.DataFrame(rows)
    assert "bid_depth" not in df.columns and "ask_depth" not in df.columns
    return df


def trades_df(times_idx=(50, 120)) -> pd.DataFrame:
    return pd.DataFrame([
        {"recv_ts_ns": T0 + i * STEP + 1, "price": 84446.0, "qty": 0.01,
         "is_buyer_maker": bool(k % 2)}
        for k, i in enumerate(times_idx)
    ])


@register("engine_test_recorder")
class Recorder(Strategy):
    """Records every context it sees; never trades."""

    def __init__(self, **params):
        super().__init__(**params)
        self.book: list = []      # contexts from on_book_update
        self.trades: list = []    # contexts from on_trade

    def on_book_update(self, ctx):
        self.book.append(ctx)

    def on_trade(self, ctx, trade):
        self.trades.append(ctx)

    def generate_orders(self, ctx):
        return []


def run_recorder(df=None, trades=None) -> Recorder:
    df = real_schema_df() if df is None else df
    trades = trades_df() if trades is None else trades
    strat = Recorder()
    Engine(strat).run(df, trades)
    return strat


# --- Depth ------------------------------------------------------------------

def test_depth_reaches_strategy_from_flat_columns():
    strat = run_recorder()
    ctx = strat.book[10]
    assert ctx.best_bid() == pytest.approx(84445.995)
    assert ctx.best_ask() == pytest.approx(84446.005)
    assert len(ctx.bid_depth) == 5 and len(ctx.ask_depth) == 5
    assert ctx.depth_at("bid", 1) == pytest.approx(0.5)
    assert ctx.depth_at("bid", 5) == pytest.approx(0.5 * (1 + 2 + 3 + 4 + 5))
    assert ctx.depth_at("ask", 5) == pytest.approx(1.0 * (1 + 2 + 3 + 4 + 5))
    # bids descend, asks ascend
    assert [p for p, _ in ctx.bid_depth] == sorted([p for p, _ in ctx.bid_depth], reverse=True)
    assert [p for p, _ in ctx.ask_depth] == sorted([p for p, _ in ctx.ask_depth])


def test_missing_or_empty_levels_are_skipped():
    df = real_schema_df()
    df.loc[:, "depth_l4_bid_price"] = np.nan
    df.loc[:, "depth_l5_bid_vol"] = 0.0
    ctx = run_recorder(df).book[10]
    assert len(ctx.bid_depth) == 3
    assert len(ctx.ask_depth) == 5


def test_list_columns_still_win_when_present():
    """Old fixtures with bid_depth lists keep their behaviour."""
    df = real_schema_df(20)
    df["bid_depth"] = [[(1.0, 9.0)]] * len(df)
    df["ask_depth"] = [[(2.0, 9.0)]] * len(df)
    ctx = run_recorder(df, trades_df((5,))).book[3]
    assert ctx.best_bid() == 1.0 and ctx.best_ask() == 2.0


# --- Features ---------------------------------------------------------------

def test_imbalance_mean_60_passed_through():
    df = real_schema_df()
    strat = run_recorder(df)
    for i in (0, 77, 199):
        assert strat.book[i].imbalance_mean_60 == pytest.approx(df["imbalance_mean_60"].iloc[i])


def test_trade_count_60_is_trailing_60_snapshot_sum():
    df = real_schema_df()
    strat = run_recorder(df)
    tc = df["trade_count"].to_numpy()
    for i in (0, 10, 59, 60, 150, 199):
        expected = tc[max(0, i - TRADE_WINDOW_SNAPSHOTS + 1): i + 1].sum()
        assert strat.book[i].trade_count_60 == pytest.approx(expected)
    # and it is NOT the 600-window long feature
    assert strat.book[150].trade_count_60 != 2230.0


def test_trade_imbalance_60_is_trailing_60_snapshot_sum():
    df = real_schema_df()
    strat = run_recorder(df)
    ti = df["trade_imbalance"].to_numpy()
    i = 150
    assert strat.book[i].trade_imbalance_60 == pytest.approx(ti[i - 59: i + 1].sum())


def test_trade_windows_do_not_look_ahead():
    """Changing rows after i must not change the value at i."""
    df = real_schema_df()
    a = run_recorder(df).book[100]
    df2 = df.copy()
    df2.loc[101:, "trade_count"] = 1000.0
    df2.loc[101:, "trade_imbalance"] = 1000.0
    b = run_recorder(df2).book[100]
    assert a.trade_count_60 == b.trade_count_60
    assert a.trade_imbalance_60 == b.trade_imbalance_60


# --- Time since last trade --------------------------------------------------

def test_time_since_last_trade():
    strat = run_recorder()           # trades just after snapshots 50 and 120
    assert math.isnan(strat.book[10].time_since_last_trade_sec)   # no trade yet
    assert strat.trades[0].time_since_last_trade_sec == 0.0       # at the trade
    # snapshot 60 is 10 snapshots (1.0 s) after the trade at snapshot 50 (+1 ns)
    assert strat.book[60].time_since_last_trade_sec == pytest.approx(1.0, abs=1e-6)
    assert strat.book[119].time_since_last_trade_sec == pytest.approx(6.9, abs=1e-6)
    assert strat.book[130].time_since_last_trade_sec == pytest.approx(1.0, abs=1e-6)


def test_time_since_last_trade_never_negative_or_future():
    strat = run_recorder()
    vals = [c.time_since_last_trade_sec for c in strat.book]
    finite = [v for v in vals if not math.isnan(v)]
    assert all(v >= 0 for v in finite)
    # before the first trade every value is NaN (no peeking at future trades)
    assert all(math.isnan(v) for v in vals[:51])


# --- Strategies on real schema ----------------------------------------------

def test_vwap_sees_volume_on_real_schema():
    """VWAP's volume proxy was always 0 on real data, so it only ever force-finished."""
    from abyss.strategy import get_strategy
    df = real_schema_df(400)
    strat = get_strategy("vwap", target_size=0.05, duration_seconds=1800.0)
    res = Engine(strat).run(df, trades_df((50,)))
    tags = set(res.fills["tag"]) if len(res.fills) else set()
    assert "vwap_slice" in tags
    assert "vwap_finish" not in tags


@pytest.mark.parametrize("name", ["market_maker", "mean_reversion", "momentum",
                                  "twap", "vwap", "spread_capture", "iceberg",
                                  "ml_market_maker", "ml_market_maker_no_regime", "mm_random_skip"])
def test_every_strategy_runs_on_real_schema(name):
    from abyss.strategy import get_strategy
    res = Engine(get_strategy(name)).run(real_schema_df(300), trades_df((50, 120, 250)))
    assert res.strategy_name == name
