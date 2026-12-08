#!/usr/bin/env python3
"""Fill model: trade size is used up across resting orders; cancel/replace.

Phase 3 let every crossed resting order fill up to the FULL trade size, and
never cancelled anything, so a requoting market maker built up a grid of
stale orders that one small trade could fill many times over.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import pytest

from abyss.strategy import Engine, Strategy, register, get_strategy
from abyss.strategy.base import Order, OrderSide
from abyss.strategy.engine import EngineConfig, RiskLimits
from test_engine_real_schema import real_schema_df, T0, STEP

MID = 84446.0
LAT_NS = 10_000_000      # EngineConfig default latency 10 ms


@register("fill_model_scripted")
class Scripted(Strategy):
    """Emits the orders in `plan[i]` on the i-th book update, nothing else."""

    @classmethod
    def default_params(cls):
        return {"plan": {}}

    def __init__(self, **params):
        super().__init__(**params)
        self._n = -1
        self._pending: list = []

    def on_book_update(self, ctx):
        self._n += 1
        self._pending = list(self.plan.get(self._n, []))

    def generate_orders(self, ctx):
        out, self._pending = self._pending, []
        return out


def bid(price, qty=0.01, tag="", replace=False):
    return Order(OrderSide.BUY, price=price, qty=qty, tag=tag, replace=replace)


def trade_at(snapshot_idx, price, qty, offset_ns=LAT_NS + 1_000):
    return {"recv_ts_ns": T0 + snapshot_idx * STEP + offset_ns,
            "price": price, "qty": qty, "is_buyer_maker": True}


def run(plan, trades, consume=True, n=20):
    eng = Engine(get_strategy("fill_model_scripted", plan=plan),
                 config=EngineConfig(consume_trade_qty=consume),
                 limits=RiskLimits(max_daily_loss=1e9))
    res = eng.run(real_schema_df(n), pd.DataFrame(trades))
    return eng, res


# --- Trade size is used up --------------------------------------------------

def test_one_trade_cannot_fill_more_than_its_size():
    plan = {0: [bid(MID - 1), bid(MID - 2), bid(MID - 3)]}
    _, res = run(plan, [trade_at(5, MID - 10, 0.01)])
    assert res.fills["qty"].sum() == pytest.approx(0.01)
    assert len(res.fills) == 1


def test_best_price_fills_first():
    plan = {0: [bid(MID - 3), bid(MID - 1), bid(MID - 2)]}
    _, res = run(plan, [trade_at(5, MID - 10, 0.01)])
    assert res.fills["price"].iloc[0] == pytest.approx(MID - 1)


def test_time_priority_at_same_price():
    plan = {0: [bid(MID - 1, tag="first")], 1: [bid(MID - 1, tag="second")]}
    _, res = run(plan, [trade_at(5, MID - 10, 0.01)])
    assert list(res.fills["tag"]) == ["first"]


def test_trade_split_across_orders():
    plan = {0: [bid(MID - 1), bid(MID - 2)]}
    _, res = run(plan, [trade_at(5, MID - 10, 0.015)])
    assert list(res.fills["qty"].round(6)) == [0.01, 0.005]


def test_phase3_model_fills_every_crossed_order():
    plan = {0: [bid(MID - 1), bid(MID - 2), bid(MID - 3)]}
    _, res = run(plan, [trade_at(5, MID - 10, 0.01)], consume=False)
    assert len(res.fills) == 3
    assert res.fills["qty"].sum() == pytest.approx(0.03)


def test_uncrossed_orders_dont_use_up_the_trade():
    plan = {0: [bid(MID - 50), bid(MID - 1)]}    # trade at MID-10 crosses only MID-1
    _, res = run(plan, [trade_at(5, MID - 10, 0.01)])
    assert list(res.fills["price"]) == [pytest.approx(MID - 1)]


# --- Cancel / replace -------------------------------------------------------

def test_replace_cancels_previous_order_with_same_tag():
    plan = {0: [bid(MID - 1, tag="q")], 3: [bid(MID - 2, tag="q", replace=True)]}
    eng, res = run(plan, [trade_at(8, MID - 10, 0.05)])
    assert list(res.fills["price"]) == [pytest.approx(MID - 2)]
    assert res.total_cancels == 1
    assert len(eng.working_orders) == 0


def test_old_order_can_fill_until_cancel_arrives():
    """The cancel is subject to latency, like any order."""
    plan = {0: [bid(MID - 1, tag="q")], 3: [bid(MID - 2, tag="q", replace=True)]}
    # trade 5 ms after the replace is sent: the cancel hasn't arrived yet
    _, res = run(plan, [trade_at(3, MID - 10, 0.01, offset_ns=5_000_000)])
    assert list(res.fills["price"]) == [pytest.approx(MID - 1)]


def test_replace_only_touches_same_tag():
    plan = {0: [bid(MID - 1, tag="a")], 3: [bid(MID - 2, tag="b", replace=True)]}
    _, res = run(plan, [trade_at(8, MID - 10, 0.05)])
    assert sorted(res.fills["tag"]) == ["a", "b"]
    assert res.total_cancels == 0


def test_without_replace_orders_accumulate():
    plan = {0: [bid(MID - 1, tag="q")], 3: [bid(MID - 2, tag="q")]}
    eng, res = run(plan, [])
    assert len(eng.working_orders) == 2


def test_clamp_keeps_replace_flag():
    lim = RiskLimits(max_order_size=0.1)
    o = lim.clamp_order(bid(MID, qty=1.0, tag="q", replace=True))
    assert o.qty == 0.1 and o.tag == "q" and o.replace is True


# --- Market maker -----------------------------------------------------------

def _mm_run(replace_quotes: bool, consume: bool):
    import numpy as np
    n = 3000
    df = real_schema_df(n)
    df["midprice"] = MID + np.random.default_rng(2).normal(0, 2.0, n).cumsum()
    rng = np.random.default_rng(1)
    m = 9000
    ts = np.sort(rng.integers(T0, T0 + n * STEP, m))
    trades = pd.DataFrame({"recv_ts_ns": ts,
                           "price": np.interp(ts, df.recv_ts_ns, df.midprice) + rng.normal(0, 20, m),
                           "qty": 0.01, "is_buyer_maker": rng.random(m) > 0.5})
    eng = Engine(get_strategy("market_maker", replace_quotes=replace_quotes),
                 config=EngineConfig(consume_trade_qty=consume),
                 limits=RiskLimits(max_daily_loss=1e9))
    return eng, eng.run(df, trades)


def test_market_maker_keeps_at_most_one_quote_per_side():
    eng, res = _mm_run(replace_quotes=True, consume=True)
    live = [w for w in eng.working_orders if w.cancel_ts_ns is None]
    assert len(live) <= 2
    assert res.total_cancels > 0


def test_market_maker_fills_never_exceed_trade_size():
    _, res = _mm_run(replace_quotes=True, consume=True)
    per_trade = res.fills.groupby("recv_ts_ns")["qty"].sum()
    assert (per_trade <= 0.01 + 1e-12).all()


def test_market_maker_phase3_mode_overfills_trades():
    """Documents the old bug: one 0.01 trade filling several stale quotes."""
    _, res = _mm_run(replace_quotes=False, consume=False)
    per_trade = res.fills.groupby("recv_ts_ns")["qty"].sum()
    assert per_trade.max() > 0.01 + 1e-9
