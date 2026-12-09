#!/usr/bin/env python3
"""Session 5: ML market maker, control, Cancel, prediction plumbing, ML checks."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import pytest

from abyss.ml.checks import (
    centered_rolling_canary, check_out_of_sample, check_prediction_causality,
)
from abyss.strategy import Engine, get_strategy
from abyss.strategy.backtest import BacktestConfig, _attach_predictions
from abyss.strategy.base import Cancel, Order, OrderSide
from abyss.strategy.engine import EngineConfig, RiskLimits
from test_engine_real_schema import real_schema_df, T0, STEP
from test_strategies import make_ctx

GATES_OFF = dict(skip_top_regime=False, proba_skew_bps=0.0, min_edge_bps=-1e9)


def orders_of(strat, ctx):
    return [(o.side, round(o.price, 6), o.qty, o.tag) if isinstance(o, Order) else ("CANCEL", o.tag)
            for o in strat.generate_orders(ctx)]


def ml_ctx(**kw):
    base = dict(midprice_up_proba=0.5, regime=1, n_regimes=4,
                markout_bid_bps=0.0, markout_ask_bps=0.0)
    return make_ctx(**{**base, **kw})


# --- ML market maker --------------------------------------------------------

def test_gates_off_matches_plain_market_maker():
    mm, ml = get_strategy("market_maker"), get_strategy("ml_market_maker", **GATES_OFF)
    rng = np.random.default_rng(0)
    mid = 84000.0
    for i in range(2000):
        mid *= 1 + rng.normal(0, 1e-4)
        pos = float(rng.choice([0.0, 0.4, -0.7, 1.0, -1.02]))
        c = ml_ctx(midprice=mid, position=pos, regime=int(rng.integers(0, 4)),
                   markout_bid_bps=float(rng.normal()), markout_ask_bps=float(rng.normal()),
                   midprice_up_proba=float(rng.uniform()))
        assert orders_of(mm, c) == orders_of(ml, c)


def test_top_regime_quotes_nothing_and_cancels_working():
    s = get_strategy("ml_market_maker")
    assert len(orders_of(s, ml_ctx(regime=1))) == 2          # quotes both sides
    out = orders_of(s, ml_ctx(regime=3))                      # EXTREME
    assert sorted(out) == [("CANCEL", "mm_ask"), ("CANCEL", "mm_bid")]
    assert orders_of(s, ml_ctx(regime=3, midprice=84100.0)) == []


def test_no_regime_variant_ignores_regime():
    s = get_strategy("ml_market_maker_no_regime")
    assert len(orders_of(s, ml_ctx(regime=3))) == 2


def test_markout_gate_blocks_only_the_bad_side():
    s = get_strategy("ml_market_maker", proba_skew_bps=0.0, min_edge_bps=0.0)
    out = orders_of(s, ml_ctx(markout_bid_bps=-0.5, markout_ask_bps=+0.3))
    assert [o[0] for o in out] == [OrderSide.SELL]


def test_markout_gate_cancels_a_working_side_when_it_turns_bad():
    s = get_strategy("ml_market_maker", proba_skew_bps=0.0, min_edge_bps=0.0)
    orders_of(s, ml_ctx())                                     # both quoted
    out = orders_of(s, ml_ctx(midprice=84100.0, markout_bid_bps=-1.0))
    assert ("CANCEL", "mm_bid") in out and any(o[0] == OrderSide.SELL for o in out)


def test_expected_edge_formula():
    s = get_strategy("ml_market_maker", fee_bps=2.0)
    c = ml_ctx(markout_bid_bps=-0.3)
    bid = 84000.0 * (1 - 2.5e-4)                               # 2.5 bps from mid
    assert s.expected_edge_bps(c, OrderSide.BUY, bid) == pytest.approx(2.5 - 0.3 - 2.0)


def test_missing_predictions_fall_back_to_market_maker():
    mm, ml = get_strategy("market_maker"), get_strategy("ml_market_maker")
    c = make_ctx()                    # context defaults: NaN predictions, regime -1
    assert math.isnan(c.midprice_up_proba) and c.regime == -1
    assert orders_of(mm, c) == orders_of(ml, c)


def test_direction_skew_shifts_both_quotes():
    up = orders_of(get_strategy("ml_market_maker", proba_skew_bps=1.0, min_edge_bps=-1e9),
                   ml_ctx(midprice_up_proba=0.8))
    flat = orders_of(get_strategy("ml_market_maker", proba_skew_bps=1.0, min_edge_bps=-1e9),
                     ml_ctx(midprice_up_proba=0.5))
    shift = 84000.0 * 1e-4 * 0.6
    for a, b in zip(up, flat):
        assert a[1] == pytest.approx(b[1] + shift)


# --- control ----------------------------------------------------------------

def test_control_skip_zero_is_plain_market_maker():
    mm, ctl = get_strategy("market_maker"), get_strategy("mm_random_skip", skip_prob=0.0)
    for mid in (84000.0, 84010.0, 84020.0):
        c = make_ctx(midprice=mid)
        assert orders_of(mm, c) == orders_of(ctl, c)


def test_control_skip_one_never_quotes():
    ctl = get_strategy("mm_random_skip", skip_prob=1.0)
    for mid in (84000.0, 84010.0, 84020.0):
        assert [o for o in orders_of(ctl, make_ctx(midprice=mid)) if o[0] != "CANCEL"] == []


def test_control_decision_holds_until_next_requote():
    ctl = get_strategy("mm_random_skip", skip_prob=0.5, seed=3)
    first = orders_of(ctl, make_ctx(midprice=84000.0))
    for _ in range(20):          # no price move -> same decision, nothing new
        again = orders_of(ctl, make_ctx(midprice=84000.0))
        assert all(o[0] != "CANCEL" for o in again)
        if first:
            assert again == []


def test_control_deterministic_by_seed():
    a, b = (get_strategy("mm_random_skip", skip_prob=0.5, seed=7) for _ in range(2))
    for i in range(50):
        c = make_ctx(midprice=84000.0 + 10 * i)
        assert orders_of(a, c) == orders_of(b, c)


# --- engine Cancel ----------------------------------------------------------

def test_engine_cancel_removes_order_after_latency():
    from test_fill_model import Scripted, bid, trade_at, MID   # noqa: F401  (registers strategy)
    plan = {0: [bid(MID - 1, tag="q")], 3: [Cancel("q")]}
    eng = Engine(get_strategy("fill_model_scripted", plan=plan),
                 config=EngineConfig(), limits=RiskLimits(max_daily_loss=1e9))
    res = eng.run(real_schema_df(20), pd.DataFrame([trade_at(8, MID - 10, 0.05)]))
    assert len(res.fills) == 0 and res.total_cancels == 1


# --- prediction plumbing ----------------------------------------------------

def _preds_for(df, **cols):
    out = pd.DataFrame({"recv_ts_ns": df["recv_ts_ns"].to_numpy()})
    for k, v in cols.items():
        out[k] = v
    return out


def test_attach_predictions_reaches_context(tmp_path):
    df = real_schema_df(50)
    _preds_for(df, midprice_up_proba=0.7, regime=2, n_regimes=4,
               markout_bid_bps=-0.4, markout_ask_bps=0.2).to_parquet(tmp_path / "predictions_d.parquet")
    out = _attach_predictions(df, "d", BacktestConfig(predictions_dir=tmp_path))
    from test_engine_real_schema import Recorder  # noqa: F401
    strat = get_strategy("engine_test_recorder")
    Engine(strat).run(out, pd.DataFrame(columns=["recv_ts_ns", "price", "qty", "is_buyer_maker"]))
    c = strat.book[10]
    assert (c.midprice_up_proba, c.regime, c.n_regimes) == (pytest.approx(0.7), 2, 4)
    assert c.markout_bid_bps == pytest.approx(-0.4)


def test_attach_predictions_refuses_misaligned_rows(tmp_path):
    df = real_schema_df(50)
    p = _preds_for(df, midprice_up_proba=0.5)
    p.iloc[::-1].reset_index(drop=True).to_parquet(tmp_path / "predictions_d.parquet")
    with pytest.raises(ValueError):
        _attach_predictions(df, "d", BacktestConfig(predictions_dir=tmp_path))


def test_no_predictions_dir_is_a_no_op():
    df = real_schema_df(10)
    assert _attach_predictions(df, "d", BacktestConfig()) is df


# --- ML lookahead checks ----------------------------------------------------

def test_causality_check_catches_centered_window_only():
    df = real_schema_df(400)
    df["imbalance_bps"] = np.random.default_rng(0).normal(0, 50, 400)
    causal = lambda d: pd.DataFrame({"recv_ts_ns": d["recv_ts_ns"],          # noqa: E731
                                     "x": d["imbalance_bps"].rolling(21, min_periods=1).mean()})
    assert not check_prediction_causality(causal, df).detected
    assert check_prediction_causality(centered_rolling_canary, df).detected


def test_out_of_sample_check():
    meta = {"models": {"a": {"train_days": ["d1", "d2"]}, "b": {"train_days": ["d1"]}}}
    assert not check_out_of_sample(meta, ["d5", "d6"]).detected
    assert check_out_of_sample(meta, ["d2"]).detected
    assert check_out_of_sample({"models": {"a": {}}}, ["d6"]).detected   # can't prove it
