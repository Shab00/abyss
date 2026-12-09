"""Phase 4 Session 5: ML-driven market maker, and the "quote less" control.

MLMarketMaker is the Phase 3 market maker plus three decisions, each driven by
a precomputed prediction on the context (see scripts/predict_ml.py):

    regime      don't quote at all in the most volatile regime
    markout     quote a side only if the expected edge of a fill there,
                distance_from_mid_bps + predicted markout_bps - fee_bps,
                is at least min_edge_bps
    direction   shift both quotes by proba_skew_bps * (2p - 1): lean the
                way the mid is predicted to move. p is P(up | the mid moves),
                so it shifts prices; it never decides whether to quote.

Missing predictions (NaN / regime -1) fall back to plain market-maker
behaviour for that decision.

RandomSkipMarketMaker is the control: the same market maker, but each side is
skipped at random with probability skip_prob at every requote. Tuned to the
ML strategy's fill count, it answers "does the ML pick better moments, or does
it just trade less?" Trading less is enough to cut fees, so the ML strategy
only shows an edge if it also beats this control.
"""
from __future__ import annotations

import math

import numpy as np

from abyss.strategy.base import OrderSide
from abyss.strategy.context import StrategyContext
from abyss.strategy.registry import register
from abyss.strategy.strategies.market_maker import MarketMaker


@register("ml_market_maker")
class MLMarketMaker(MarketMaker):
    """Market maker gated and skewed by the Phase 4 models."""

    @classmethod
    def default_params(cls):
        return {
            **MarketMaker.default_params(),
            "min_edge_bps": 0.0,        # required expected edge per fill (tuned on the val day)
            "fee_bps": 2.0,             # maker fee charged by the backtest
            "proba_skew_bps": 1.0,      # max quote shift from the direction model
            "skip_top_regime": True,    # stand aside in the most volatile regime
        }

    def _in_top_regime(self, ctx: StrategyContext) -> bool:
        return (self.skip_top_regime and ctx.n_regimes > 0
                and ctx.regime == ctx.n_regimes - 1)

    def expected_edge_bps(self, ctx: StrategyContext, side: OrderSide, price: float) -> float:
        markout = ctx.markout_bid_bps if side == OrderSide.BUY else ctx.markout_ask_bps
        if not math.isfinite(markout):
            return float("inf")             # no prediction -> don't block
        distance = abs(ctx.midprice - price) / ctx.midprice * 1e4
        return distance + markout - self.fee_bps

    def _side_allowed(self, ctx: StrategyContext, side: OrderSide, price: float) -> bool:
        if self._in_top_regime(ctx):
            return False
        return self.expected_edge_bps(ctx, side, price) >= self.min_edge_bps

    def _extra_shift(self, ctx: StrategyContext) -> float:
        p = ctx.midprice_up_proba
        if not math.isfinite(p):
            return 0.0
        return ctx.midprice * self.proba_skew_bps / 1e4 * (2.0 * p - 1.0)

    def generate_orders(self, ctx: StrategyContext):
        # Regime can flip between requotes: pull both quotes immediately.
        if self._in_top_regime(ctx) and (self._bid_working or self._ask_working):
            from abyss.strategy.base import Cancel
            out = []
            if self._bid_working:
                out.append(Cancel("mm_bid"))
                self._bid_working = False
            if self._ask_working:
                out.append(Cancel("mm_ask"))
                self._ask_working = False
            self._last_quote_mid = ctx.midprice
            return out
        return super().generate_orders(ctx)


@register("ml_market_maker_no_regime")
class MLMarketMakerNoRegime(MLMarketMaker):
    """Same, without the regime gate. backtest_ml.py lets the val day choose."""

    @classmethod
    def default_params(cls):
        return {**MLMarketMaker.default_params(), "skip_top_regime": False}


@register("mm_random_skip")
class RandomSkipMarketMaker(MarketMaker):
    """Control: market maker that skips each side at random (no information)."""

    @classmethod
    def default_params(cls):
        return {**MarketMaker.default_params(), "skip_prob": 0.5, "seed": 0}

    def __init__(self, **params):
        super().__init__(**params)
        self._rng = np.random.default_rng(int(self.seed))
        self._roll_mid = 0.0
        self._decision = {OrderSide.BUY: True, OrderSide.SELL: True}

    def _side_allowed(self, ctx: StrategyContext, side: OrderSide, price: float) -> bool:
        # Roll once per price-move requote and hold the decision until the
        # next one. Re-rolling on every event would let a skipped side come
        # back almost at once, so fills wouldn't scale with skip_prob.
        moved = (abs(ctx.midprice - self._roll_mid) / self._roll_mid * 1e4
                 if self._roll_mid > 0 else float("inf"))
        if moved > self.requote_threshold_bps:
            self._roll_mid = ctx.midprice
            for sd in (OrderSide.BUY, OrderSide.SELL):
                self._decision[sd] = bool(self._rng.random() >= self.skip_prob)
        return self._decision[side]
