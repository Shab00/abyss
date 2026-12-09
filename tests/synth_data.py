"""Synthetic days shaped like data/features/depth_trades_YYYYMMDD.parquet.

Same 67 columns as the real files. The midprice moves in $0.01 ticks, mostly
not at all, and the next move leans in the direction of imbalance_bps, so a
model can find a weak, real signal (AUC ~0.55) and nothing else. Volatility
switches between calm and busy stretches so the regime model has something
to find. Used by the Phase 4 tests and the end-to-end dry run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAYS = ("20260919", "20260920", "20260921", "20260922", "20260923", "20260924")
STEP_NS = 100_000_000
DAY_NS = 86_400 * 1_000_000_000


def make_day(date: str, n: int = 20_000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    i = DAYS.index(date) if date in DAYS else 0
    rng = np.random.default_rng(seed * 100 + i)
    t0 = 590_000_000_000_000 + i * DAY_NS
    ts = t0 + np.arange(n, dtype=np.int64) * STEP_NS

    # calm / busy stretches (regimes)
    busy = (np.sin(np.arange(n) / 1500.0 + i) > 0.6).astype(float)
    p_move = 0.08 + 0.25 * busy
    # imbalance_bps: persistent (AR(1), ~5 s memory) like real book pressure
    e = rng.normal(0, 1, n)
    imb = np.empty(n)
    imb[0] = e[0]
    for k in range(1, n):
        imb[k] = 0.98 * imb[k - 1] + e[k]
    imb = imb / imb.std() * 60
    p_up = 1 / (1 + np.exp(-imb / 250.0))            # weak lean (AUC ~0.55-0.58)
    move = rng.random(n) < p_move
    up = rng.random(n) < p_up
    step = np.where(move, np.where(up, 0.01, -0.01), 0.0)
    step = np.r_[0.0, step[:-1]]                     # row t's imbalance drives t -> t+1
    mid = 84_000 + 300 * i + np.cumsum(step) * 300   # $3 moves, ~0.35 bps

    df = pd.DataFrame({"recv_ts_ns": ts, "midprice": mid})
    spread = np.full(n, 0.01)
    for lvl in range(1, 6):
        df[f"depth_l{lvl}_bid_price"] = mid - 0.005 - 0.01 * (lvl - 1)
        df[f"depth_l{lvl}_ask_price"] = mid + 0.005 + 0.01 * (lvl - 1)
        df[f"depth_l{lvl}_bid_vol"] = rng.gamma(2.0, 0.5, n)
        df[f"depth_l{lvl}_ask_vol"] = rng.gamma(2.0, 0.5, n)
    df["spread"] = spread
    df["spread_bps"] = spread / mid * 1e4
    df["imbalance_bps"] = imb
    df["microprice"] = mid
    df["bid_ask_ratio_l1"] = df["depth_l1_bid_vol"] / df["depth_l1_ask_vol"]
    df["timestamp_ns"] = 0.0
    tc = rng.poisson(1 + 4 * busy)
    df["trade_count"] = tc.astype(float)
    df["trade_volume"] = tc * 0.01
    df["buy_volume"] = df["trade_volume"] * rng.uniform(0, 1, n)
    df["sell_volume"] = df["trade_volume"] - df["buy_volume"]
    df["vwap"] = mid
    df["trade_imbalance"] = df["buy_volume"] - df["sell_volume"]
    df["effective_spread_mean"] = 0.01
    df["notional"] = df["trade_volume"] * mid
    ret = np.r_[0.0, np.diff(mid) / mid[:-1]]
    s = pd.Series(ret)
    df["vpin"] = (0.3 + 0.4 * busy + rng.normal(0, 0.05, n)).clip(0, 1)
    df.loc[:200, "vpin"] = np.nan                    # warm-up NaNs, like the real data
    df["cancel_intensity"] = rng.gamma(1 + 3 * busy, 0.05)
    for w in (5, 20, 60):
        df[f"cancel_intensity_{w}"] = df["cancel_intensity"].rolling(w, min_periods=1).mean()
    df["queue_position_bid"] = rng.uniform(0, 1, n)
    df["queue_position_bid_mean_60"] = df["queue_position_bid"].rolling(60, min_periods=1).mean()
    df["queue_position_ask"] = rng.uniform(0, 1, n)
    df["queue_position_ask_mean_60"] = df["queue_position_ask"].rolling(60, min_periods=1).mean()
    df["return_1"] = ret
    for w in (5, 20, 60):
        df[f"volatility_{w}"] = s.rolling(w, min_periods=2).std().fillna(0).to_numpy()
        df[f"spread_mean_{w}"] = pd.Series(spread).rolling(w, min_periods=1).mean().to_numpy()
        df[f"momentum_{w}"] = s.rolling(w, min_periods=1).sum().to_numpy()
        df[f"imbalance_mean_{w}"] = pd.Series(imb).rolling(w, min_periods=1).mean().to_numpy()
    for w in (600, 3000, 9000):
        df[f"volatility_long_{w}"] = s.rolling(w, min_periods=w).std().to_numpy()
        df[f"trade_volume_long_{w}"] = df["trade_volume"].rolling(w, min_periods=w).sum().to_numpy()
        df[f"trade_count_long_{w}"] = df["trade_count"].rolling(w, min_periods=w).sum().to_numpy()

    # trades: around the mid, enough to fill quotes 2-3 bps away
    m = n * 6
    tts = np.sort(rng.integers(ts[0], ts[-1], m))
    tmid = np.interp(tts, ts, mid)
    trades = pd.DataFrame({
        "recv_ts_ns": tts,
        "price": tmid + rng.normal(0, tmid * 4e-4),
        "qty": rng.choice([0.001, 0.005, 0.01, 0.02], m),
        "is_buyer_maker": rng.random(m) > 0.5,
    })
    return df, trades


def write_days(root: Path, n: int = 20_000, seed: int = 0) -> Path:
    """Write features (and trades as Parquet) for all six days under root."""
    feats = Path(root) / "features"
    feats.mkdir(parents=True, exist_ok=True)
    (Path(root) / "trades").mkdir(exist_ok=True)
    for d in DAYS:
        df, tr = make_day(d, n=n, seed=seed)
        df.to_parquet(feats / f"depth_trades_{d}.parquet", index=False)
        tr.to_parquet(Path(root) / "trades" / f"trades_{d}.parquet", index=False)
    return feats
