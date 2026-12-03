"""Label construction for Phase 4 models.

Rules (all labels):
    * Labels are strictly forward-looking: the label at row t uses only data
      at times >= t + horizon. Features at row t use data <= t. The two never
      overlap for horizon > 0.
    * Labels are computed WITHIN one day. A row whose horizon runs past the
      last snapshot of the day gets NaN, never a value from the next day.
    * NaN means "no valid label" and the row is dropped before training.

Timestamps are int64 nanoseconds (recv_ts_ns), sorted ascending.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

NS_PER_MS = 1_000_000

TiePolicy = Literal["drop", "down"]


def _check_inputs(ts_ns: np.ndarray, midprice: np.ndarray, horizon_ms: float) -> None:
    if horizon_ms <= 0:
        raise ValueError(f"horizon_ms must be > 0 (got {horizon_ms})")
    if len(ts_ns) != len(midprice):
        raise ValueError("ts_ns and midprice must have the same length")
    if len(ts_ns) > 1 and np.any(np.diff(ts_ns) < 0):
        raise ValueError("ts_ns must be sorted ascending")


def forward_index(ts_ns: np.ndarray, horizon_ms: float) -> np.ndarray:
    """Index of the first row with ts >= ts[i] + horizon. len(ts) if none."""
    ts_ns = np.asarray(ts_ns, dtype=np.int64)
    target = ts_ns + np.int64(round(horizon_ms * NS_PER_MS))
    return np.searchsorted(ts_ns, target, side="left")


def forward_midprice(
    ts_ns: np.ndarray, midprice: np.ndarray, horizon_ms: float
) -> np.ndarray:
    """Midprice at the first snapshot at or after t + horizon. NaN past end of day."""
    ts_ns = np.asarray(ts_ns, dtype=np.int64)
    midprice = np.asarray(midprice, dtype=np.float64)
    _check_inputs(ts_ns, midprice, horizon_ms)

    idx = forward_index(ts_ns, horizon_ms)
    out = np.full(len(ts_ns), np.nan)
    valid = idx < len(ts_ns)
    out[valid] = midprice[idx[valid]]
    # Bad prices (0 / NaN) at either end -> no label
    bad_now = ~np.isfinite(midprice) | (midprice <= 0)
    out[bad_now] = np.nan
    out[~np.isfinite(out) | (out <= 0)] = np.nan
    return out


def forward_return_bps(
    ts_ns: np.ndarray, midprice: np.ndarray, horizon_ms: float
) -> np.ndarray:
    """Continuous forward midprice return in basis points (diagnostic label)."""
    midprice = np.asarray(midprice, dtype=np.float64)
    fwd = forward_midprice(ts_ns, midprice, horizon_ms)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (fwd / midprice - 1.0) * 10_000.0


def midprice_direction(
    ts_ns: np.ndarray,
    midprice: np.ndarray,
    horizon_ms: float,
    tie_policy: TiePolicy = "drop",
    tie_eps_bps: float = 0.0,
) -> np.ndarray:
    """Binary direction label: 1.0 = up, 0.0 = down, NaN = no label.

    tie_policy:
        "drop" — unchanged midprice (|ret| <= tie_eps_bps) -> NaN (recommended;
                 at 100ms most rows are ties and would swamp the "down" class)
        "down" — ties count as 0 ("not up")
    """
    if tie_policy not in ("drop", "down"):
        raise ValueError(f"unknown tie_policy {tie_policy!r}")
    ret = forward_return_bps(ts_ns, midprice, horizon_ms)
    out = np.where(ret > tie_eps_bps, 1.0, 0.0)
    tie = np.abs(ret) <= tie_eps_bps
    if tie_policy == "drop":
        out[tie] = np.nan
    out[~np.isfinite(ret)] = np.nan
    return out


def tie_fraction(
    ts_ns: np.ndarray, midprice: np.ndarray, horizon_ms: float, tie_eps_bps: float = 0.0
) -> float:
    """Share of labelable rows whose midprice did not move over the horizon."""
    ret = forward_return_bps(ts_ns, midprice, horizon_ms)
    finite = np.isfinite(ret)
    if not finite.any():
        return float("nan")
    return float(np.mean(np.abs(ret[finite]) <= tie_eps_bps))


# ---------------------------------------------------------------------------
# Inputs for later sessions
# ---------------------------------------------------------------------------

REGIME_FEATURES = ("volatility_60", "spread_bps", "vpin", "cancel_intensity")


def volatility_regime_features(features: pd.DataFrame) -> pd.DataFrame:
    """Columns the Session 3 GMM is fitted on. Missing columns are reported, not invented."""
    missing = [c for c in REGIME_FEATURES if c not in features.columns]
    if missing:
        raise KeyError(f"regime features missing from feature table: {missing}")
    return features[list(REGIME_FEATURES)].astype(float)


def slippage_from_fills(
    fills: pd.DataFrame,
    features: pd.DataFrame,
    allowed_dates: set[str] | None = None,
) -> pd.Series:
    """Realized slippage per fill in bps vs the last midprice strictly before the fill.

    Positive = worse than mid (paid up on a BUY, sold below on a SELL).

    allowed_dates: restrict to training days. Phase 3 backtest fills cover all
    six days, so passing the full fill set without this leaks the test day into
    the Session 4 slippage model.
    """
    f = fills.copy()
    if allowed_dates is not None:
        if "date" not in f.columns:
            raise KeyError("fills need a 'date' column to filter by allowed_dates")
        f = f[f["date"].astype(str).isin(allowed_dates)]
    f = f.sort_values("recv_ts_ns")
    mids = features[["recv_ts_ns", "midprice"]].sort_values("recv_ts_ns")
    merged = pd.merge_asof(
        f, mids, on="recv_ts_ns", direction="backward", allow_exact_matches=False
    )
    sign = np.where(merged["side"].str.upper() == "BUY", 1.0, -1.0)
    slip = sign * (merged["price"] / merged["midprice"] - 1.0) * 10_000.0
    return pd.Series(slip.values, index=f.index, name="slippage_bps")
