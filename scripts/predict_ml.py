#!/usr/bin/env python3
"""Phase 4 Session 5: precompute model predictions for every snapshot.

    python3 scripts/predict_ml.py

Loads the three trained models and writes, for each day,
data/ml/predictions/predictions_<date>.parquet with one row per snapshot, in
the same order as the feature file:

    recv_ts_ns, midprice_up_proba, regime, n_regimes, markout_bid_bps, markout_ask_bps

Every prediction at row t uses only that row's features (regime smoothing uses
rows <= t), so precomputing is equivalent to calling the models live, just
much faster. The backtester joins these when BacktestConfig.predictions_dir is
set. _meta.json records which days each model was trained on; backtest_ml.py
uses it to refuse in-sample evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from abyss.ml.dataset import ALL_DAYS  # noqa: E402
from abyss.ml.models.adverse import MarkoutEstimator  # noqa: E402
from abyss.ml.models.midprice import MidpriceDirectionPredictor  # noqa: E402
from abyss.ml.models.regime import VolatilityRegimeClassifier  # noqa: E402


def load_models(models_dir: Path):
    return (MidpriceDirectionPredictor.load(models_dir / "midprice"),
            VolatilityRegimeClassifier.load(models_dir / "regime"),
            MarkoutEstimator.load(models_dir / "adverse"))


def predict_day(df: pd.DataFrame, mid, reg, adv) -> pd.DataFrame:
    """Predictions for one day's snapshots, same row order as df."""
    if not df["recv_ts_ns"].is_monotonic_increasing:
        raise ValueError("feature rows must be in time order (regime smoothing is causal)")
    return pd.DataFrame({
        "recv_ts_ns": df["recv_ts_ns"].to_numpy(),
        "midprice_up_proba": mid.predict_proba(df).astype(np.float32),
        "regime": reg.predict_regime(df).astype(np.int8),
        "n_regimes": np.full(len(df), reg.n_components, dtype=np.int8),
        "markout_bid_bps": adv.predict_for_side(df, +1.0).astype(np.float32),
        "markout_ask_bps": adv.predict_for_side(df, -1.0).astype(np.float32),
    })


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-dir", type=Path, default=Path("data/features"))
    p.add_argument("--models-dir", type=Path, default=Path("data/ml/models"))
    p.add_argument("--out-dir", type=Path, default=Path("data/ml/predictions"))
    p.add_argument("--dates", nargs="+", default=list(ALL_DAYS))
    args = p.parse_args()

    mid, reg, adv = load_models(args.models_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_day = {}
    for d in args.dates:
        t0 = time.time()
        # read as-is (no sorting): the backtester joins row-for-row
        df = pd.read_parquet(args.features_dir / f"depth_trades_{d}.parquet")
        out = predict_day(df, mid, reg, adv)
        out.to_parquet(args.out_dir / f"predictions_{d}.parquet", index=False)
        per_day[d] = {
            "rows": len(out),
            "mean_up_proba": float(out["midprice_up_proba"].mean()),
            "regime_share": {reg.names[i]: float(np.mean(out["regime"] == i))
                             for i in range(reg.n_components)},
            "mean_markout_bid_bps": float(out["markout_bid_bps"].mean()),
            "mean_markout_ask_bps": float(out["markout_ask_bps"].mean()),
        }
        print(f"{d}: {len(out):>9,} rows  p_up {per_day[d]['mean_up_proba']:.3f}  "
              f"top regime {per_day[d]['regime_share'][reg.names[-1]]:5.1%}  "
              f"markout bid {per_day[d]['mean_markout_bid_bps']:+.3f} "
              f"ask {per_day[d]['mean_markout_ask_bps']:+.3f} bps  ({time.time() - t0:.1f}s)")

    meta = {
        "models": {
            "midprice": {"train_days": mid.metadata.get("train_days", [])},
            "regime": {"train_days": reg.metadata.get("train_days", [])},
            "adverse": {"train_days": adv.metadata.get("train_days", [])},
        },
        "regime_names": reg.names,
        "per_day": per_day,
    }
    (args.out_dir / "_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"-> {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
