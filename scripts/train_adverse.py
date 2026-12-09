#!/usr/bin/env python3
"""Phase 4 Session 4: train the adverse-selection (markout) estimator.

    python3 scripts/train_adverse.py \\
        --fills data/backtest_reports/baseline_v3/fills_market_maker.parquet

Uses the market_maker fills from the fixed-engine baseline. Only TRAIN-day
fills are used for fitting (rounds chosen by early stopping: fit days 1-3,
stop on day 4; then refit on days 1-4). Day 5 fills are the held-out check.
Test-day fills are never read.

Produces data/ml/models/adverse/:
    model_{mean,q50,q10}.txt, metadata.json
    importance.csv, heldout_deciles.csv, report.json / report.txt

Checks:
    correlation   Pearson(pred mean, actual 5s markout) > 0.1 on held-out fills
    quantiles     q10 < q50 on >= 95% of held-out fills, and q10 coverage ~10%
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

from abyss.ml.dataset import load_day  # noqa: E402
from abyss.ml.models.adverse import MarkoutEstimator, build_markout_dataset  # noqa: E402

CORR_MIN = 0.10
LABEL = "markout_bps_5s"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fills", type=Path,
                   default=Path("data/backtest_reports/baseline_v3/fills_market_maker.parquet"))
    p.add_argument("--ml-dir", type=Path, default=Path("data/ml"))
    p.add_argument("--features-dir", type=Path, default=Path("data/features"))
    p.add_argument("--out-dir", type=Path, default=Path("data/ml/models/adverse"))
    args = p.parse_args()
    t0 = time.time()

    meta = json.loads((args.ml_dir / "labels_metadata.json").read_text())
    features = meta["feature_columns"]
    train_days = list(meta["config"]["train_days"])
    val_days = list(meta["config"]["val_days"])
    test_days = set(meta["config"]["test_days"])

    fills = pd.read_parquet(args.fills)
    fills["date"] = fills["date"].astype(str)
    use_days = train_days + val_days
    fills = fills[fills["date"].isin(use_days)]          # test-day fills never read
    assert not (set(fills["date"]) & test_days)
    feats = {d: load_day(args.features_dir, d) for d in use_days}
    data = build_markout_dataset(fills, feats, features)
    data = data[data[LABEL].notna()].reset_index(drop=True)
    print(f"markout rows: {len(data):,}  "
          + "  ".join(f"{d}:{(data.date == d).sum():,}" for d in use_days))
    print(f"mean 5s markout {data[LABEL].mean():+.3f} bps  "
          f"(negative = adverse selection on average)")

    train = data[data.date.isin(train_days)]
    heldout = data[data.date.isin(val_days)]

    # rounds: fit days 1-3, early-stop on day 4; refit on days 1-4
    inner_tr = train[train.date.isin(train_days[:-1])]
    inner_va = train[train.date == train_days[-1]]
    probe = MarkoutEstimator(features, LABEL).fit(inner_tr, inner_va)
    model = MarkoutEstimator(features, LABEL).fit(train, rounds=probe.rounds)
    print(f"rounds (early stop on {train_days[-1]}): {probe.rounds}")

    pred = model.predict(heldout)
    y = heldout[LABEL].to_numpy()
    corr = float(np.corrcoef(pred["mean"], y)[0, 1]) if len(y) > 2 else float("nan")
    spearman = float(pd.Series(pred["mean"].to_numpy()).corr(pd.Series(y), method="spearman"))
    q_order = float(np.mean(pred["q10"] < pred["q50"]))
    q10_cov = float(np.mean(y < pred["q10"]))
    corr_ok = corr > CORR_MIN
    q_ok = q_order >= 0.95 and 0.03 <= q10_cov <= 0.25
    print(f"\nheld-out {val_days[0]}: n={len(y):,}  corr {corr:+.3f}  spearman {spearman:+.3f}  "
          f"-> {'PASS' if corr_ok else 'FAIL'} (need > {CORR_MIN})")
    print(f"quantiles: q10<q50 on {q_order:.1%} of fills, actual below q10 {q10_cov:.1%} "
          f"(target ~10%) -> {'PASS' if q_ok else 'FAIL'}")

    dec = pd.DataFrame({"pred": pred["mean"].to_numpy(), "actual": y})
    dec["decile"] = pd.qcut(dec["pred"], 10, labels=False, duplicates="drop")
    dec = dec.groupby("decile").agg(n=("actual", "size"), mean_pred=("pred", "mean"),
                                    mean_actual=("actual", "mean")).reset_index()
    print("\nHeld-out by predicted decile (does a worse prediction mean a worse fill?):")
    print(dec.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    imp = model.feature_importance("mean")
    print("\nTop 15 features (gain share, mean model):")
    print(imp.head(15).to_string(float_format=lambda v: f"{v:.4f}"))

    model.save(args.out_dir, {"train_days": train_days, "heldout_day": val_days,
                              "fills_source": str(args.fills), "heldout_corr": corr})
    reloaded = MarkoutEstimator.load(args.out_dir)
    det_ok = bool(np.array_equal(reloaded.predict(heldout)["mean"].to_numpy(), pred["mean"].to_numpy()))
    imp.rename("gain_share").to_csv(args.out_dir / "importance.csv", header=True)
    dec.to_csv(args.out_dir / "heldout_deciles.csv", index=False)
    checks = {"correlation": {"pass": corr_ok, "pearson": corr, "spearman": spearman, "threshold": CORR_MIN},
              "quantiles": {"pass": q_ok, "q10_below_q50": q_order, "q10_coverage": q10_cov},
              "reload_identical": {"pass": det_ok}}
    report = {"n_rows": len(data), "mean_markout_bps": float(data[LABEL].mean()),
              "rounds": probe.rounds, "checks": checks, "runtime_sec": round(time.time() - t0, 1)}
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))
    summary = "\n".join(f"  {k:17} {'PASS' if v['pass'] else 'FAIL'}" for k, v in checks.items())
    (args.out_dir / "report.txt").write_text(dec.to_string(index=False) + "\n\n" + summary + "\n")
    print(f"\nSession 4 checks:\n{summary}\n-> {args.out_dir}/  ({report['runtime_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
