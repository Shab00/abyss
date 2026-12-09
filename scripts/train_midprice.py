#!/usr/bin/env python3
"""Phase 4 Session 2: train and evaluate the midprice direction model.

    python3 scripts/train_midprice.py

Needs Session 1 output (data/ml/{train,val,test}.parquet + labels_metadata.json).
The test day is NOT read here.

Produces data/ml/models/midprice/:
    model.txt, metadata.json      final model (days 1-4) + everything below
    cv_folds.csv                  walk-forward results, 4 folds
    importance.csv                gain importance, all features
    calibration_val.csv           predicted vs observed on day 5
    report.json / report.txt      checkpoint summary

Checks (each printed PASS/FAIL):
    walk-forward   all 4 folds AUC in [0.52, 0.60]; AUC > 0.65 flags leakage
    determinism    retrain same seed -> identical predictions; save/load ->
                   identical predictions; train/val hashes match Session 1
    latency        1000 sequential single-row predictions, p50 < 100 us
    pruning        top-20 model's AUC edge >= 90% of the full model's edge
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

from abyss.ml.dataset import frame_hash  # noqa: E402
from abyss.ml.eval import (  # noqa: E402
    auc_edge, calibration_table, feature_importance_report, folds_table,
    latency_benchmark, predictions_identical,
)
from abyss.ml.models.midprice import (  # noqa: E402
    LABEL, MidpriceDirectionPredictor, evaluate, walk_forward_cv,
)

AUC_RANGE = (0.52, 0.60)
AUC_LEAK = 0.65
LATENCY_US = 100.0
PRUNE_TOP = 20
PRUNE_KEEP = 0.90


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ml-dir", type=Path, default=Path("data/ml"))
    p.add_argument("--out-dir", type=Path, default=Path("data/ml/models/midprice"))
    args = p.parse_args()
    t_start = time.time()

    meta = json.loads((args.ml_dir / "labels_metadata.json").read_text())
    features = meta["feature_columns"]
    train = pd.read_parquet(args.ml_dir / "train.parquet")
    val = pd.read_parquet(args.ml_dir / "val.parquet")
    train_days = tuple(meta["config"]["train_days"])
    val_days = tuple(meta["config"]["val_days"])
    checks: dict[str, dict] = {}

    # --- data hashes match Session 1 ---------------------------------------
    hashes = {"train": frame_hash(train, features), "val": frame_hash(val, features)}
    hash_ok = all(hashes[k] == meta["splits"][k]["hash"] for k in hashes)
    checks["data_hash"] = {"pass": hash_ok, "hashes": hashes,
                           "expected": {k: meta["splits"][k]["hash"] for k in hashes}}
    print(f"data hashes match Session 1: {'PASS' if hash_ok else 'FAIL'}")

    # --- walk-forward CV over days 1-5 --------------------------------------
    trainval = pd.concat([train, val], ignore_index=True)
    cv_days = train_days + val_days
    folds = walk_forward_cv(trainval, cv_days, features)
    cv = folds_table(folds)
    print("\nWalk-forward CV (expanding window):")
    print(cv.to_string(index=False))
    aucs = [f.auc for f in folds]
    wf_ok = all(AUC_RANGE[0] <= a <= AUC_RANGE[1] for a in aucs)
    leak = any(a > AUC_LEAK for a in aucs)
    checks["walk_forward"] = {"pass": wf_ok and not leak, "aucs": aucs,
                              "range": AUC_RANGE, "leak_suspected": leak,
                              "mean_auc": float(np.mean(aucs))}
    print(f"walk-forward AUC in {AUC_RANGE}: {'PASS' if wf_ok else 'FAIL'}"
          + ("   !! AUC > 0.65: check for leakage before trusting this" if leak else ""))

    # --- final model: days 1-4, rounds from folds whose val day is in 1-4 ---
    inner = [f.best_iteration for f in folds if f.val_day in train_days]
    rounds = int(np.median(inner)) if inner else 200
    final = MidpriceDirectionPredictor(features).fit(train, num_boost_round=rounds)
    p_val = final.predict_proba(val)
    val_eval = evaluate(val[LABEL].to_numpy(), p_val)
    print(f"\nFinal model: days {train_days[0]}-{train_days[-1]}, {rounds} rounds "
          f"(median of folds {[f.fold for f in folds if f.val_day in train_days]})")
    print(f"Holdout day {val_days[0]}: AUC {val_eval['auc']:.4f}  "
          f"logloss {val_eval['logloss']:.4f}  acc {val_eval['accuracy']:.4f}")

    # --- determinism ---------------------------------------------------------
    again = MidpriceDirectionPredictor(features).fit(train, num_boost_round=rounds)
    same_seed = predictions_identical(p_val, again.predict_proba(val))
    extra = {
        "train_days": list(train_days), "holdout_day": list(val_days),
        "horizon_ms": meta["config"]["horizon_ms"], "tie_policy": meta["config"]["tie_policy"],
        "data_hashes": hashes, "cv_aucs": aucs, "holdout_auc": val_eval["auc"],
        "num_boost_round": rounds,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    final.save(args.out_dir, extra)
    reloaded = MidpriceDirectionPredictor.load(args.out_dir)
    reload_ok = predictions_identical(p_val, reloaded.predict_proba(val))
    det_ok = same_seed and reload_ok and hash_ok
    checks["determinism"] = {"pass": det_ok, "same_seed_identical": same_seed,
                             "reload_identical": reload_ok, "data_hash_match": hash_ok}
    print(f"\ndeterminism: same seed {'identical' if same_seed else 'DIFFERENT'}, "
          f"reload {'identical' if reload_ok else 'DIFFERENT'} -> {'PASS' if det_ok else 'FAIL'}")

    # --- latency ------------------------------------------------------------
    rows = val[features].to_numpy(dtype=np.float32)[:2000]
    lat = latency_benchmark(reloaded.predict_one, rows, n=1000)
    lat_ok = lat["p50_us"] < LATENCY_US
    checks["latency"] = {"pass": lat_ok, **lat, "target_us": LATENCY_US}
    print(f"latency (1000 single-row): p50 {lat['p50_us']:.1f}us  p99 {lat['p99_us']:.1f}us  "
          f"mean {lat['mean_us']:.1f}us -> {'PASS' if lat_ok else 'FAIL'}")

    # --- importance + pruning ----------------------------------------------
    imp = final.feature_importance("gain")
    imp.rename("gain_share").to_csv(args.out_dir / "importance.csv", header=True)
    print("\nTop 20 features (gain share):")
    print(feature_importance_report(imp, PRUNE_TOP).to_string(float_format=lambda v: f"{v:.4f}"))
    top = list(imp.index[:PRUNE_TOP])
    pruned = MidpriceDirectionPredictor(top).fit(train, num_boost_round=rounds)
    auc_pruned = evaluate(val[LABEL].to_numpy(), pruned.predict_proba(val))["auc"]
    full_edge, pruned_edge = auc_edge(val_eval["auc"]), auc_edge(auc_pruned)
    prune_ok = full_edge > 0 and pruned_edge >= PRUNE_KEEP * full_edge
    checks["pruning"] = {"pass": prune_ok, "auc_full": val_eval["auc"], "auc_top20": auc_pruned,
                         "edge_ratio": pruned_edge / full_edge if full_edge > 0 else None,
                         "top20": top}
    print(f"\npruning: top-{PRUNE_TOP} AUC {auc_pruned:.4f} vs full {val_eval['auc']:.4f} "
          f"(edge ratio {pruned_edge / full_edge if full_edge > 0 else float('nan'):.2f}, "
          f"need >= {PRUNE_KEEP}) -> {'PASS' if prune_ok else 'FAIL'}")

    # --- outputs ------------------------------------------------------------
    cv.to_csv(args.out_dir / "cv_folds.csv", index=False)
    calibration_table(val[LABEL].to_numpy(), p_val).to_csv(args.out_dir / "calibration_val.csv", index=False)
    report = {"holdout": val_eval, "num_boost_round": rounds, "checks": checks,
              "runtime_sec": round(time.time() - t_start, 1)}
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))
    summary = "\n".join(f"  {k:14} {'PASS' if v['pass'] else 'FAIL'}" for k, v in checks.items())
    (args.out_dir / "report.txt").write_text(cv.to_string(index=False) + "\n\n" + summary + "\n")
    print(f"\nSession 2 checks:\n{summary}\n-> {args.out_dir}/  ({report['runtime_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
