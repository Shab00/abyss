#!/usr/bin/env python3
"""Phase 4 Session 3: fit the volatility regime model and check stability.

    python3 scripts/train_regime.py

Fits on train days only (from data/ml/labels_metadata.json), compares 3 vs 4
components by BIC, then labels every day (incl. val/test, never used to fit)
and reports per-day regime shares and transition matrices.

Produces data/ml/models/regime/:
    regime.pkl, metadata.json   model (scaler + GMM + regime order)
    centroids.csv               regime means in original units
    regime_share_by_day.csv     % of snapshots in each regime, per day
    transitions_<day>.csv       per-day transition matrix (smoothed labels)
    importance.csv              ANOVA F share per feature
    report.json / report.txt

Check: on every day, each regime covering >= 1% of that day's snapshots has a
self-transition probability > 0.90 (cross-day stability). Rarer regimes are
too few to measure and are reported, not tested. Raw (unsmoothed) labels are
printed too, to show what the smoothing buys.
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

from abyss.ml.dataset import ALL_DAYS, load_day  # noqa: E402
from abyss.ml.models.regime import (  # noqa: E402
    VolatilityRegimeClassifier, feature_separation, min_diagonal, persistence,
    transition_matrix,
)

DIAG_MIN = 0.90


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ml-dir", type=Path, default=Path("data/ml"))
    p.add_argument("--features-dir", type=Path, default=Path("data/features"))
    p.add_argument("--out-dir", type=Path, default=Path("data/ml/models/regime"))
    p.add_argument("--smoothing-window", type=int, default=50)
    args = p.parse_args()
    t0 = time.time()

    meta = json.loads((args.ml_dir / "labels_metadata.json").read_text())
    train_days = list(meta["config"]["train_days"])
    days = {d: load_day(args.features_dir, d) for d in ALL_DAYS}
    train = pd.concat([days[d] for d in train_days], ignore_index=True)

    # --- choose n by BIC (train days only) ---------------------------------
    fits = {n: VolatilityRegimeClassifier(n, args.smoothing_window).fit(train) for n in (3, 4)}
    bics = {n: m.bic for n, m in fits.items()}
    n_best = min(bics, key=bics.get)
    clf = fits[n_best]
    print(f"BIC: 3 comps {bics[3]:,.0f}   4 comps {bics[4]:,.0f}   -> {n_best} ({', '.join(clf.names)})")

    cent = clf.centroids()
    print("\nRegime centroids (original units):")
    print(cent.to_string(float_format=lambda v: f"{v:.6g}"))
    vol_ok = bool(np.all(np.diff(cent["volatility_60"].to_numpy()) > 0))
    print(f"centroids ordered by volatility: {'PASS' if vol_ok else 'FAIL'}")

    # --- label every day, transition matrices ------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shares, diag_rows = {}, []
    train_labels = []
    for d, df in days.items():
        raw = clf.predict_regime(df, smooth=False)
        lab = clf.predict_regime(df, smooth=True)
        if d in train_days:
            train_labels.append((df, lab))
        tm = transition_matrix(lab, n_best)
        pd.DataFrame(tm, index=clf.names, columns=clf.names).to_csv(args.out_dir / f"transitions_{d}.csv")
        shares[d] = {clf.names[i]: float(np.mean(lab == i)) for i in range(n_best)}
        role = "train" if d in train_days else ("val" if d in meta["config"]["val_days"] else "test")
        diag_rows.append({"date": d, "role": role,
                          "min_diag_smoothed": min_diagonal(tm, lab),
                          "min_diag_raw": min_diagonal(transition_matrix(raw, n_best), raw),
                          "persistence": persistence(lab),
                          "switches_per_hour": float(np.sum(lab[1:] != lab[:-1])
                                                     / (len(lab) * 0.1 / 3600))})
    share_df = pd.DataFrame(shares).T
    diag_df = pd.DataFrame(diag_rows)
    print("\nShare of snapshots per regime, by day:")
    print(share_df.to_string(float_format=lambda v: f"{v:6.1%}"))
    print("\nStability (smallest self-transition among regimes with >= 1% of the day):")
    print(diag_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    stable = bool((diag_df["min_diag_smoothed"] > DIAG_MIN).all())
    print(f"all days > {DIAG_MIN} diagonal (smoothed): {'PASS' if stable else 'FAIL'}")

    # --- importance (feature separation on train days) ---------------------
    tr_df = pd.concat([x for x, _ in train_labels], ignore_index=True)
    tr_lab = np.concatenate([y for _, y in train_labels])
    imp = feature_separation(clf, tr_df, tr_lab)
    print("\nFeature separation (ANOVA F share, train days):")
    print(imp.to_string(float_format=lambda v: f"{v:.4f}"))

    # --- save ----------------------------------------------------------------
    clf.save(args.out_dir, {"train_days": train_days, "bic": bics, "chosen_n": n_best})
    cent.to_csv(args.out_dir / "centroids.csv")
    share_df.to_csv(args.out_dir / "regime_share_by_day.csv")
    imp.rename("f_share").to_csv(args.out_dir / "importance.csv", header=True)
    reloaded = VolatilityRegimeClassifier.load(args.out_dir)
    test_day = meta["config"]["test_days"][0]
    det_ok = bool(np.array_equal(reloaded.predict_regime(days[test_day]), clf.predict_regime(days[test_day])))
    checks = {"stability": {"pass": stable, "threshold": DIAG_MIN, "per_day": diag_rows},
              "centroids_ordered": {"pass": vol_ok},
              "reload_identical": {"pass": det_ok}}
    report = {"bic": bics, "chosen_n": n_best, "names": clf.names, "shares": shares,
              "importance": imp.to_dict(), "checks": checks, "runtime_sec": round(time.time() - t0, 1)}
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))
    summary = "\n".join(f"  {k:18} {'PASS' if v['pass'] else 'FAIL'}" for k, v in checks.items())
    (args.out_dir / "report.txt").write_text(diag_df.to_string(index=False) + "\n\n" + summary + "\n")
    print(f"\nSession 3 checks:\n{summary}\n-> {args.out_dir}/  ({report['runtime_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
