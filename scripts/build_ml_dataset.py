#!/usr/bin/env python3
"""Build the Phase 4 ML dataset.

    # 1. Decide the horizon from the data first:
    python3 scripts/build_ml_dataset.py --horizon-report

    # 2. Build train/val/test:
    python3 scripts/build_ml_dataset.py --horizon-ms 100 --tie-policy drop

Outputs:
    data/ml/{train,val,test}.parquet
    data/ml/labels_metadata.json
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

from abyss.ml.dataset import ALL_DAYS, SplitConfig, build_splits  # noqa: E402
from abyss.ml.labels import tie_fraction  # noqa: E402

REPORT_HORIZONS_MS = (100, 250, 500, 1000, 2000, 5000)


def horizon_report(features_dir: Path, days: tuple[str, ...]) -> None:
    print(f"{'horizon':>9} | " + " | ".join(f"{d}" for d in days) + " |    mean")
    print("-" * (12 + 11 * len(days) + 10))
    cols = {}
    for d in days:  # read each day once, two columns only
        path = features_dir / f"depth_trades_{d}.parquet"
        df = pd.read_parquet(path, columns=["recv_ts_ns", "midprice"]).sort_values("recv_ts_ns")
        cols[d] = (df["recv_ts_ns"].to_numpy(np.int64), df["midprice"].to_numpy(np.float64))
    for h in REPORT_HORIZONS_MS:
        fracs = [tie_fraction(ts, mid, h) for ts, mid in cols.values()]
        cells = " | ".join(f"{f:8.1%}" for f in fracs)
        print(f"{h:>7}ms | {cells} | {np.nanmean(fracs):7.1%}")
    print("\nTie fraction = share of rows where midprice is unchanged over the horizon.")
    print("With --tie-policy drop these rows are removed. Pick the shortest horizon")
    print("where the tie fraction is below ~50%, so you keep most of the data.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-dir", type=Path, default=Path("data/features"))
    p.add_argument("--out-dir", type=Path, default=Path("data/ml"))
    p.add_argument("--horizon-ms", type=float, default=100.0)
    p.add_argument("--tie-policy", choices=["drop", "down"], default="drop")
    p.add_argument("--tie-eps-bps", type=float, default=0.0)
    p.add_argument("--horizon-report", action="store_true",
                   help="print tie fraction per horizon/day and exit")
    args = p.parse_args()

    if args.horizon_report:
        horizon_report(args.features_dir, ALL_DAYS)
        return 0

    cfg = SplitConfig(
        horizon_ms=args.horizon_ms,
        tie_policy=args.tie_policy,
        tie_eps_bps=args.tie_eps_bps,
        features_dir=args.features_dir,
    )
    t0 = time.time()
    splits, meta = build_splits(cfg)  # raises LeakageError on any violation

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_parquet(args.out_dir / f"{name}.parquet", index=False)
    meta["build_seconds"] = round(time.time() - t0, 1)
    (args.out_dir / "labels_metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"horizon {cfg.horizon_ms:g}ms, ties -> {cfg.tie_policy}, "
          f"{meta['n_features']} features")
    for d, s in meta["per_day"].items():
        print(f"  {d}: {s['rows_raw']:>9,} raw  {s['rows_labelled']:>9,} labelled  "
              f"ties {s['tie_fraction']:.1%}  up {s['positive_rate']:.1%}")
    for name, s in meta["splits"].items():
        print(f"  {name:5}: {s['rows']:>9,} rows  up {s['positive_rate']:.1%}  hash {s['hash']}")
    print(f"leakage checks: PASS   ({meta['build_seconds']}s)  -> {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
