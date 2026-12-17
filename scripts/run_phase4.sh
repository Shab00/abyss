#!/usr/bin/env bash
# Phase 4 end to end. Run from the repo root in the `abyss` env:
#     bash scripts/run_phase4.sh 2>&1 | tee data/ml/phase4_run.log
# Each step's checks print PASS/FAIL; reports land under data/ml/.
set -euo pipefail

FILLS=data/backtest_reports/baseline_v3/fills_market_maker.parquet

echo "== Session 1: dataset (5 s horizon, ties dropped)"
python3 scripts/build_ml_dataset.py --horizon-ms 5000

if [ ! -f "$FILLS" ]; then
  echo "== Baseline fills missing: running market_maker on the fixed engine"
  python3 scripts/rerun_baseline.py --out-dir data/backtest_reports/baseline_v3
fi

echo; echo "== Session 2: midprice direction model"
python3 scripts/train_midprice.py

echo; echo "== Session 3: regime model"
python3 scripts/train_regime.py

echo; echo "== Session 4: adverse-selection (markout) model"
python3 scripts/train_adverse.py --fills "$FILLS"

echo; echo "== Session 5: predictions for every snapshot"
python3 scripts/predict_ml.py

echo; echo "== Session 5: ML strategy vs baseline vs control (~30 min)"
python3 scripts/backtest_ml.py

echo; echo "== Session 7: rules vs ML vs control report + feature importance (~12 min)"
python3 scripts/ml_comparison_report.py

echo; echo "== Summary"
for f in data/ml/models/midprice/report.txt data/ml/models/regime/report.txt \
         data/ml/models/adverse/report.txt data/ml/reports/session5/report.txt; do
  echo "--- $f"; tail -8 "$f"
done
echo "--- open data/ml/reports/ml_comparison/ml_report.html"
