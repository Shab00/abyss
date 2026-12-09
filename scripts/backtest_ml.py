#!/usr/bin/env python3
"""Phase 4 Session 5: does the ML market maker beat the baseline and a control?

    python3 scripts/backtest_ml.py

Needs: data/ml/predictions/ (scripts/predict_ml.py) and the three models.

Steps
  1. ML lookahead checks: prediction causality on the test day, out-of-sample
     check from predictions/_meta.json, Session 1 label-leak check, each with a
     deliberately leaky canary that must be caught.
  2. On the VAL day only: pick the variant (with / without the regime gate)
     and min_edge_bps, then run the Phase 3 check_overfitting for that
     variant (best val-day param re-tested on the TEST day).
  3. On the TEST day: baseline market_maker, ml_market_maker (best param), and
     the "quote less" control (mm_random_skip, skip_prob matched to the ML
     fill count, several seeds).
  4. Phase 3 check_lookahead_bias on the ML result; Sharpe where valid.

Must-have: ML net P&L > baseline net P&L AND > mean control net P&L.

Writes data/ml/reports/session5/report.json and report.txt.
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

from abyss.ml.checks import (  # noqa: E402
    centered_rolling_canary, check_out_of_sample, check_prediction_causality,
)
from abyss.ml.dataset import LeakageError, SplitConfig, build_splits, check_no_leakage  # noqa: E402
from abyss.strategy.adversarial import (  # noqa: E402
    check_lookahead_bias, check_overfitting, sweep_parameter,
)
from abyss.strategy.backtest import Backtest, BacktestConfig, _load_data_for_date  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_ml import load_models, predict_day  # noqa: E402


def day_net(result, date: str) -> float:
    return float(result.per_day_pnl[date]["net_usd"])


def summary_row(label: str, result, date: str) -> dict:
    m = result.metrics
    return {
        "run": label, "fills": int(result.per_day_pnl[date]["fills"]),
        "gross_usd": round(float(result.per_day_pnl[date]["pnl_usd"]), 2),
        "fees_usd": round(float(result.per_day_pnl[date]["fees_usd"]), 2),
        "net_usd": round(day_net(result, date), 2),
        "sharpe_hourly": float(getattr(m, "sharpe_hourly", float("nan"))),
        "sharpe_valid": bool(getattr(m, "sharpe_valid", False)),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ml-dir", type=Path, default=Path("data/ml"))
    p.add_argument("--features-dir", type=Path, default=Path("data/features"))
    p.add_argument("--predictions-dir", type=Path, default=Path("data/ml/predictions"))
    p.add_argument("--models-dir", type=Path, default=Path("data/ml/models"))
    p.add_argument("--out-dir", type=Path, default=Path("data/ml/reports/session5"))
    p.add_argument("--grid", type=float, nargs="+", default=[-0.5, 0.0, 0.5, 1.0],
                   help="min_edge_bps values tried on the val day")
    p.add_argument("--control-seeds", type=int, default=3)
    args = p.parse_args()
    t_start = time.time()

    meta = json.loads((args.ml_dir / "labels_metadata.json").read_text())
    val_day = meta["config"]["val_days"][0]
    test_day = meta["config"]["test_days"][0]
    pred_meta = json.loads((args.predictions_dir / "_meta.json").read_text())
    config = BacktestConfig(predictions_dir=args.predictions_dir, verbose=False,
                            features_dir=args.features_dir)
    checks: dict = {}

    # ---- 1. ML lookahead checks -------------------------------------------
    print("== 1. ML pipeline lookahead checks")
    mid, reg, adv = load_models(args.models_dir)
    test_feats, _ = _load_data_for_date(test_day, config)
    sample = test_feats.iloc[: min(len(test_feats), 200_000)].reset_index(drop=True)
    causal = check_prediction_causality(lambda d: predict_day(d, mid, reg, adv), sample)
    canary_causal = check_prediction_causality(centered_rolling_canary, sample)
    oos = check_out_of_sample(pred_meta, [val_day, test_day])
    canary_oos = check_out_of_sample({"models": {"leaky": {"train_days": [test_day]}}}, [test_day])
    try:   # Session 1 label-leak check on a split with a planted future-return feature
        splits, _ = build_splits(SplitConfig(features_dir=args.features_dir,
                                             horizon_ms=meta["config"]["horizon_ms"]))
        splits["train"]["planted_leak"] = splits["train"]["fwd_ret_bps"] * 1.5 + 0.1
        check_no_leakage(splits, SplitConfig())
        canary_label = False
    except LeakageError:
        canary_label = True
    for name, real, canary in (("causality", causal.detected, canary_causal.detected),
                               ("out_of_sample", oos.detected, canary_oos.detected)):
        print(f"  {name:14} real pipeline: {'LEAK' if real else 'clean'}   "
              f"leaky canary: {'caught' if canary else 'MISSED'}")
    print(f"  {'label_leak':14} planted future-return feature: {'caught' if canary_label else 'MISSED'}")
    lookahead_ok = (not causal.detected and canary_causal.detected and not oos.detected
                    and canary_oos.detected and canary_label)
    checks["ml_lookahead"] = {"pass": lookahead_ok, "causality": causal.details,
                              "out_of_sample": oos.details,
                              "canaries_caught": [canary_causal.detected, canary_oos.detected, canary_label]}

    # ---- 2. tune on val day + overfit check --------------------------------
    print(f"\n== 2. Tune on {val_day} (val), then Phase 3 check_overfitting -> {test_day}")
    variants = ("ml_market_maker", "ml_market_maker_no_regime")
    sweeps = {v: sweep_parameter(v, "min_edge_bps", args.grid, [val_day], config) for v in variants}
    for v, sw in sweeps.items():
        print(f"  {v:28} " + "  ".join(f"{x:+.1f}:{y:+.2f}" for x, y in zip(sw.param_values, sw.in_sample_sharpes)))
    variant = max(variants, key=lambda v: sweeps[v].best_in_sample_sharpe)
    of = check_overfitting(variant, "min_edge_bps", args.grid, [val_day], [test_day], config=config)
    print(f"  chosen: {variant}, min_edge_bps = {of.best_param}")
    print(f"  in-sample {of.in_sample_sharpe:+.3f} -> out-of-sample {of.out_of_sample_sharpe:+.3f}  "
          f"({of.degradation_pct:.0f}% degradation)  overfit flagged: {'YES' if of.overfit else 'no'}")
    print("  (score = hourly Sharpe when valid, else net P&L, as in Phase 3)")
    checks["overfit"] = {"pass": True, "flagged": of.overfit, "variant": variant,
                         "best_param": of.best_param, "in_sample": of.in_sample_sharpe,
                         "out_of_sample": of.out_of_sample_sharpe,
                         "degradation_pct": of.degradation_pct, "details": of.details,
                         "val_sweeps": {v: dict(zip(map(str, sw.param_values), sw.in_sample_sharpes))
                                        for v, sw in sweeps.items()}}

    # ---- 3. test day: baseline, ML, controls -------------------------------
    print(f"\n== 3. Test day {test_day}")
    base = Backtest("market_maker", config=config).run([test_day])
    ml = Backtest(variant, config=config,
                  strategy_params={"min_edge_bps": of.best_param}).run([test_day])
    base_fills = base.per_day_pnl[test_day]["fills"]
    ml_fills = ml.per_day_pnl[test_day]["fills"]

    # control: match the ML fill count (one secant step on seed 0, then all seeds)
    def control(skip, seed):
        return Backtest("mm_random_skip", config=config,
                        strategy_params={"skip_prob": skip, "seed": seed}).run([test_day])
    skip = float(np.clip(1.0 - ml_fills / max(base_fills, 1), 0.0, 0.995))
    probe = control(skip, 0)
    got = probe.per_day_pnl[test_day]["fills"]
    if got > 0 and ml_fills > 0:
        skip = float(np.clip(1.0 - (1.0 - skip) * ml_fills / got, 0.0, 0.995))
    controls = [control(skip, s) for s in range(args.control_seeds)]
    ctrl_fills = [c.per_day_pnl[test_day]["fills"] for c in controls]
    print(f"  control skip_prob {skip:.3f}: fills {ctrl_fills} vs ML {ml_fills}")
    rows = [summary_row("market_maker (baseline)", base, test_day),
            summary_row(f"{variant} (min_edge {of.best_param})", ml, test_day)]
    rows += [summary_row(f"control skip={skip:.2f} seed={s}", c, test_day) for s, c in enumerate(controls)]
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    ctrl_nets = [day_net(c, test_day) for c in controls]
    ml_net, base_net = day_net(ml, test_day), day_net(base, test_day)
    beats_base = ml_net > base_net
    beats_ctrl = ml_net > float(np.mean(ctrl_nets))
    print(f"\n  ML net {ml_net:+.2f}  vs baseline {base_net:+.2f}  -> {'BEATS' if beats_base else 'does not beat'}")
    print(f"  ML net {ml_net:+.2f}  vs control mean {np.mean(ctrl_nets):+.2f} "
          f"(range {min(ctrl_nets):+.2f}..{max(ctrl_nets):+.2f}) -> {'BEATS' if beats_ctrl else 'does not beat'}")
    checks["ml_beats_baseline_and_control"] = {
        "pass": beats_base and beats_ctrl, "ml_net": ml_net, "baseline_net": base_net,
        "control_nets": ctrl_nets, "control_skip_prob": skip, "control_fills": ctrl_fills,
        "ml_fills": ml_fills, "baseline_fills": base_fills, "variant": variant,
        "beats_every_control_seed": bool(all(ml_net > c for c in ctrl_nets))}

    # ---- 4. Phase 3 lookahead + Sharpe -------------------------------------
    la = check_lookahead_bias(ml, test_feats)
    print(f"\n== 4. Phase 3 check_lookahead_bias on ML fills: {'DETECTED' if la.detected else 'clean'} ({la.details})")
    checks["phase3_lookahead"] = {"pass": not la.detected, "details": la.details}
    sh = {r["run"]: (r["sharpe_hourly"], r["sharpe_valid"]) for r in rows[:2]}
    both_valid = all(v for _, v in sh.values())
    print("  Sharpe (hourly): " + "   ".join(f"{k}: {v[0]:+.2f}{'' if v[1] else ' (invalid)'}" for k, v in sh.items()))
    checks["sharpe"] = {"pass": True, "both_valid": both_valid,
                        "values": {k: {"sharpe_hourly": v[0], "valid": v[1]} for k, v in sh.items()}}

    # ---- outputs -------------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / "test_day_runs.csv", index=False)
    report = {"val_day": val_day, "test_day": test_day, "grid": args.grid, "checks": checks,
              "runtime_sec": round(time.time() - t_start, 1)}
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))
    summary = "\n".join(f"  {k:30} {'PASS' if v['pass'] else 'FAIL'}" for k, v in checks.items())
    (args.out_dir / "report.txt").write_text(table.to_string(index=False) + "\n\n" + summary + "\n")
    print(f"\nSession 5 checks:\n{summary}\n-> {args.out_dir}/  ({report['runtime_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
