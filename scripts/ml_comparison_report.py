#!/usr/bin/env python3
"""Phase 4 Session 7: rules vs ML vs control on the test day, plus feature importance.

    python3 scripts/ml_comparison_report.py                    # ~12 min: backtests + importance
    python3 scripts/ml_comparison_report.py --importance-only  # ~1 min: importance section only

Runs the 7 rules strategies, the ML market maker and the random-skip control
on the TEST day. The ML variant, its min_edge_bps and the control's skip_prob
are read from data/ml/reports/session5/report.json, i.e. exactly what
backtest_ml.py chose on the val day; nothing is re-tuned here.

Writes data/ml/reports/ml_comparison/:
    comparison.html   strategy table (abyss/strategy/report.py) with ML + control rows
    ml_report.html    ML vs rules charts + feature importance (gain, SHAP, correlation)
    comparison.csv    one row per run
    importance_<model>.csv / shap_<model>.csv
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
from abyss.ml.models.midprice import MidpriceDirectionPredictor  # noqa: E402
from abyss.ml.models.regime import VolatilityRegimeClassifier  # noqa: E402
from abyss.ml.report import (  # noqa: E402
    _img, correlation_heatmap, importance_table, load_importance, plot_importance,
    plot_net_pnl_bars, plot_net_pnl_through_day, shap_importance, write_ml_report,
)
from abyss.strategy.backtest import Backtest, BacktestConfig  # noqa: E402
from abyss.strategy.report import generate_comparison_report  # noqa: E402

RULES = ["market_maker", "mean_reversion", "momentum", "twap", "vwap",
         "spread_capture", "iceberg"]


def run_backtests(args, meta, s5, config) -> tuple[list, pd.DataFrame]:
    test_day = meta["config"]["test_days"][0]
    variant = s5["checks"]["overfit"]["variant"]
    best = s5["checks"]["overfit"]["best_param"]
    skip = s5["checks"]["ml_beats_baseline_and_control"]["control_skip_prob"]
    runs = []   # (label, kind, result)
    for name in RULES:
        t = time.time()
        res = Backtest(name, config=config).run([test_day])
        runs.append((name, "rules", res))
        print(f"  {name:28} fills {res.fill_count:6,}  net ${res.per_day_pnl[test_day]['net_usd']:+9.2f}  ({time.time() - t:.0f}s)")
    res = Backtest(variant, config=config, strategy_params={"min_edge_bps": best}).run([test_day])
    runs.append((f"{variant} (min_edge {best})", "ml", res))
    print(f"  {variant:28} fills {res.fill_count:6,}  net ${res.per_day_pnl[test_day]['net_usd']:+9.2f}")
    for seed in range(args.control_seeds):
        res = Backtest("mm_random_skip", config=config,
                       strategy_params={"skip_prob": skip, "seed": seed}).run([test_day])
        runs.append((f"control skip={skip:.2f} seed={seed}", "control", res))
        print(f"  control seed {seed:<15} fills {res.fill_count:6,}  net ${res.per_day_pnl[test_day]['net_usd']:+9.2f}")
    rows = pd.DataFrame([{
        "label": lab, "kind": kind, "strategy": r.strategy_name,
        "fills": int(r.per_day_pnl[test_day]["fills"]),
        "gross_usd": round(float(r.per_day_pnl[test_day]["pnl_usd"]), 2),
        "fees_usd": round(float(r.per_day_pnl[test_day]["fees_usd"]), 2),
        "net_usd": round(float(r.per_day_pnl[test_day]["net_usd"]), 2),
        "win_rate": round(float(r.win_rate), 4),
        "sharpe_hourly": float(getattr(r.metrics, "sharpe_hourly", float("nan"))),
        "sharpe_valid": bool(getattr(r.metrics, "sharpe_valid", False)),
    } for lab, kind, r in runs])
    return runs, rows


def importance_sections(args, meta, out_dir: Path) -> list[tuple[str, str]]:
    sections = []
    models = args.models_dir
    val_day = meta["config"]["val_days"][0]

    # --- midprice: gain + SHAP + correlation -------------------------------
    mid = MidpriceDirectionPredictor.load(models / "midprice")
    gain = load_importance(models / "midprice")
    val = pd.read_parquet(args.ml_dir / "val.parquet", columns=mid.features)
    samp = val.iloc[np.linspace(0, len(val) - 1, min(len(val), args.shap_rows)).astype(int)]
    shap_mid = shap_importance(mid.booster, samp.to_numpy(np.float32), mid.features, mid.best_iteration)
    gain.rename("gain_share").to_csv(out_dir / "importance_midprice.csv", header=True)
    shap_mid.rename("shap_share").to_csv(out_dir / "shap_midprice.csv", header=True)
    top = list(gain.index[:20])
    corr_samp = val.iloc[np.linspace(0, len(val) - 1, min(len(val), 200_000)).astype(int)]
    sections.append((
        "Feature importance — midprice direction model",
        "<p>Gain share is how much each feature reduced the loss while training. "
        f"|SHAP| share is each feature's average contribution to predictions on {len(samp):,} "
        f"rows of the holdout day {val_day} (LightGBM TreeSHAP). Agreement between the two "
        "is a sign the ranking is real, not a training artefact.</p>"
        + _img(plot_importance(gain, "Midprice model: top 20 by gain", "gain share"), "midprice gain")
        + importance_table(gain, shap_mid)
        + "<h3>Correlation between the top 20 features</h3>"
        "<p class='note'>Spearman, on a sample of the holdout day. Pairs above 0.7 are labelled. "
        "Highly correlated features share credit, so their individual importance understates them as a group.</p>"
        + _img(correlation_heatmap(corr_samp, top, "Top-20 midprice features (Spearman)"), "correlation")))

    # --- regime: ANOVA F + centroids ---------------------------------------
    reg = VolatilityRegimeClassifier.load(models / "regime")
    f_share = load_importance(models / "regime")
    cent = pd.read_csv(models / "regime" / "centroids.csv", index_col=0)
    share = pd.read_csv(models / "regime" / "regime_share_by_day.csv", index_col=0)
    f_share.rename("f_share").to_csv(out_dir / "importance_regime.csv", header=True)
    sections.append((
        "Feature importance — regime model",
        "<p>A Gaussian mixture has no gain importance. ANOVA F share measures how strongly each "
        "feature separates the regimes the model found.</p>"
        + _img(plot_importance(f_share, f"Regime model ({reg.n_components} regimes): feature separation",
                               "ANOVA F share", top=len(f_share)), "regime importance")
        + "<h3>Regime centroids (original units)</h3>" + cent.to_html(float_format=lambda v: f"{v:.4g}")
        + "<h3>Share of snapshots per regime</h3>" + share.to_html(float_format=lambda v: f"{v:.1%}")))

    # --- adverse: gain + SHAP on held-out fills ----------------------------
    adv = MarkoutEstimator.load(models / "adverse")
    gain_adv = load_importance(models / "adverse")
    gain_adv.rename("gain_share").to_csv(out_dir / "importance_adverse.csv", header=True)
    shap_adv = None
    note = ""
    if args.fills.exists():
        fills = pd.read_parquet(args.fills)
        fills["date"] = fills["date"].astype(str)
        fills = fills[fills["date"] == val_day]
        held = build_markout_dataset(fills, {val_day: load_day(args.features_dir, val_day)}, adv.features)
        if len(held):
            shap_adv = shap_importance(adv.boosters["mean"], held[adv.inputs].to_numpy(np.float32),
                                       adv.inputs, adv.rounds["mean"])
            shap_adv.rename("shap_share").to_csv(out_dir / "shap_adverse.csv", header=True)
            note = f"|SHAP| on {len(held):,} held-out fills from {val_day}."
    sections.append((
        "Feature importance — adverse-selection (markout) model",
        f"<p>Mean model (expected 5 s markout). {note}</p>"
        + _img(plot_importance(gain_adv, "Markout model: top 20 by gain", "gain share"), "adverse gain")
        + importance_table(gain_adv, shap_adv)))
    return sections


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ml-dir", type=Path, default=Path("data/ml"))
    p.add_argument("--features-dir", type=Path, default=Path("data/features"))
    p.add_argument("--models-dir", type=Path, default=Path("data/ml/models"))
    p.add_argument("--predictions-dir", type=Path, default=Path("data/ml/predictions"))
    p.add_argument("--session5-report", type=Path, default=Path("data/ml/reports/session5/report.json"))
    p.add_argument("--fills", type=Path,
                   default=Path("data/backtest_reports/baseline_v3/fills_market_maker.parquet"))
    p.add_argument("--out-dir", type=Path, default=Path("data/ml/reports/ml_comparison"))
    p.add_argument("--control-seeds", type=int, default=3)
    p.add_argument("--shap-rows", type=int, default=50_000)
    p.add_argument("--importance-only", action="store_true")
    args = p.parse_args()
    t0 = time.time()

    meta = json.loads((args.ml_dir / "labels_metadata.json").read_text())
    test_day = meta["config"]["test_days"][0]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = BacktestConfig(predictions_dir=args.predictions_dir, features_dir=args.features_dir,
                            verbose=False)
    sections: list[tuple[str, str]] = []
    summary = ""

    if not args.importance_only:
        s5 = json.loads(args.session5_report.read_text())
        print(f"== Backtests on test day {test_day}")
        runs, rows = run_backtests(args, meta, s5, config)
        rows.to_csv(args.out_dir / "comparison.csv", index=False)
        generate_comparison_report([r for _, _, r in runs], args.out_dir / "comparison.html",
                                   labels=[lab for lab, _, _ in runs],
                                   kinds=[k for _, k, _ in runs],
                                   title=f"ABYSS Strategy Comparison — rules vs ML, {test_day}")
        ml = rows[rows.kind == "ml"].iloc[0]
        base = rows[rows.label == "market_maker"].iloc[0]
        best_rule = rows[rows.kind == "rules"].sort_values("net_usd").iloc[-1]
        ctrl = rows[rows.kind == "control"]["net_usd"]
        summary = (
            f"<p><strong>{ml.label}</strong>: net ${ml.net_usd:+.2f} from {ml.fills:,} fills. "
            f"Baseline market_maker: ${base.net_usd:+.2f} from {base.fills:,} fills. "
            f"Best rules strategy: {best_rule.label} (${best_rule.net_usd:+.2f}).</p>"
            f"<p>Random-skip control at the ML fill count: mean ${ctrl.mean():+.2f} "
            f"(range ${ctrl.min():+.2f}..${ctrl.max():+.2f}). "
            + ("The ML strategy beats the control, so it adds information beyond trading less."
               if ml.net_usd > ctrl.mean() else
               "The ML strategy does not beat the control: its improvement over the baseline "
               "comes from trading less, not from choosing better moments."
               if ml.net_usd > base.net_usd else
               "The ML strategy beats neither the baseline nor the control.")
            + "</p><p><a href='comparison.html'>Full strategy table →</a></p>")
        bars = plot_net_pnl_bars(rows, f"Net P&L on {test_day}: rules (grey), ML (purple), control (orange)")
        focus = [r for r in runs if r[1] in ("ml", "control") or r[0] == "market_maker"]
        focus = [(lab, "baseline" if lab == "market_maker" else k, r) for lab, k, r in focus]
        through = plot_net_pnl_through_day(focus, config.maker_fee_bps, config.taker_fee_bps,
                                           f"Net P&L through {test_day}: baseline vs ML vs control")
        sections += [
            ("ML vs rules-based: end of day", _img(bars, "net pnl bars")
             + rows.drop(columns=["strategy"]).to_html(index=False, float_format=lambda v: f"{v:,.2f}")),
            ("ML vs rules-based: through the day",
             "<p>Net = engine gross P&amp;L (realized + open position at mid) minus fees paid so far.</p>"
             + _img(through, "net pnl through day")),
        ]

    print("== Feature importance")
    sections += importance_sections(args, meta, args.out_dir)
    sections.append(("How to read this", """<ul>
<li>All runs are on the test day only, with settings chosen on the val day (Session 5). Nothing here is tuned on the test day.</li>
<li>The control is the plain market maker skipping quotes at random until it has about as many fills as the ML strategy. Beating the baseline is easy if you simply trade less; beating the control is the real test.</li>
<li>Importance shows what a model uses, not whether that makes money: the midprice model's strongest feature (L1 queue imbalance) predicts $0.01 moves, far below a 2 bps quote distance plus 2 bps fee.</li>
</ul>"""))
    write_ml_report(args.out_dir / "ml_report.html", f"ABYSS Phase 4 — ML vs rules ({test_day})",
                    sections, summary)
    print(f"-> {args.out_dir}/ml_report.html" + ("" if args.importance_only else " and comparison.html")
          + f"  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
