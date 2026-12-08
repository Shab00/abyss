#!/usr/bin/env python3
"""Re-run baseline strategies after the Phase 3 engine fixes (PART 1b).

Records per-day gross P&L, fees and NET P&L. The net P&L on the test day
(20260924) is the number the Phase 4 ML strategy has to beat.

    python3 scripts/rerun_baseline.py                       # market_maker, all 6 days
    python3 scripts/rerun_baseline.py --strategies market_maker vwap
    # exact Phase 3 reproduction (old fill model, quotes never cancelled):
    python3 scripts/rerun_baseline.py --legacy-fill-model --param replace_quotes=False \
        --out-dir data/backtest_reports/baseline_phase3

Outputs (per strategy) in data/backtest_reports/baseline_post_fix/:
    per_day_<strategy>.csv      date, fills, gross_usd, fees_usd, net_usd
    fills_<strategy>.parquet    all fills with date (Session 4 needs train-day fills)
    summary.json                everything above + hashes, runtime
    summary.txt                 human-readable
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from abyss.strategy.backtest import Backtest, BacktestConfig  # noqa: E402

ALL_DAYS = ["20260919", "20260920", "20260921", "20260922", "20260923", "20260924"]
TEST_DAY = "20260924"


def per_day_table(per_day_pnl: dict, fills: pd.DataFrame,
                  maker_fee_bps: float, taker_fee_bps: float) -> pd.DataFrame:
    """Gross from the engine (realized + unrealized, before fees); fees from fills."""
    if len(fills):
        f = fills.copy()
        bps = f["is_maker"].map({True: maker_fee_bps, False: taker_fee_bps}).astype(float)
        f["fee_usd"] = f["notional"].astype(float) * bps / 10_000.0
        fees = f.groupby("date")["fee_usd"].sum()
    else:
        fees = pd.Series(dtype=float)
    rows = []
    for date, d in per_day_pnl.items():
        fee = float(fees.get(date, 0.0))
        rows.append({
            "date": date,
            "fills": int(d["fills"]),
            "gross_usd": round(float(d["pnl_usd"]), 2),
            "fees_usd": round(fee, 2),
            "net_usd": round(float(d["pnl_usd"]) - fee, 2),
        })
    df = pd.DataFrame(rows)
    total = {"date": "TOTAL", "fills": int(df["fills"].sum()),
             "gross_usd": round(df["gross_usd"].sum(), 2),
             "fees_usd": round(df["fees_usd"].sum(), 2),
             "net_usd": round(df["net_usd"].sum(), 2)}
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


def _parse_param(text: str) -> tuple[str, object]:
    key, _, raw = text.partition("=")
    if raw in ("True", "False"):
        return key, raw == "True"
    for cast in (int, float):
        try:
            return key, cast(raw)
        except ValueError:
            pass
    return key, raw


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategies", nargs="+", default=["market_maker"])
    p.add_argument("--dates", nargs="+", default=ALL_DAYS)
    p.add_argument("--out-dir", type=Path, default=Path("data/backtest_reports/baseline_v2"))
    p.add_argument("--legacy-fill-model", action="store_true",
                   help="Phase 3 fill model: a trade can fill every crossed order up to its full size")
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                   help="strategy parameter override (repeatable); True/False/numbers parsed")
    args = p.parse_args()
    params = dict(_parse_param(x) for x in args.param)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = BacktestConfig(consume_trade_qty=not args.legacy_fill_model)
    summary: dict = {"dates": args.dates, "test_day": TEST_DAY,
                     "maker_fee_bps": config.maker_fee_bps,
                     "taker_fee_bps": config.taker_fee_bps,
                     "strategy_params": params,
                     "consume_trade_qty": config.consume_trade_qty, "strategies": {}}
    lines = []

    for name in args.strategies:
        result = Backtest(name, config=config, strategy_params=params).run(args.dates)
        table = per_day_table(result.per_day_pnl, result.fills,
                              config.maker_fee_bps, config.taker_fee_bps)
        table.to_csv(args.out_dir / f"per_day_{name}.csv", index=False)
        if len(result.fills):
            result.fills.to_parquet(args.out_dir / f"fills_{name}.parquet", index=False)

        net_total = float(table.loc[table.date == "TOTAL", "net_usd"].iloc[0])
        test_row = table[table.date == TEST_DAY]
        test_net = float(test_row["net_usd"].iloc[0]) if len(test_row) else None
        summary["strategies"][name] = {
            "per_day": table.to_dict(orient="records"),
            "net_total_usd": net_total,
            "net_test_day_usd": test_net,
            "metrics_total_return_usd": float(getattr(result.metrics, "total_return_usd", float("nan"))),
            "fill_hash": result.data_hash,
            "config_hash": result.config_hash,
            "runtime_sec": round(result.runtime_sec, 1),
        }
        lines += [f"=== {name} ===", table.to_string(index=False),
                  f"net total: ${net_total:+,.2f}   "
                  f"(metrics.total_return_usd: ${summary['strategies'][name]['metrics_total_return_usd']:+,.2f})",
                  f"TEST DAY {TEST_DAY} net: " + (f"${test_net:+,.2f}" if test_net is not None else "n/a"),
                  f"fill hash {result.data_hash}   runtime {result.runtime_sec:.0f}s", ""]
        print("\n".join(lines[-6:]))

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "summary.txt").write_text("\n".join(lines))
    print(f"-> {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
