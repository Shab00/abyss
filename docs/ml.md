# ABYSS Phase 4 — Machine Learning

Three models trained on six days of Binance BTCUSDT order-book data, an ML-driven
market maker built on them, and an evaluation designed to catch the usual ways
ML trading results lie: lookahead, overfitting, and "it only won because it
traded less".

**Result in one line:** the models work — one of them very well — but on this
market, at this quote distance and fee, there is no edge for them to find. The
ML market maker beat the rules-based baseline only by trading less; a random
control trading just as little did better.

---

## Contents

1. [Data and splits](#1-data-and-splits)
2. [Labels and the horizon choice](#2-labels-and-the-horizon-choice)
3. [Model 1 — midprice direction](#3-model-1--midprice-direction)
4. [Model 2 — volatility regime](#4-model-2--volatility-regime)
5. [Model 3 — adverse selection (markout)](#5-model-3--adverse-selection-markout)
6. [The ML strategy](#6-the-ml-strategy)
7. [Evaluation design](#7-evaluation-design)
8. [Results](#8-results)
9. [Why there is no edge: fee and quote-distance economics](#9-why-there-is-no-edge-fee-and-quote-distance-economics)
10. [Phase 3 corrections made along the way](#10-phase-3-corrections-made-along-the-way)
11. [Caveats and known issues](#11-caveats-and-known-issues)
12. [Deliberately out of scope](#12-deliberately-out-of-scope)
13. [How to reproduce](#13-how-to-reproduce)
14. [Next: Phase 4b](#14-next-phase-4b)

---

## 1. Data and splits

| | |
|---|---|
| Symbol | BTCUSDT (Binance spot), `depth20@100ms` + trades |
| Days | 20260919 – 20260924 (6 days, 4,396,408 snapshots) |
| Features | 67 columns per snapshot → **51 model features** (price levels, `vwap`, `spread`, `microprice` and the constant `timestamp_ns` excluded) |
| Train | 20260919 – 20260922 (days 1–4) |
| Validation | 20260923 (day 5) — never used to fit any model; used once to tune the strategy |
| Test | 20260924 (day 6) — never used for training or tuning |

Splits are by **date**, never by row count. Labels are computed inside each day,
so a label can never come from the next day. Price levels are excluded because
they drift between days and a tree model memorises them.

Split hashes (Session 1, checked again at training time):
train `c3cf72a2a42a6e3a`, val `1687ae31a41f7307`, test `933e3fb403cf2834`.

Code: `abyss/ml/dataset.py`, `abyss/ml/labels.py`, `scripts/build_ml_dataset.py`.

## 2. Labels and the horizon choice

The plan assumed a 100 ms horizon (one snapshot). The data ruled that out. On
BTCUSDT the spread is almost always one $0.01 tick, so the midprice only moves
when a whole best level is consumed or pulled. Share of snapshots whose
midprice is **unchanged** over the horizon (`--horizon-report`, mean of 6 days):

| Horizon | 100 ms | 250 ms | 500 ms | 1 s | 2 s | **5 s** |
|---|---|---|---|---|---|---|
| Unchanged | 95.1% | 92.2% | 87.9% | 80.5% | 69.6% | **49.8%** |

At 100 ms, a direction label would exist for 1 row in 20. **5 s** keeps about half
the data (2.26M labelled rows) and suits a market maker whose positions last
minutes.

**Label:** `y_dir = 1` if the midprice at the first snapshot ≥ t + 5 s is higher
than at t, `0` if lower; unchanged rows are **dropped**. Up-rate is 49–53% on
every day, so the classes are balanced and a trivial model scores AUC 0.5.

### The P(up | move) caveat

Because unchanged rows are dropped, the model learns **P(mid goes up | the mid
moves within 5 s)** — not P(up), and not P(move). It is valid for *skewing*
quotes (if it moves, which way?) but must not be used to decide *whether* to
quote. That decision belongs to the regime and markout models.

## 3. Model 1 — midprice direction

LightGBM binary classifier (`abyss/ml/models/midprice.py`), 51 features,
seed 42, `deterministic=True`, fixed thread count.

### Walk-forward validation (4 expanding folds, by date)

| Fold | Train days | Val day | Train rows | AUC | Log-loss | Best iteration |
|---|---|---|---|---|---|---|
| 0 | 0919 | 0920 | 141,935 | 0.8833 | 0.4410 | 70 |
| 1 | 0919–0920 | 0921 | 473,837 | 0.7737 | 0.5714 | 59 |
| 2 | 0919–0921 | 0922 | 1,026,797 | 0.8144 | 0.5277 | 85 |
| 3 | 0919–0922 | 0923 | 1,539,791 | 0.8261 | 0.5133 | 100 |

**Final model:** trained on days 1–4 with 70 rounds (median best iteration of
folds 0–2, so day 5 chose nothing). **Holdout day 5: AUC 0.8259**, log-loss
0.5142, accuracy 74.8%. The weakest fold is 0921, the most volatile day.

### The queue-imbalance finding (and the leak check behind it)

The plan expected AUC 0.52–0.60 and flagged anything above 0.65 as a probable
leak. Every fold came in at 0.77–0.88, so it was investigated before being
believed:

- `bid_ask_ratio_l1` (69% of gain) is `bid_vol_l1 / (bid_vol_l1 + ask_vol_l1)`,
  recomputed from the **same row's** depth columns — it matches on **100%** of
  rows. No future data.
- That one feature, with no model at all, scores **AUC 0.8126** on the val day.
  The 51-feature model adds only ~0.013.

This is **L1 queue imbalance**, a well-documented predictor of the next price
move in large-tick markets (Gould & Bonart, 2016): when the bid queue is tiny
next to the ask queue, the next tick is very likely down. BTCUSDT on Binance,
with a one-tick spread, is the textbook case. The AUC is real — but what it
predicts is a move of a few $0.01 ticks (see §9).

### Checks

| Check | Result |
|---|---|
| Data hashes match Session 1 | PASS |
| Determinism: retrain same seed → identical predictions; save → reload → identical | PASS |
| Latency, 1,000 sequential single-row predictions | **p50 10.1 µs**, p99 17.9 µs (target < 100 µs) |
| Pruning: top-20 features only | AUC 0.8253 vs 0.8259 full (edge ratio 1.00, target ≥ 0.90) |

### Feature importance — gain vs SHAP (val day)

| Feature | Gain share | Gain rank | \|SHAP\| share | SHAP rank |
|---|---|---|---|---|
| `bid_ask_ratio_l1` | 0.6908 | 1 | 0.4661 | 1 |
| `imbalance_bps` | 0.0953 | 2 | 0.1476 | 2 |
| `depth_l1_bid_vol` | 0.0151 | 8 | 0.0560 | 3 |
| `queue_position_bid` | 0.0108 | 10 | 0.0404 | 4 |
| `volatility_long_3000` | 0.0247 | 4 | 0.0313 | 6 |

By SHAP, the top four features all describe the **L1 queue** — two independent
importance measures agree on the same story. Several long-window features are
highly correlated with each other (see the heatmap in the report), so they
share credit and each looks less important than the group is.

## 4. Model 2 — volatility regime

Gaussian mixture (`abyss/ml/models/regime.py`) on `volatility_60`,
`spread_mean_60`, `vpin`, `cancel_intensity_60`, fitted on train days only.

- **Feature choice:** the plan named instantaneous `spread_bps` and
  `cancel_intensity`; their 60-snapshot means are used because a regime is a
  slow state and the instantaneous values are mostly noise at 100 ms.
- **Zero volatility:** `volatility_60` is exactly 0 whenever the mid hasn't
  moved for 60 snapshots (common, per §2). Log-scaling with a tiny constant
  turned those into an artificial "exactly zero" cluster, so log features are
  offset by the 10th percentile of positive training values.
- **Smoothing:** posteriors averaged over the last 50 snapshots (this row and
  earlier only — causal, tested).
- **Components:** 3 vs 4 by BIC (−2,710,251 vs −2,719,500) → **4**: LOW,
  NORMAL, HIGH, EXTREME, ordered by volatility centroid.

| Day | Role | LOW | NORMAL | HIGH | EXTREME | Min self-transition |
|---|---|---|---|---|---|---|
| 0919 | train | 64.9% | 33.3% | 0.2% | 1.6% | 0.985 |
| 0920 | train | 56.9% | 40.3% | 0.9% | 1.9% | 0.985 |
| 0921 | train | 30.2% | 56.0% | **7.3%** | **6.5%** | 0.984 |
| 0922 | train | 34.4% | 59.0% | 2.3% | 4.3% | 0.977 |
| 0923 | val | 42.0% | 51.1% | 2.7% | 4.2% | 0.981 |
| 0924 | test | 38.8% | 56.3% | 1.4% | 3.4% | 0.975 |

Stability is > 0.90 on every day, including the two the model never saw
(test is applied to regimes covering ≥ 1% of a day; rarer ones are too few to
measure). Smoothing lifts the worst raw day from 0.948 to 0.975. The volatile
day 0921 has the most HIGH + EXTREME time (13.8%).

**Feature separation (ANOVA F share):** volatility 0.47, cancel intensity
0.37, spread 0.16, **VPIN 0.003**. VPIN is ~0.74–0.75 in every regime — on this
data it carries almost no regime information.

## 5. Model 3 — adverse selection (markout)

### Why "slippage" became "markout"

The plan called for a slippage estimator. In this engine, slippage is a
simulator setting — passive fills happen at the quoted price, aggressive fills
at best ± a fixed 1 bps — so a slippage model would only re-learn the
simulator. What actually costs a market maker money is the **mid moving
against it after a fill**, and that comes from real market data.

**Label**, per market-maker fill (fixed-engine baseline, days 1–5 only):

```
markout_bps(h) = side × (mid[first snapshot ≥ fill + h] / mid_before − 1) × 1e4
side = +1 BUY / −1 SELL;  mid_before = last snapshot strictly before the fill
```

Measured against the mid, not the fill price, so it doesn't depend on where the
strategy quoted. **Features:** the 51 snapshot features strictly before the
fill, plus side. **Models:** LightGBM mean (L2) + quantiles 0.5 and 0.1.
Rounds chosen by early stopping (fit 0919–0921, stop on 0922), then refit on
days 1–4; **held out on 0923's 5,837 fills.**

### Results

- 37,152 fills (0921 alone: 21,215). **Mean 5 s markout −2.51 bps**: on
  average the mid moves 2.5 bps against the market maker within 5 s of a fill.
- **Pearson 0.082 — below the 0.10 target (FAIL).** Spearman 0.208. A few very
  large markouts drag Pearson down; the target was set before the run and is
  kept.
- Quantiles: q10 < q50 on 100% of fills; 11.1% of outcomes fall below q10
  (target ~10%) — PASS.

Held-out fills by predicted decile:

| Decile | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Predicted | −4.12 | −3.10 | −3.02 | −2.85 | −2.75 | −2.53 | −2.19 | −1.82 | −1.54 | −0.58 |
| Actual | −2.52 | −3.07 | −3.44 | −2.30 | −2.72 | −3.70 | −2.48 | −1.89 | −1.37 | −1.37 |

The ordering is real at the top (deciles 7–9 are clearly better) but noisy
below. Gain and SHAP rankings disagree a lot (`volatility_5` #2 by gain, #1 by
SHAP at 19%; `volatility_long_9000` #6 → #22), which is what a weak model looks
like. The consistent message: **short-term volatility drives markouts**, which
fits fills that happen during sweeps.

## 6. The ML strategy

`abyss/strategy/strategies/ml_market_maker.py`. The Phase 3 market maker with
three decisions, each driven by a prediction precomputed per snapshot
(`scripts/predict_ml.py`; leak-free because every prediction at row t uses
only row t, or rows ≤ t for regime smoothing):

| Decision | Rule |
|---|---|
| Regime | Don't quote in the most volatile regime (optional — see variants) |
| Markout | Quote a side only if `distance_from_mid_bps + predicted_markout_bps − fee_bps ≥ min_edge_bps` |
| Direction | Shift both quotes by `proba_skew_bps × (2p − 1)` — skews prices, never decides whether to quote |

With all three gates off, the strategy reproduces the plain market maker
exactly (tested). Missing predictions fall back to market-maker behaviour.

**Tuning, on the val day only:** two variants (with / without the regime gate)
× `min_edge_bps` ∈ {−0.5, 0, 0.5, 1.0}, net P&L on 0923:

| `min_edge_bps` | −0.5 | 0.0 | 0.5 | 1.0 |
|---|---|---|---|---|
| with regime gate | −32.26 | −7.44 | −3.18 | −7.97 |
| without regime gate | −53.53 | **+22.53** | −1.34 | +7.01 |

Chosen: no regime gate, `min_edge_bps = 0`. Note how spiky the grid is:
+22.53 sits between −53.53 and −1.34 — a sign of noise, confirmed on the test
day.

## 7. Evaluation design

**The test day is touched once.** Models train on days 1–4, the strategy is
tuned on day 5, and day 6 is only for the final comparison.

**Why the control matters.** With a 2 bps fee on every fill, any strategy that
trades less loses less. Beating the baseline therefore proves nothing on its
own: "ML picked better moments" and "ML just traded less" look identical. The
control separates them: the same market maker, skipping quotes **at random**
(decision held until the next requote) with a skip rate calibrated so it ends
up with about as many fills as the ML strategy. If ML can't beat random
skipping at the same activity level, its gain came from trading less.

**Lookahead checks (`abyss/ml/checks.py`), each with a canary that must fail:**

| Check | Real pipeline | Deliberately leaky canary |
|---|---|---|
| Prediction causality — scramble every row after a cut; earlier predictions must not move | clean | centred rolling window: **caught** |
| Out-of-sample — no model trained on an evaluated day | clean | model "trained" on the test day: **caught** |
| Label leakage (Session 1) — feature correlated > 0.95 with forward return | clean | planted future-return feature: **caught** |

A PASS therefore means "the check works and found nothing", not "the check
never fires". The Phase 3 `check_lookahead_bias` (fill timing) also passed.

**Overfit check:** the Phase 3 `check_overfitting` re-tests the best val-day
setting on the test day.

## 8. Results

### Test day 20260924, net P&L after fees

| Run | Type | Fills | Gross | Fees | Net |
|---|---|---|---|---|---|
| control seed 0 | Control | 78 | +20.77 | 2.35 | **+18.42** |
| control seed 1 | Control | 131 | +15.57 | 1.75 | **+13.82** |
| momentum | Rules | 12 | | | −1.54 |
| control seed 2 | Control | 100 | −3.68 | 1.91 | −5.59 |
| **ml_market_maker_no_regime** | **ML** | **86** | −17.35 | 2.84 | **−20.19** |
| spread_capture | Rules | 681 | | | −36.75 |
| **market_maker (baseline)** | Rules | 2,376 | +10.81 | 52.16 | **−41.35** |
| iceberg | Rules | 252 | | | −42.70 |
| twap | Rules | 50 | | | −121.84 |
| vwap | Rules | 31 | | | −130.47 |
| mean_reversion | Rules | 7,051 | | | −2,065.06 |

- **ML vs baseline:** −$20.19 vs −$41.35 — **beats it**, with 96% fewer fills.
- **ML vs control** (mean +$8.88, range −$5.59 to +$18.42): **does not beat
  it.** At the same activity, random skipping did better. The improvement over
  the baseline came from trading less.
- **Overfit flagged:** best val-day setting went from +$22.53 (val) to
  −$20.18 (test), 190% degradation.
- **Sharpe:** both invalid under the Phase 3 validity gate (too few fills /
  hours on a single day), so no Sharpe comparison is possible.

### Checkpoint scorecard

| Criterion | Status |
|---|---|
| ML net > baseline AND > control | **Not met** — beats baseline, loses to control |
| No data leakage | Met — Session 1 checks + three canaries caught |
| Model determinism | Met |
| Inference latency < 100 µs | Met — p50 10.1 µs |
| Walk-forward on 4 folds documented | Met — §3 |
| Feature importance for all three models | Met — gain, SHAP, ANOVA F |
| Sharpe comparison | **Not met** — both invalid |
| Feature pruning within 10% | Met — 0.8253 vs 0.8259 |
| Regime stability > 90% diagonal | Met — 0.975–0.985 |
| Markout correlation > 0.1 | **Not met** — Pearson 0.082 (Spearman 0.208) |
| Lookahead flagged | Met — canaries caught |
| Overfit flagged | Met — flagged YES |

## 9. Why there is no edge: fee and quote-distance economics

The baseline market maker on the test day, in one line:

> **gross +$10.81 on $260,787 traded = +0.41 bps, against a 2 bps fee.**

Fees were $52.16 — five times the gross profit. The scale of the numbers
involved:

| Quantity | Size |
|---|---|
| Tick ($0.01 at ~$84,000) | **0.0012 bps** |
| Market maker's quote distance from mid | 2 bps (~$17) |
| Maker fee modelled | 2 bps per fill |
| Mean 5 s markout after a fill (days 1–5) | −2.5 bps |
| What the midprice model predicts well | the direction of the next few **$0.01** ticks |

Quoting 2 bps away on a market whose spread is 0.0012 bps means the quote is
only reached when the price **sweeps through it** — and sweeps keep going,
hence the −2.5 bps markout. The direction model is right about moves of a few
ticks — hundreds of times smaller than the fee. No combination of gates on top
of this setup can turn that into money; the lever is the setup itself: the fee
actually paid and where the strategy quotes.

## 10. Phase 3 corrections made along the way

Phase 4 started by fixing Phase 3, because the ML target depends on the
baseline being right.

| Issue | Effect | Fix |
|---|---|---|
| `_attach_fill_pnl` carried the position across days and ignored the open position at the end of each day | Phase 3 headline of **−$5,817** was really **−$9,500** | Per-day reset + end-of-day mark; fill P&L now sums to engine net exactly (tested) |
| Depth never reached strategies (Parquet has flat `depth_lN_*` columns, engine read list columns) | `best_bid()` None, `depth_at()` 0, VWAP volume proxy 0 | Built from flat columns per book update |
| `imbalance_mean_60` unset, `time_since_last_trade_sec` hard-coded 0, `trade_count_60` / `trade_imbalance_60` read from the wrong columns | Strategies saw wrong context | Set from the right columns / tracked from trade events |
| **Orders never cancelled**; **one trade could fill every crossed resting order up to its full size** | A requoting market maker built a grid of stale orders that small trades filled many times over | Cancel/replace (`Order(replace=True)`, `Cancel(tag)`, with latency) and trade size consumed best price first |

Market maker, all 6 days:

| Engine | 6-day net | Test day net | Fills |
|---|---|---|---|
| Phase 3 as reported | −$5,817 (accounting bug) | −$242.76 | 306,783 |
| Phase 3, corrected accounting | **−$9,499.56** | −$267.29 | 306,783 |
| **Fixed engine** | **−$1,198.94** | **−$41.35** | 39,528 |

About 87% of the Phase 3 loss came from the fill model, not the strategy. The
old behaviour is still available (`--legacy-fill-model --param
replace_quotes=False`) and reproduces −$9,499.56 exactly, with the same fill
hash.

## 11. Caveats and known issues

- **Uptime clock.** `recv_ts_ns` comes from `asyncio.get_event_loop().time()`
  in the recorder: machine uptime (~5.9 × 10¹⁴ ns), not wall-clock time.
  Consequences: splits are ordered by date, not timestamp (a reboot would
  reset the clock); there are no time-of-day features; and the engine's daily
  loss-halt bucket (`ts // 86400e9`) doesn't align with UTC days.
- **`microprice` is broken in the feature data** (e.g. −15.6 where ~84,446 is
  expected). Excluded from model features, but strategies still receive it via
  the context.
- **`timestamp_ns` is always 0** (`compute_metrics()` called with the default
  `ts=0`). Excluded automatically as a constant column.
- **VWAP has no time pacing.** With real depth now reaching it, it sends a
  slice on every event and finishes its target within seconds.
- **Per-fill win rate is meaningless for one-directional strategies** (TWAP,
  VWAP, iceberg, mean reversion): fills that only open a position show just
  their fee, so they count as losses.
- **Net P&L differs by up to $0.28** between the comparison table
  (`metrics.total_return_usd`) and the per-day figures for strategies that
  cross the spread; maker-only strategies match to the cent. Unresolved.
- **Small sample.** One symbol, six days, one test day. The test day has now
  been looked at, so it can no longer serve as an untouched test set.
- **The 2 bps maker fee is an assumption** and should be checked against the
  real fee tier.

## 12. Deliberately out of scope

No deep learning (LSTM / Transformer); single symbol (BTCUSDT); batch
retraining only, no online learning; batch backtests only, no live A/B
testing; existing features only (51 of the 67 columns), no new feature
engineering; reasonable hyperparameters, no large-scale search. MLflow
tracking and a model registry (planned Session 6) were not built.

## 13. How to reproduce

From the repo root in the `abyss` environment
(`mamba install -c conda-forge lightgbm scikit-learn`):

```bash
python -m pytest tests -q
bash scripts/run_phase4.sh 2>&1 | tee data/ml/phase4_run.log   # Sessions 1–5 + report, ~50 min
```

Or step by step:

```bash
python3 scripts/build_ml_dataset.py --horizon-report      # tie fraction per horizon
python3 scripts/build_ml_dataset.py --horizon-ms 5000     # data/ml/{train,val,test}.parquet
python3 scripts/rerun_baseline.py --out-dir data/backtest_reports/baseline_v3
python3 scripts/train_midprice.py                         # data/ml/models/midprice/
python3 scripts/train_regime.py                           # data/ml/models/regime/
python3 scripts/train_adverse.py                          # data/ml/models/adverse/
python3 scripts/predict_ml.py                             # data/ml/predictions/
python3 scripts/backtest_ml.py                            # data/ml/reports/session5/
python3 scripts/ml_comparison_report.py                   # data/ml/reports/ml_comparison/
```

Reports: `data/ml/reports/ml_comparison/ml_report.html` (charts, importance,
SHAP, heatmap) and `comparison.html` (all strategies, with ML and control rows).

## 14. Next: Phase 4b

1. **Fix the economics first** — set `maker_fee_bps` to the real fee tier and
   revisit the quote distance. This matters more than any model.
2. **Record fresh days** and keep them unseen; they become the new test set.
3. **Fix the targets before building**: thresholds, control, metrics.
4. **Then build**: a strategy that uses queue imbalance directly (pull the
   quote on the side about to be run over), markout v2, and a resolution of
   the Sharpe validity gate.
5. **Judge once**, on the fresh days.
