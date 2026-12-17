#!/usr/bin/env python3
"""Session 7: comparison table with ML/control rows, charts, SHAP, net curve."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import pytest

from abyss.ml.report import (
    correlation_heatmap, net_pnl_curve, plot_importance, plot_net_pnl_bars, shap_importance,
)
from abyss.strategy.report import generate_comparison_report


def fake(name, net, fills=100, gross=None):
    return SimpleNamespace(
        strategy_name=name, gross_pnl_usd=gross if gross is not None else net + 5,
        fill_count=fills, win_rate=0.5, profit_factor=1.0, turnover_usd=1000.0,
        metrics=SimpleNamespace(total_return_usd=net, max_drawdown_pct=-0.01))


def _summary(path):
    import re
    h = path.read_text()
    return re.sub("<[^>]+>", "", re.search(r'<div class="summary">(.*?)</div>', h, re.S).group(1))


def test_comparison_without_kinds_is_unchanged(tmp_path):
    out = tmp_path / "c.html"
    generate_comparison_report([fake("market_maker", -41.0), fake("twap", -20.0)], out)
    h = out.read_text()
    assert "<th>Type</th>" not in h
    assert "No strategy was profitable after fees" in h


def test_comparison_with_ml_and_control(tmp_path):
    out = tmp_path / "c.html"
    res = [fake("market_maker", -41.35), fake("twap", -20.0),
           fake("ml_market_maker", -20.19, 86), fake("mm_random_skip", 18.4, 78),
           fake("mm_random_skip", 13.8, 131)]
    generate_comparison_report(res, out,
                               labels=["market_maker", "twap", "ML", "ctl 0", "ctl 1"],
                               kinds=["rules", "rules", "ml", "control", "control"])
    h = out.read_text()
    assert "<th>Type</th>" in h and h.count(">Control<") == 2 and h.count(">ML<") >= 1
    s = _summary(out)
    assert "does not beat it, so its improvement over the baseline comes from trading less" in s


def test_verdict_when_ml_beats_control(tmp_path):
    out = tmp_path / "c.html"
    generate_comparison_report([fake("market_maker", -41.0), fake("ml", 30.0), fake("c", 5.0)], out,
                               labels=["market_maker", "ML", "c"], kinds=["rules", "ml", "control"])
    assert "adds information beyond trading less" in _summary(out)


def test_verdict_when_ml_beats_nothing(tmp_path):
    out = tmp_path / "c.html"
    generate_comparison_report([fake("market_maker", -25.0), fake("ml", -100.0), fake("c", 1.0)], out,
                               labels=["market_maker", "ML", "c"], kinds=["rules", "ml", "control"])
    assert "random skipping did better" in _summary(out)


def test_labels_must_match(tmp_path):
    with pytest.raises(ValueError):
        generate_comparison_report([fake("a", 1.0)], tmp_path / "x.html", labels=["a", "b"], kinds=["rules"])


def test_shap_sums_to_raw_prediction():
    import lightgbm as lgb
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 4)).astype(np.float32)
    y = (x[:, 0] + 0.3 * x[:, 1] + rng.normal(0, 1, 3000) > 0).astype(float)
    b = lgb.train({"objective": "binary", "verbose": -1, "seed": 1}, lgb.Dataset(x, y), 40)
    contrib = b.predict(x[:100], pred_contrib=True)
    np.testing.assert_allclose(contrib.sum(axis=1), b.predict(x[:100], raw_score=True), rtol=1e-5)
    s = shap_importance(b, x, ["a", "b", "c", "d"])
    assert s.sum() == pytest.approx(1.0) and s.index[0] == "a"


def test_net_curve_is_gross_minus_fees_so_far():
    eq = pd.DataFrame({"recv_ts_ns": [1, 2, 3, 4], "total_pnl": [0.0, 1.0, 2.0, 1.5]})
    fills = pd.DataFrame({"recv_ts_ns": [2, 3], "notional": [10_000.0, 10_000.0],
                          "is_maker": [True, False]})
    c = net_pnl_curve(SimpleNamespace(equity=eq, fills=fills), 2.0, 2.0)
    assert list(c["net"].round(6)) == [0.0, -1.0, -2.0, -2.5]


def test_charts_render():
    rows = pd.DataFrame({"label": ["a", "b", "c"], "kind": ["rules", "ml", "control"],
                         "net_usd": [-5.0, 2.0, 1.0], "fills": [10, 5, 5]})
    assert len(plot_net_pnl_bars(rows, "t")) > 1000
    imp = pd.Series([0.5, 0.3, 0.2], index=["x", "y", "z"])
    assert len(plot_importance(imp, "t", "gain")) > 1000
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), columns=["x", "y", "z"])
    assert len(correlation_heatmap(df, ["x", "y", "z"], "t")) > 1000
