#!/usr/bin/env python3
"""Session 2: midprice model training, determinism, persistence, CV."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import pytest

from abyss.ml.dataset import SplitConfig, build_splits
from abyss.ml.eval import calibration_table, latency_benchmark
from abyss.ml.models.midprice import MidpriceDirectionPredictor, walk_forward_cv
from synth_data import DAYS, write_days


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    feats = write_days(root, n=15_000)
    sp, meta = build_splits(SplitConfig(features_dir=feats, horizon_ms=5000))
    return sp, meta


def test_learns_the_planted_signal(splits):
    sp, meta = splits
    m = MidpriceDirectionPredictor(meta["feature_columns"]).fit(sp["train"], sp["val"])
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(sp["val"]["y_dir"], m.predict_proba(sp["val"]))
    assert auc > 0.51
    assert m.feature_importance().index[0] in ("imbalance_bps", "imbalance_mean_5",
                                               "imbalance_mean_20", "imbalance_mean_60")


def test_same_seed_identical_predictions(splits):
    sp, meta = splits
    f = meta["feature_columns"]
    a = MidpriceDirectionPredictor(f).fit(sp["train"], num_boost_round=30).predict_proba(sp["val"])
    b = MidpriceDirectionPredictor(f).fit(sp["train"], num_boost_round=30).predict_proba(sp["val"])
    assert np.array_equal(a, b)


def test_save_load_identical(splits, tmp_path):
    sp, meta = splits
    m = MidpriceDirectionPredictor(meta["feature_columns"]).fit(sp["train"], num_boost_round=30)
    m.save(tmp_path / "m", {"train_days": list(DAYS[:4])})
    r = MidpriceDirectionPredictor.load(tmp_path / "m")
    assert np.array_equal(m.predict_proba(sp["val"]), r.predict_proba(sp["val"]))
    assert r.metadata["train_days"] == list(DAYS[:4])
    assert r.features == meta["feature_columns"]


def test_predict_one_matches_batch(splits):
    sp, meta = splits
    f = meta["feature_columns"]
    m = MidpriceDirectionPredictor(f).fit(sp["train"], num_boost_round=30)
    x = sp["val"][f].to_numpy(dtype=np.float32)[:5]
    np.testing.assert_allclose([m.predict_one(r) for r in x], m.predict_proba(x), rtol=1e-6)


def test_walk_forward_cv_four_folds_by_date(splits):
    sp, meta = splits
    trainval = pd.concat([sp["train"], sp["val"]], ignore_index=True)
    folds = walk_forward_cv(trainval, DAYS[:5], meta["feature_columns"])
    assert [f.val_day for f in folds] == list(DAYS[1:5])
    for f in folds:
        assert max(f.train_days) < f.val_day
        assert DAYS[5] not in f.train_days


def test_latency_benchmark_shape(splits):
    sp, meta = splits
    f = meta["feature_columns"]
    m = MidpriceDirectionPredictor(f).fit(sp["train"], num_boost_round=30)
    lat = latency_benchmark(m.predict_one, sp["val"][f].to_numpy()[:100], n=200)
    assert lat["n"] == 200 and 0 < lat["p50_us"] <= lat["p99_us"]


def test_calibration_table():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 5000)
    y = (rng.uniform(0, 1, 5000) < p).astype(float)
    t = calibration_table(y, p)
    assert len(t) == 10
    assert np.corrcoef(t["mean_pred"], t["observed"])[0, 1] > 0.9
