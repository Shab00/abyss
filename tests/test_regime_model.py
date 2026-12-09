#!/usr/bin/env python3
"""Session 3: regime GMM — ordering, determinism, causal smoothing, transitions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import pytest

from abyss.ml.models.regime import (
    VolatilityRegimeClassifier, min_diagonal, persistence, transition_matrix,
)
from synth_data import make_day


@pytest.fixture(scope="module")
def days():
    return {d: make_day(d, n=12_000)[0] for d in ("20260919", "20260920", "20260924")}


@pytest.fixture(scope="module")
def clf(days):
    train = pd.concat([days["20260919"], days["20260920"]], ignore_index=True)
    return VolatilityRegimeClassifier(4).fit(train)


def test_centroids_ordered_by_volatility(clf):
    vol = clf.centroids()["volatility_60"].to_numpy()
    assert np.all(np.diff(vol) > 0)
    assert list(clf.centroids().index) == ["LOW", "NORMAL", "HIGH", "EXTREME"]


def test_finds_the_busy_stretches(clf, days):
    """Synthetic busy periods (more moves, higher vpin) -> the top regimes."""
    df = days["20260924"]
    lab = clf.predict_regime(df)
    busy = (np.sin(np.arange(len(df)) / 1500.0 + 5) > 0.6)
    assert lab[busy].mean() > lab[~busy].mean() + 0.5


def test_deterministic_fit_and_reload(days, clf, tmp_path):
    train = pd.concat([days["20260919"], days["20260920"]], ignore_index=True)
    again = VolatilityRegimeClassifier(4).fit(train)
    test = days["20260924"]
    assert np.array_equal(clf.predict_regime(test), again.predict_regime(test))
    clf.save(tmp_path / "r")
    r = VolatilityRegimeClassifier.load(tmp_path / "r")
    assert np.array_equal(clf.predict_regime(test), r.predict_regime(test))


def test_smoothing_is_causal(clf, days):
    """Changing rows after t must not change the regime at t."""
    df = days["20260924"].copy()
    a = clf.predict_regime(df)
    df.loc[6000:, "vpin"] = 0.99
    df.loc[6000:, "cancel_intensity_60"] = 5.0
    b = clf.predict_regime(df)
    assert np.array_equal(a[:6000], b[:6000])


def test_smoothing_reduces_switching(clf, days):
    df = days["20260924"]
    raw = clf.predict_regime(df, smooth=False)
    sm = clf.predict_regime(df, smooth=True)
    assert persistence(sm) >= persistence(raw)


def test_zero_volatility_does_not_blow_up(clf, days):
    df = days["20260924"].copy()
    df["volatility_60"] = 0.0
    z = clf.scaler.transform(clf._matrix(df))
    assert np.isfinite(z).all() and np.abs(z[:, 0]).max() < 50


def test_missing_vpin_is_filled(clf, days):
    df = days["20260924"].copy()
    df.loc[:500, "vpin"] = np.nan
    assert np.isfinite(clf.predict_proba(df)).all()


def test_transition_matrix_and_min_diagonal():
    lab = np.array([0] * 98 + [1] * 2 + [0] * 900)
    tm = transition_matrix(lab, 2)
    np.testing.assert_allclose(tm.sum(axis=1), [1.0, 1.0])
    # regime 1 is 0.2% of the day -> excluded from the test
    assert min_diagonal(tm, lab, min_share=0.01) == pytest.approx(tm[0, 0])
    assert persistence(lab) == pytest.approx(1 - 2 / 999)
