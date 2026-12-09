"""Volatility regime classifier (Phase 4 Session 3).

A Gaussian mixture on four slow-moving market-state features, fitted on the
training days only. Components are ordered by volatility so labels mean the
same thing on every day: 0 = LOW ... n-1 = the most volatile regime.

Raw per-snapshot GMM labels flicker, so predictions are smoothed causally:
the posterior probabilities are averaged over the last `smoothing_window`
snapshots (this row and earlier only) before taking the argmax. Smoothing
restarts each day because predict() is called per day.

Features (all present in the real Parquet):
    volatility_60, spread_mean_60, vpin, cancel_intensity_60
The plan named spread_bps and cancel_intensity; their 60-snapshot means are
used instead because a regime is a slow state and the instantaneous values
are mostly noise at 100 ms.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

REGIME_FEATURES = ("volatility_60", "spread_mean_60", "vpin", "cancel_intensity_60")
LOG_FEATURES = ("volatility_60", "spread_mean_60", "cancel_intensity_60")
NAMES = {3: ["LOW", "NORMAL", "HIGH"], 4: ["LOW", "NORMAL", "HIGH", "EXTREME"]}


class VolatilityRegimeClassifier:
    def __init__(self, n_components: int = 4, smoothing_window: int = 50,
                 features: tuple = REGIME_FEATURES, seed: int = 0):
        self.n_components = n_components
        self.smoothing_window = smoothing_window
        self.features = tuple(features)
        self.seed = seed
        self.scaler: Optional[StandardScaler] = None
        self.gmm: Optional[GaussianMixture] = None
        self.order: Optional[np.ndarray] = None       # gmm component -> regime index
        self.fill_values: dict = {}
        self.log_offsets: dict = {}
        self.bic: float = float("nan")

    @property
    def names(self) -> list[str]:
        return NAMES.get(self.n_components, [f"R{i}" for i in range(self.n_components)])

    @property
    def top_regime(self) -> int:
        return self.n_components - 1

    # --- transform ----------------------------------------------------------

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise KeyError(f"regime features missing: {missing}")
        x = df[list(self.features)].astype(float).copy()
        for c in self.features:
            x[c] = x[c].fillna(self.fill_values.get(c, 0.0))
            if c in LOG_FEATURES:
                # offset = 10th percentile of positive training values, so the
                # many exact zeros (no move in 60 snapshots) sit just below the
                # smallest real values instead of at log(0) ~ -inf
                x[c] = np.log(x[c].clip(lower=0) + self.log_offsets.get(c, 1e-12))
        return x.to_numpy()

    # --- fit ----------------------------------------------------------------

    def fit(self, train: pd.DataFrame, max_rows: int = 300_000) -> "VolatilityRegimeClassifier":
        self.fill_values = {c: float(train[c].median()) for c in self.features}
        self.log_offsets = {}
        for c in LOG_FEATURES:
            if c in self.features:
                pos = train[c][train[c] > 0]
                self.log_offsets[c] = float(pos.quantile(0.10)) if len(pos) else 1e-12
        sample = train
        if len(train) > max_rows:   # deterministic subsample for speed
            sample = train.iloc[np.linspace(0, len(train) - 1, max_rows).astype(int)]
        x = self._matrix(sample)
        self.scaler = StandardScaler().fit(x)
        z = self.scaler.transform(x)
        self.gmm = GaussianMixture(self.n_components, covariance_type="full",
                                   random_state=self.seed, n_init=3, max_iter=300).fit(z)
        self.bic = float(self.gmm.bic(z))
        vol_idx = list(self.features).index("volatility_60")
        self.order = np.argsort(np.argsort(self.gmm.means_[:, vol_idx]))  # rank by volatility
        return self

    # --- predict ------------------------------------------------------------

    def predict_proba(self, df: pd.DataFrame, smooth: bool = True) -> np.ndarray:
        """Posteriors with columns in regime order (LOW ... top). One day at a time."""
        z = self.scaler.transform(self._matrix(df))
        post = self.gmm.predict_proba(z)
        ordered = np.zeros_like(post)
        ordered[:, self.order] = post
        if smooth and self.smoothing_window > 1:
            ordered = (pd.DataFrame(ordered)
                       .rolling(self.smoothing_window, min_periods=1).mean().to_numpy())
        return ordered

    def predict_regime(self, df: pd.DataFrame, smooth: bool = True) -> np.ndarray:
        return self.predict_proba(df, smooth).argmax(axis=1).astype(np.int8)

    def centroids(self) -> pd.DataFrame:
        """Component means in original units (log features exponentiated)."""
        means = self.scaler.inverse_transform(self.gmm.means_)
        df = pd.DataFrame(means, columns=list(self.features))
        for c in LOG_FEATURES:
            if c in df:
                df[c] = np.exp(df[c]) - self.log_offsets.get(c, 0.0)
        df["regime"] = self.order
        return df.sort_values("regime").set_index("regime").rename(index=dict(enumerate(self.names)))

    # --- persistence --------------------------------------------------------

    def save(self, out_dir: Path, extra_metadata: Optional[dict] = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "regime.pkl", "wb") as fh:
            pickle.dump({"scaler": self.scaler, "gmm": self.gmm, "order": self.order,
                         "fill_values": self.fill_values, "log_offsets": self.log_offsets}, fh)
        meta = {"model": "VolatilityRegimeClassifier", "n_components": self.n_components,
                "names": self.names, "features": list(self.features),
                "smoothing_window": self.smoothing_window, "seed": self.seed,
                "bic": self.bic, **(extra_metadata or {})}
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, model_dir: Path) -> "VolatilityRegimeClassifier":
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "metadata.json").read_text())
        obj = cls(meta["n_components"], meta["smoothing_window"], tuple(meta["features"]), meta["seed"])
        with open(model_dir / "regime.pkl", "rb") as fh:
            st = pickle.load(fh)
        obj.scaler, obj.gmm, obj.order = st["scaler"], st["gmm"], st["order"]
        obj.fill_values, obj.bic = st["fill_values"], meta["bic"]
        obj.log_offsets = st.get("log_offsets", {})
        obj.metadata = meta
        return obj


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def transition_matrix(labels: np.ndarray, n: int) -> np.ndarray:
    """Row-normalised P(next regime | current regime) between consecutive snapshots."""
    m = np.zeros((n, n))
    a, b = labels[:-1], labels[1:]
    np.add.at(m, (a, b), 1)
    rows = m.sum(axis=1, keepdims=True)
    return np.divide(m, rows, out=np.zeros_like(m), where=rows > 0)


def min_diagonal(tm: np.ndarray, labels: np.ndarray, min_share: float = 0.01) -> float:
    """Smallest self-transition probability among regimes with >= min_share of the day.

    A regime seen in 0.1% of snapshots has a handful of transitions, so its
    diagonal is noise; it is reported separately, not tested.
    """
    present = [i for i in np.unique(labels) if np.mean(labels == i) >= min_share]
    return float(min(tm[i, i] for i in present)) if present else float("nan")


def persistence(labels: np.ndarray) -> float:
    """Share of consecutive snapshot pairs with the same regime."""
    return float(np.mean(labels[1:] == labels[:-1])) if len(labels) > 1 else float("nan")


def feature_separation(clf: VolatilityRegimeClassifier, df: pd.DataFrame,
                       labels: np.ndarray) -> pd.Series:
    """ANOVA F statistic per feature across regimes, normalised to shares.

    A GMM has no gain importance; this says how strongly each feature
    separates the regimes it found.
    """
    from sklearn.feature_selection import f_classif
    z = clf.scaler.transform(clf._matrix(df))
    if len(np.unique(labels)) < 2:
        return pd.Series(0.0, index=list(clf.features))
    import warnings
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")      # constant features -> F undefined -> 0
        f, _ = f_classif(z, labels)
    f = np.nan_to_num(f)
    s = pd.Series(f, index=list(clf.features)).sort_values(ascending=False)
    return s / s.sum() if s.sum() > 0 else s
