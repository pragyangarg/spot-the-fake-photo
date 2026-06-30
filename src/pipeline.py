"""
Shared pipeline glue: turn an image into one feature vector, and a
scikit-learn-native Pipeline (PartialPCA -> StandardScaler -> classifier)
that train.py fits/cross-validates and predict.py loads + reuses, so the two
scripts can never disagree about what math is being done.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA

from . import features as classic_features

CLASSIC_DIM = classic_features.N_FEATURES
_cnn_warned = []


def build_vector(image_path: str, use_cnn: bool = True) -> np.ndarray:
    """Classic forensic features, optionally concatenated with a pretrained
    MobileNetV2 embedding. Always returns a 1D np.float32 array."""
    feats = classic_features.extract_features(image_path)

    if not use_cnn:
        return feats

    try:
        from . import embeddings as cnn_embeddings

        emb = cnn_embeddings.embed(image_path)
        return np.concatenate([feats, emb]).astype(np.float32)
    except ImportError:
        if not _cnn_warned:
            warnings.warn(
                "torch/torchvision not installed -- falling back to classic "
                "forensic features only. Run `pip install -r requirements.txt` "
                "for the full (more accurate) pipeline.",
                stacklevel=2,
            )
            _cnn_warned.append(True)
        return feats


class PartialPCA(BaseEstimator, TransformerMixin):
    """Leaves the first `classic_dim` columns untouched (they're already a
    small, hand-designed, meaningful feature set) and runs PCA only on the
    remaining columns (the high-dimensional CNN embedding), to avoid 1280
    CNN dimensions drowning out 12 classic ones and to avoid overfitting a
    ~100-image dataset. n_components is clamped to whatever is actually
    valid for the data seen at fit time (important inside cross-validation,
    where folds are small)."""

    def __init__(self, classic_dim: int, n_components: int = 24):
        self.classic_dim = classic_dim
        self.n_components = n_components

    def fit(self, X, y=None):
        X = np.asarray(X)
        cnn_part = X[:, self.classic_dim:]
        if cnn_part.shape[1] == 0:
            self.pca_ = None
            return self
        n_comp = max(1, min(self.n_components, cnn_part.shape[0] - 1, cnn_part.shape[1]))
        self.pca_ = PCA(n_components=n_comp, random_state=0)
        self.pca_.fit(cnn_part)
        return self

    def transform(self, X):
        X = np.asarray(X)
        classic_part = X[:, : self.classic_dim]
        if self.pca_ is None:
            return classic_part
        cnn_part = X[:, self.classic_dim:]
        cnn_reduced = self.pca_.transform(cnn_part)
        return np.concatenate([classic_part, cnn_reduced], axis=1)
