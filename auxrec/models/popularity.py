"""The popularity baseline. The most important model in the repo.

Why it matters more than it looks
---------------------------------
Music consumption is violently head-heavy: a low single-digit percentage of
tracks absorbs most listening.  "Recommend the globally most-added tracks the
playlist doesn't already have" is therefore a *strong* recommender that costs
one ``sum`` over the training matrix and zero inference compute.  Any model
that cannot beat it — decisively, with a confidence interval that clears zero —
is not earning its complexity.

This is why the lift table starts here and why the first interview answer is
"the baseline was popularity, and here is what it scored".
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..data.schema import Dataset
from .base import Recommender


class PopularityRecommender(Recommender):
    name = "popularity"

    def __init__(self, damping: float = 0.0) -> None:
        """``damping`` > 0 shrinks the head (score = count ** (1 - damping))."""
        super().__init__()
        self.damping = float(damping)
        self.scores_: np.ndarray | None = None

    def _fit(self, X: sp.csr_matrix, ds: Dataset) -> None:
        counts = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        self.scores_ = counts ** (1.0 - self.damping) if self.damping else counts

    def _score(self, seeds: sp.csr_matrix) -> np.ndarray:
        assert self.scores_ is not None, "call fit() first"
        return np.tile(self.scores_, (seeds.shape[0], 1))


class ArtistPopularityRecommender(Recommender):
    """A sharper baseline: popular tracks *by artists already in the playlist*.

    Included because "did you beat popularity?" has an obvious follow-up —
    "did you beat the trivial content rule anyone would write in an afternoon?"
    A collaborative model that only matches this is mostly rediscovering artist
    identity, which is not worth an ALS factorisation.
    """
    name = "artist-popularity"

    def __init__(self, backoff: float = 1e-3) -> None:
        super().__init__()
        self.backoff = backoff
        self.pop_: np.ndarray | None = None
        self.artist_of_: np.ndarray | None = None
        self.n_artists_: int = 0

    def _fit(self, X: sp.csr_matrix, ds: Dataset) -> None:
        self.pop_ = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        codes = ds.tracks.artist_name.astype("category").cat.codes.to_numpy()
        self.artist_of_ = codes.astype(np.int32)
        self.n_artists_ = int(codes.max()) + 1 if codes.size else 0
        # sparse item -> artist indicator, used to spread seed mass over artists
        self.item_artist_ = sp.csr_matrix(
            (np.ones(codes.size, dtype=np.float32),
             (np.arange(codes.size), codes)),
            shape=(codes.size, self.n_artists_),
        )

    def _score(self, seeds: sp.csr_matrix) -> np.ndarray:
        assert self.pop_ is not None
        artist_hits = (seeds @ self.item_artist_).toarray()        # (q, n_artists)
        per_item = artist_hits[:, self.artist_of_]                  # (q, n_items)
        return (per_item + self.backoff) * self.pop_[None, :]
