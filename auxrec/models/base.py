"""The contract every recommender honours.

``fit(X_train, ds)`` then ``recommend(seed_block, k) -> list[np.ndarray]``.

The base class owns three things that are easy to get subtly wrong, so no
subclass gets to reimplement them:

1. **Seed exclusion.**  Recommending a track the playlist already contains is
   free credit that never counts as a hit but does push a real candidate off
   the list.  Forgetting it is the single most common recsys evaluation bug and
   it flatters popularity baselines most of all.
2. **Top-k selection.**  ``argpartition`` then sort the survivors — O(n) instead
   of sorting a 300k-wide score row per playlist.
3. **Chunking.**  A dense score block is ``chunk x n_tracks`` floats; the chunk
   size is chosen from a memory budget rather than hard-coded, so the same code
   runs on a laptop and on the full catalogue.
"""
from __future__ import annotations

import abc
import time
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from ..data.schema import Dataset
from ..utils import LOG


class Recommender(abc.ABC):
    name: str = "recommender"
    #: soft cap on the dense score block in megabytes
    score_block_mb: float = 200.0

    def __init__(self) -> None:
        self.n_items: int = 0
        self.fit_seconds: float = 0.0

    # ---- interface -------------------------------------------------------
    @abc.abstractmethod
    def _fit(self, X: sp.csr_matrix, ds: Dataset) -> None:
        ...

    @abc.abstractmethod
    def _score(self, seeds: sp.csr_matrix) -> np.ndarray:
        """Dense scores for a small block of query playlists: (n_queries, n_items)."""

    # ---- driver ----------------------------------------------------------
    def fit(self, X: sp.csr_matrix, ds: Dataset) -> "Recommender":
        t0 = time.perf_counter()
        self.n_items = X.shape[1]
        self._fit(X.tocsr(), ds)
        self.fit_seconds = time.perf_counter() - t0
        LOG.info("fitted %s in %.1fs", self.name, self.fit_seconds)
        return self

    def _chunk_size(self, requested: int) -> int:
        budget_rows = max(1, int(self.score_block_mb * 1e6 / (4 * max(1, self.n_items))))
        return max(1, min(requested, budget_rows))

    def recommend(self, seeds: sp.csr_matrix, k: int = 50,
                  exclude_seen: bool = True) -> list[np.ndarray]:
        seeds = seeds.tocsr()
        out: list[np.ndarray] = []
        step = self._chunk_size(seeds.shape[0])
        for start in range(0, seeds.shape[0], step):
            block = seeds[start:start + step]
            scores = np.asarray(self._score(block), dtype=np.float32)
            if exclude_seen:
                mask_seen(scores, block)
            out.extend(top_k(scores, k))
        return out


def mask_seen(scores: np.ndarray, seeds: sp.csr_matrix) -> None:
    """In-place: make already-in-playlist tracks unrecommendable."""
    for i in range(seeds.shape[0]):
        cols = seeds.indices[seeds.indptr[i]:seeds.indptr[i + 1]]
        if cols.size:
            scores[i, cols] = -np.inf


def top_k(scores: np.ndarray, k: int) -> list[np.ndarray]:
    """Top-k indices per row, highest score first, ties broken by item index."""
    n_items = scores.shape[1]
    kk = min(k, n_items)
    part = np.argpartition(-scores, kth=kk - 1, axis=1)[:, :kk]
    rows = np.arange(scores.shape[0])[:, None]
    ordered = np.take_along_axis(part, np.argsort(-scores[rows, part], axis=1), axis=1)
    return [ordered[i] for i in range(ordered.shape[0])]


class RandomRecommender(Recommender):
    """Not a model — the harness's own unit test.

    Written before any real recommender existed: if the harness scores this
    above chance, the harness is broken, not the model.
    """
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def _fit(self, X: sp.csr_matrix, ds: Dataset) -> None:
        pass

    def _score(self, seeds: sp.csr_matrix) -> np.ndarray:
        return self.rng.random((seeds.shape[0], self.n_items), dtype=np.float32)
