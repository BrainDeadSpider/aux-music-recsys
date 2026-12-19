"""Item-item collaborative filtering on playlist co-occurrence.

Similarity
----------
For tracks *i* and *j* with playlist counts ``c_i``, ``c_j`` and co-occurrence
``c_ij``::

    sim(i, j) = c_ij / (c_i^alpha * c_j^(1-alpha) + shrink)

Two knobs, both of which exist to fight the same enemy — popularity leaking in
and turning the "similar tracks" list back into a top-chart list:

* ``alpha`` (``popularity_damping``, 0.5 = cosine): asymmetric normalisation.
  At ``alpha = 0.5`` this is cosine similarity on the binary item vectors.
  Pushing ``alpha`` above 0.5 penalises popular *neighbours*, pushing it below
  penalises popular *candidates*.
* ``shrink``: an additive prior that pulls similarities computed from very few
  co-occurrences toward zero.  Two obscure tracks that share three playlists
  score a perfect 1.0 without it, which is noise wearing a confidence suit.

We then keep only the top ``K`` neighbours per item.  This is not merely a
memory optimisation: truncation is itself a denoiser, and it turns a dense
``n_items^2`` object into something that fits and multiplies fast.

Scoring a playlist is one sparse matmul: ``seed_indicator @ S``.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..config import ItemItemCfg
from ..data.schema import Dataset
from ..utils import LOG
from .base import Recommender


class ItemItemCF(Recommender):
    name = "item-item CF"

    def __init__(self, cfg: ItemItemCfg | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ItemItemCfg()
        self.S_: sp.csr_matrix | None = None

    def _fit(self, X: sp.csr_matrix, ds: Dataset) -> None:
        Xc = X.tocsc().astype(np.float32)
        counts = np.asarray(Xc.sum(axis=0)).ravel().astype(np.float32)
        counts = np.maximum(counts, 1e-6)
        a = float(self.cfg.popularity_damping)
        norm_i = counts ** a
        norm_j = counts ** (1.0 - a)

        n = X.shape[1]
        XT = Xc.T.tocsr()                       # (items, playlists)
        blocks: list[sp.csr_matrix] = []
        bs = int(self.cfg.block_size)
        for start in range(0, n, bs):
            stop = min(start + bs, n)
            # co-occurrence of this block of items against all items
            C = (XT[start:stop] @ Xc).tocsr().astype(np.float32)
            C.setdiag(0) if C.shape[0] == C.shape[1] else None
            # zero the diagonal for the block (item is always its own neighbour)
            _zero_block_diagonal(C, start)
            C.eliminate_zeros()
            # normalise
            row_scale = 1.0 / (norm_i[start:stop] + 1e-9)
            C = sp.diags(row_scale.astype(np.float32)) @ C
            C = C @ sp.diags((1.0 / (norm_j + float(self.cfg.shrinkage) + 1e-9)).astype(np.float32))
            blocks.append(_truncate_rows(C.tocsr(), self.cfg.top_k_neighbours))
            if (start // bs) % 10 == 0:
                LOG.debug("item-item: %d/%d items", stop, n)

        self.S_ = sp.vstack(blocks, format="csr").astype(np.float32)
        LOG.info("item-item similarity: %d items, %d stored neighbours (%.1f/item)",
                 n, self.S_.nnz, self.S_.nnz / max(1, n))

    def _score(self, seeds: sp.csr_matrix) -> np.ndarray:
        assert self.S_ is not None, "call fit() first"
        return np.asarray((seeds @ self.S_).todense(), dtype=np.float32)


def _zero_block_diagonal(C: sp.csr_matrix, offset: int) -> None:
    """Zero entries where the global column equals the global row."""
    C = C.tocsr()
    for r in range(C.shape[0]):
        lo, hi = C.indptr[r], C.indptr[r + 1]
        cols = C.indices[lo:hi]
        hit = np.flatnonzero(cols == (r + offset))
        if hit.size:
            C.data[lo + hit] = 0.0


def _truncate_rows(M: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Keep only the k largest entries in every row."""
    M = M.tocsr()
    data, indices, indptr = [], [], [0]
    for r in range(M.shape[0]):
        lo, hi = M.indptr[r], M.indptr[r + 1]
        d, c = M.data[lo:hi], M.indices[lo:hi]
        if d.size > k:
            keep = np.argpartition(-d, kth=k - 1)[:k]
            d, c = d[keep], c[keep]
        order = np.argsort(-d)
        data.append(d[order])
        indices.append(c[order])
        indptr.append(indptr[-1] + d.size)
    return sp.csr_matrix(
        (np.concatenate(data) if data else np.array([], np.float32),
         np.concatenate(indices) if indices else np.array([], np.int32),
         np.asarray(indptr)),
        shape=M.shape,
    )
