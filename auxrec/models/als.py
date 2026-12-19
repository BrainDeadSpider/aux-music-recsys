"""ALS on implicit feedback (Hu, Koren & Volinsky 2008).

The model
---------
Playlist–track "clicks" are *implicit*: a track being in a playlist is evidence
of preference, but a track being absent is **not** evidence of dislike — it is
overwhelmingly evidence of never having been seen.  HKV handles this by fitting
every cell of the matrix, including the zeros, but weighting them::

    preference  p_ui = 1 if the track is in the playlist else 0
    confidence  c_ui = 1 + alpha * r_ui

so the zeros pull weakly toward 0 and the ones pull hard toward 1.  That is the
whole reason ALS is used here rather than an explicit-feedback SVD: there are no
negatives to hold out.

Cold fold-in (why it is written out by hand here)
------------------------------------------------
Our evaluation protocol is *strong generalisation* — held-out playlists are not
in the training matrix, so they have no fitted factor vector.  Given fixed item
factors ``V`` and a seed set ``S``, the optimal playlist vector is the ridge
solution::

    u = (VᵀCV + λI)⁻¹ VᵀCp
      = (VᵀV + α·V_Sᵀ V_S + λI)⁻¹ · (1 + α)·Σ_{i∈S} v_i

``VᵀV`` is computed once for all queries; only the ``|S| x f`` part changes per
playlist.  That identity is the actual content of the HKV paper's efficiency
argument, and it is worth being able to derive at a whiteboard.

Two backends
------------
``implicit`` (Cython + BLAS, multithreaded) for real runs, and a compact numpy
reference implementation used to verify it on small data.  Having written the
solver is the difference between "I called a library" and "I know what the
library does".
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..config import ALSCfg
from ..data.schema import Dataset
from ..utils import LOG
from .base import Recommender


class ALSRecommender(Recommender):
    name = "ALS"

    def __init__(self, cfg: ALSCfg | None = None, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg or ALSCfg()
        self.seed = seed
        self.item_factors_: np.ndarray | None = None   # (n_items, f)
        self.VtV_: np.ndarray | None = None
        self.backend_used_: str = ""

    # ---- fit -------------------------------------------------------------
    def _fit(self, X: sp.csr_matrix, ds: Dataset) -> None:
        backend = self.cfg.backend
        if backend == "implicit":
            try:
                self.item_factors_ = _fit_implicit(X, self.cfg, self.seed)
                self.backend_used_ = "implicit"
            except Exception as exc:                      # pragma: no cover
                LOG.warning("implicit backend unavailable (%s) — falling back to numpy ALS", exc)
                backend = "numpy"
        if backend != "implicit":
            self.item_factors_ = fit_als_numpy(
                X, factors=self.cfg.factors, reg=self.cfg.regularization,
                alpha=self.cfg.alpha, iterations=self.cfg.iterations, seed=self.seed)
            self.backend_used_ = "numpy"

        V = self.item_factors_
        self.VtV_ = (V.T @ V).astype(np.float64)
        LOG.info("ALS fitted via %s: %d factors, %d items", self.backend_used_,
                 V.shape[1], V.shape[0])

    # ---- inference -------------------------------------------------------
    def fold_in(self, seeds: sp.csr_matrix) -> np.ndarray:
        """Ridge-solve a playlist factor for each row of ``seeds``."""
        assert self.item_factors_ is not None and self.VtV_ is not None
        V = self.item_factors_.astype(np.float64)
        f = V.shape[1]
        A0 = self.VtV_ + self.cfg.regularization * np.eye(f)
        alpha = float(self.cfg.alpha)
        U = np.zeros((seeds.shape[0], f), dtype=np.float64)
        for i in range(seeds.shape[0]):
            cols = seeds.indices[seeds.indptr[i]:seeds.indptr[i + 1]]
            if cols.size == 0:
                continue
            Vs = V[cols]                                  # (|S|, f)
            A = A0 + alpha * (Vs.T @ Vs)
            b = (1.0 + alpha) * Vs.sum(axis=0)
            U[i] = np.linalg.solve(A, b)
        return U.astype(np.float32)

    def _score(self, seeds: sp.csr_matrix) -> np.ndarray:
        assert self.item_factors_ is not None
        U = self.fold_in(seeds)
        return (U @ self.item_factors_.T).astype(np.float32)

    # ---- utilities used by the conversational layer ----------------------
    def item_embeddings(self, l2_normalise: bool = True) -> np.ndarray:
        assert self.item_factors_ is not None
        V = self.item_factors_.astype(np.float32)
        if l2_normalise:
            n = np.linalg.norm(V, axis=1, keepdims=True)
            V = V / np.maximum(n, 1e-9)
        return V


# --------------------------------------------------------------------------- #
# backends
# --------------------------------------------------------------------------- #
def _fit_implicit(X: sp.csr_matrix, cfg: ALSCfg, seed: int) -> np.ndarray:
    import implicit
    from implicit.als import AlternatingLeastSquares

    kwargs = dict(factors=cfg.factors, regularization=cfg.regularization,
                  iterations=cfg.iterations, random_state=seed,
                  use_gpu=False)
    try:
        model = AlternatingLeastSquares(alpha=cfg.alpha, **kwargs)
        data = X.astype(np.float32)
    except TypeError:
        # older implicit: alpha is applied by scaling the confidence matrix
        model = AlternatingLeastSquares(**kwargs)
        data = (X * cfg.alpha).astype(np.float32)
    if cfg.num_threads:
        try:
            model.num_threads = cfg.num_threads
        except Exception:
            pass
    model.fit(data, show_progress=False)
    V = np.asarray(model.item_factors)
    if hasattr(V, "to_numpy"):                            # gpu array guard
        V = V.to_numpy()
    return np.ascontiguousarray(V, dtype=np.float32)


def fit_als_numpy(X: sp.csr_matrix, factors: int = 64, reg: float = 0.05,
                  alpha: float = 40.0, iterations: int = 15,
                  seed: int = 0) -> np.ndarray:
    """Reference ALS. Correct, readable, slow — used to verify the fast path."""
    rng = np.random.default_rng(seed)
    n_u, n_i = X.shape
    U = 0.01 * rng.standard_normal((n_u, factors))
    V = 0.01 * rng.standard_normal((n_i, factors))
    Xc = X.tocsc()
    eye = reg * np.eye(factors)

    def _solve_side(M: sp.csr_matrix, fixed: np.ndarray, n_rows: int) -> np.ndarray:
        FtF = fixed.T @ fixed
        out = np.zeros((n_rows, factors))
        base = FtF + eye
        for r in range(n_rows):
            cols = M.indices[M.indptr[r]:M.indptr[r + 1]]
            if cols.size == 0:
                continue
            Fs = fixed[cols]
            A = base + alpha * (Fs.T @ Fs)
            b = (1.0 + alpha) * Fs.sum(axis=0)
            out[r] = np.linalg.solve(A, b)
        return out

    for it in range(iterations):
        U = _solve_side(X.tocsr(), V, n_u)
        V = _solve_side(Xc.T.tocsr(), U, n_i)
        if it % 5 == 0:
            LOG.debug("numpy ALS iteration %d/%d", it + 1, iterations)
    return np.ascontiguousarray(V, dtype=np.float32)
