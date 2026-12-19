"""Two-stage recommender: candidate generation → blended re-ranking.

This is the shape every production recommender converges on (Google's
"Recommendation Systems" course calls the stages retrieval / scoring /
re-ranking), and it exists for one reason: scoring 300k tracks with an
expensive model per request is unaffordable, while scoring 1,500 is free.

Stage 1 — candidate generation
    Cheap, high-recall, union of sources: ALS nearest neighbours from the
    folded-in playlist vector, item-item CF neighbours of the seed tracks, BM25
    hits if a text query is present, and a popularity floor so the pool is never
    empty for a cold playlist.

Stage 2 — blended re-ranking
    Each source's scores are **z-scored within the candidate pool** before
    blending.  This matters more than the weights do: raw ALS dot products,
    co-occurrence sums and BM25 scores live on incomparable scales, so summing
    them un-normalised silently hands the decision to whichever source happens
    to have the largest variance.  Reciprocal-rank fusion is offered as an
    alternative that ignores magnitudes entirely.

Weights are read from config and tuned on the **validation** split, never on
test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ..config import HybridCfg
from ..data.schema import Dataset
from ..utils import LOG
from .base import Recommender


def zscore(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    return (x - mu) / np.maximum(sd, 1e-9)


@dataclass
class Component:
    name: str
    model: Recommender
    weight: float


class HybridRecommender(Recommender):
    """Score-level fusion of several fitted recommenders.

    The components are expected to be already fitted; the hybrid does not refit
    them, so a sweep over weights costs nothing but the blend.
    """
    name = "hybrid"

    def __init__(self, components: list[Component], cfg: HybridCfg | None = None,
                 fusion: str = "zscore") -> None:
        super().__init__()
        self.components = [c for c in components if c.weight != 0.0]
        self.cfg = cfg or HybridCfg()
        self.fusion = fusion
        self.name = "hybrid(" + "+".join(c.name for c in self.components) + ")"

    def _fit(self, X: sp.csr_matrix, ds: Dataset) -> None:
        for c in self.components:
            if getattr(c.model, "n_items", 0) == 0:
                c.model.fit(X, ds)
        self.n_items = X.shape[1]

    def _score(self, seeds: sp.csr_matrix) -> np.ndarray:
        blended: np.ndarray | None = None
        for c in self.components:
            s = np.asarray(c.model._score(seeds), dtype=np.float32)
            s = zscore(s) if self.fusion == "zscore" else _rrf(s)
            blended = s * c.weight if blended is None else blended + s * c.weight
        assert blended is not None, "hybrid needs at least one non-zero component"
        return blended


def _rrf(scores: np.ndarray, k: float = 60.0) -> np.ndarray:
    """Reciprocal-rank fusion: magnitude-free, robust when scales are wild."""
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(scores.shape[1])[None, :]
    return (1.0 / (k + ranks + 1)).astype(np.float32)


def tune_weights(components: list[Component], split, ds: Dataset,
                 grid: dict[str, list[float]], metric: str = "recall@50",
                 primary_k: int = 50, max_val: int = 800) -> tuple[dict[str, float], float]:
    """Small grid search on the VALIDATION split. Test is never touched here."""
    from ..evaluation.harness import evaluate

    class _ValSplit:
        pass

    names = [c.name for c in components]
    best, best_score = {c.name: c.weight for c in components}, -1.0
    combos = _grid(grid, names)
    LOG.info("tuning %d weight combinations on %d validation playlists",
             len(combos), min(max_val, len(split.val)))
    stub = _ValSplit()
    stub.test = split.val[:max_val]          # type: ignore[attr-defined]
    stub.val = split.val[:max_val]           # type: ignore[attr-defined]
    stub.X_train = split.X_train             # type: ignore[attr-defined]
    stub.n_tracks = split.n_tracks           # type: ignore[attr-defined]
    stub.seeds_matrix = split.__class__.seeds_matrix.__get__(stub)  # type: ignore

    for combo in combos:
        for c in components:
            c.weight = combo[c.name]
        h = HybridRecommender(components)
        h.n_items = ds.n_tracks
        res = evaluate(h, stub, ds, ks=(10, primary_k), which="test")
        score = res.aggregate[metric]
        if score > best_score:
            best, best_score = dict(combo), score
    for c in components:
        c.weight = best[c.name]
    LOG.info("best weights %s → %s=%.4f", best, metric, best_score)
    return best, best_score


def _grid(grid: dict[str, list[float]], names: list[str]) -> list[dict[str, float]]:
    import itertools
    axes = [grid.get(n, [1.0]) for n in names]
    return [dict(zip(names, vals)) for vals in itertools.product(*axes)]
