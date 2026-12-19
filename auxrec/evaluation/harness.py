"""Run a recommender against the split and produce trustworthy numbers.

The harness is model-agnostic: anything with ``fit`` and ``recommend`` (see
``auxrec.models.base.Recommender``) can be dropped in.  It was written and
tested against a random ranker before any real model existed — if a harness is
built after the model, it tends to get built around the model.
"""
from __future__ import annotations

import time
from typing import Iterable, Sequence

import numpy as np

from ..data.schema import Dataset
from ..utils import LOG, timed
from .metrics import (MetricBundle, artist_diversity, bootstrap_ci,
                      catalogue_coverage, hit_rate_at_k, mrr, ndcg_at_k,
                      novelty, paired_bootstrap_lift, r_precision, recall_at_k)
from .split import Split


def evaluate(model, split: Split, ds: Dataset,
             ks: Sequence[int] = (10, 50, 100),
             which: str = "test",
             batch_size: int = 512) -> MetricBundle:
    """Evaluate ``model`` on the held-out playlists.

    Returns a :class:`MetricBundle` that keeps per-playlist arrays, so that
    confidence intervals and paired comparisons remain possible afterwards.
    """
    held = split.test if which == "test" else split.val
    seeds = split.seeds_matrix(which)
    max_k = int(max(ks))

    ranked_all: list[np.ndarray] = []
    t0 = time.perf_counter()
    with timed(f"scoring {len(held)} playlists with {model.name}"):
        for start in range(0, seeds.shape[0], batch_size):
            block = seeds[start:start + batch_size]
            ranked_all.extend(model.recommend(block, k=max_k))
    latency_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(held))

    per: dict[str, np.ndarray] = {}
    for k in ks:
        per[f"recall@{k}"] = np.array([recall_at_k(r, h.target, k)
                                       for r, h in zip(ranked_all, held)])
        per[f"ndcg@{k}"] = np.array([ndcg_at_k(r, h.target, k)
                                     for r, h in zip(ranked_all, held)])
        per[f"hit@{k}"] = np.array([hit_rate_at_k(r, h.target, k)
                                    for r, h in zip(ranked_all, held)])
    per["r_precision"] = np.array([r_precision(r, h.target)
                                   for r, h in zip(ranked_all, held)])
    per[f"mrr@{max_k}"] = np.array([mrr(r, h.target, max_k)
                                    for r, h in zip(ranked_all, held)])

    agg = {name: float(v.mean()) for name, v in per.items()}

    pop = np.asarray(split.X_train.sum(axis=0)).ravel()
    artist_codes = ds.tracks.artist_name.astype("category").cat.codes.to_numpy()
    primary_k = int(ks[1]) if len(ks) > 1 else int(ks[0])
    extras = {
        "coverage@%d" % primary_k: catalogue_coverage(ranked_all, ds.n_tracks, primary_k),
        "novelty@%d" % primary_k: novelty(ranked_all, pop, primary_k),
        "artist_diversity@%d" % primary_k: artist_diversity(ranked_all, artist_codes, primary_k),
    }

    bundle = MetricBundle(name=model.name, per_playlist=per, aggregate=agg,
                          extras=extras,
                          timing={"ms_per_playlist": latency_ms,
                                  "fit_seconds": float(getattr(model, "fit_seconds", 0.0))})
    LOG.info("%-22s recall@%d=%.4f  ndcg@%d=%.4f  r-prec=%.4f  cov=%.3f  %.2f ms/pl",
             model.name, primary_k, agg[f"recall@{primary_k}"], primary_k,
             agg[f"ndcg@{primary_k}"], agg["r_precision"],
             extras[f"coverage@{primary_k}"], latency_ms)
    return bundle


def compare(bundles: Iterable[MetricBundle], baseline_name: str,
            metric: str = "recall@50", seed: int = 0) -> dict[str, dict]:
    """Paired-bootstrap every model against the baseline on the same playlists."""
    bundles = list(bundles)
    base = next((b for b in bundles if b.name == baseline_name), None)
    if base is None:
        raise ValueError(f"baseline {baseline_name!r} not among "
                         f"{[b.name for b in bundles]}")
    out: dict[str, dict] = {}
    for b in bundles:
        ci_lo, ci_hi = bootstrap_ci(b.per_playlist[metric], seed=seed)
        row = {"mean": b.mean(metric), "ci_low": ci_lo, "ci_high": ci_hi}
        if b.name != baseline_name:
            row["vs_baseline"] = paired_bootstrap_lift(
                b.per_playlist[metric], base.per_playlist[metric], seed=seed)
        out[b.name] = row
    return out
