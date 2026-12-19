"""Ranking metrics — with the conventions written down, because they differ.

Every one of these has at least two definitions in the wild.  An interviewer who
knows recsys will ask which one you used; the answer must be instant.

Conventions used here
---------------------
* **Recall@K** = ``hits@K / |ground truth|``.  Denominator is the full held-out
  set, *not* ``min(K, |GT|)``.  With |GT| ≤ 20 and K = 50 the two coincide, but
  they diverge at small K and the looser version flatters the model.
* **NDCG@K** — binary relevance, ``DCG = Σ rel_i / log2(i+1)`` over the top K,
  ideal DCG over ``min(K, |GT|)`` perfectly-ranked hits.
* **R-precision** = hits within the top ``R`` where ``R = |GT|``.  This is the
  MPD challenge's headline metric; included so results are comparable to the
  published leaderboard framing.
* **Hit rate@K** — did we get *anything* right.  Blunt, but it is the metric a
  product person actually feels.
* **Coverage** — share of the catalogue that appears in anyone's top-K.  A model
  that recommends the same 300 songs to everybody can have decent recall and be
  useless; this is the number that exposes it.
* **Novelty** — mean ``-log2(popularity share)`` of recommended items.  Higher =
  deeper into the tail.
* **Artist diversity** — distinct artists / K within a single list.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_LOG2 = np.log(2.0)


def _discounts(k: int) -> np.ndarray:
    return 1.0 / (np.log(np.arange(2, k + 2)) / _LOG2)


def recall_at_k(ranked: np.ndarray, target: np.ndarray, k: int) -> float:
    if target.size == 0:
        return 0.0
    hits = np.isin(ranked[:k], target).sum()
    return float(hits) / float(target.size)


def hit_rate_at_k(ranked: np.ndarray, target: np.ndarray, k: int) -> float:
    return float(np.isin(ranked[:k], target).any())


def ndcg_at_k(ranked: np.ndarray, target: np.ndarray, k: int) -> float:
    if target.size == 0:
        return 0.0
    rel = np.isin(ranked[:k], target).astype(np.float64)
    disc = _discounts(k)[:rel.size]
    dcg = float((rel * disc).sum())
    ideal_n = min(k, int(target.size))
    idcg = float(_discounts(k)[:ideal_n].sum())
    return dcg / idcg if idcg > 0 else 0.0


def r_precision(ranked: np.ndarray, target: np.ndarray) -> float:
    r = int(target.size)
    if r == 0:
        return 0.0
    return float(np.isin(ranked[:r], target).sum()) / r


def mrr(ranked: np.ndarray, target: np.ndarray, k: int) -> float:
    hit = np.flatnonzero(np.isin(ranked[:k], target))
    return float(1.0 / (hit[0] + 1)) if hit.size else 0.0


# --------------------------------------------------------------------------- #
# beyond-accuracy
# --------------------------------------------------------------------------- #
def catalogue_coverage(all_ranked: list[np.ndarray], n_items: int, k: int) -> float:
    seen: set[int] = set()
    for r in all_ranked:
        seen.update(r[:k].tolist())
    return len(seen) / float(n_items)


def novelty(all_ranked: list[np.ndarray], popularity: np.ndarray, k: int) -> float:
    """Mean self-information of recommended items: -log2(p(item))."""
    total = float(popularity.sum()) or 1.0
    p = np.clip(popularity / total, 1e-12, None)
    info = -np.log2(p)
    vals = [float(info[r[:k]].mean()) for r in all_ranked if r.size]
    return float(np.mean(vals)) if vals else 0.0


def artist_diversity(all_ranked: list[np.ndarray], track_artist: np.ndarray, k: int) -> float:
    vals = []
    for r in all_ranked:
        top = r[:k]
        if top.size:
            vals.append(len(np.unique(track_artist[top])) / float(top.size))
    return float(np.mean(vals)) if vals else 0.0


# --------------------------------------------------------------------------- #
# uncertainty
# --------------------------------------------------------------------------- #
def bootstrap_ci(per_playlist: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI over playlists for a per-playlist metric."""
    x = np.asarray(per_playlist, dtype=np.float64)
    if x.size < 2:
        return (float(x.mean()) if x.size else 0.0,) * 2  # type: ignore[return-value]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_lift(model: np.ndarray, baseline: np.ndarray,
                          n_boot: int = 2000, alpha: float = 0.05,
                          seed: int = 0) -> dict:
    """Paired bootstrap on the *same* playlists — the honest way to say 'better'.

    Returns absolute difference, relative lift, a CI on the difference, and the
    share of resamples where the model loses.  If that CI straddles zero, the
    model did not beat the baseline, whatever the point estimate says.
    """
    m = np.asarray(model, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    assert m.shape == b.shape, "paired bootstrap needs the same playlists in the same order"
    d = m - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boot = d[idx].mean(axis=1)
    lo, hi = float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))
    base_mean = float(b.mean())
    return {
        "abs_diff": float(d.mean()),
        "rel_lift": float(d.mean() / base_mean) if base_mean > 0 else float("nan"),
        "ci_low": lo,
        "ci_high": hi,
        "p_worse": float((boot <= 0).mean()),
        "significant": bool(lo > 0),
    }


@dataclass
class MetricBundle:
    """Per-playlist arrays kept around so CIs and paired tests stay possible."""
    name: str
    per_playlist: dict[str, np.ndarray] = field(default_factory=dict)
    aggregate: dict[str, float] = field(default_factory=dict)
    extras: dict[str, float] = field(default_factory=dict)
    timing: dict[str, float] = field(default_factory=dict)

    def mean(self, key: str) -> float:
        return float(np.mean(self.per_playlist[key])) if key in self.per_playlist else float("nan")
