"""The split. Built first, before any model exists.

Protocol: **leave-last-N, strong generalisation.**

For every held-out playlist we keep the first ``(1 - holdout_frac)`` of its
tracks *in position order* as the seed, and hide the tail as ground truth.  The
held-out playlists are removed from the training matrix **entirely** — models
never see a single interaction from them and must cold-fold them in at
inference time.

Why this and not the easier alternatives
----------------------------------------
* *Random masking inside a playlist* leaks: a model can learn the playlist's
  own latent vector from the tracks it is being asked to predict.
* *Weak generalisation* (test playlists left in the training matrix, only the
  tail masked) is the common shortcut. It measures something real but it is a
  strictly easier task and it inflates ALS in particular, because the playlist
  factor was fitted with partial knowledge of the answer.  Reporting weak
  numbers as if they were strong is one of the quiet ways recsys results get
  overstated, so this repo does the harder one and says so.
* *Position order, not random order* matches how the MPD challenge frames
  continuation: you are given the start of a playlist and must continue it.

We also compute the **reachable ceiling**: the share of ground-truth tracks that
appear at least once in the training matrix.  Anything below that is
unrecoverable by any collaborative model, so Recall@K must always be read
against it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from ..config import Config
from ..data.schema import Dataset, build_csr
from ..utils import LOG, ensure_dir, write_json


@dataclass
class HeldOutPlaylist:
    row: int                # index into the ORIGINAL dataset
    seed: np.ndarray        # track indices given to the model
    target: np.ndarray      # track indices to predict (disjoint from seed)


@dataclass
class Split:
    X_train: sp.csr_matrix          # (n_train_playlists, n_tracks_global)
    train_rows: np.ndarray
    test: list[HeldOutPlaylist]
    val: list[HeldOutPlaylist]
    n_tracks: int
    stats: dict

    # ---- convenience -----------------------------------------------------
    def seeds_matrix(self, which: str = "test") -> sp.csr_matrix:
        """Seed interactions of held-out playlists as a CSR block (for fold-in)."""
        items = self.test if which == "test" else self.val
        rows, cols = [], []
        for i, ho in enumerate(items):
            rows.extend([i] * ho.seed.size)
            cols.extend(ho.seed.tolist())
        return build_csr(rows, cols, len(items), self.n_tracks)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        ensure_dir(p.parent)
        np.savez_compressed(
            p,
            train_rows=self.train_rows,
            test_rows=np.array([h.row for h in self.test], dtype=np.int64),
            test_seed=np.array([h.seed for h in self.test], dtype=object),
            test_target=np.array([h.target for h in self.test], dtype=object),
            val_rows=np.array([h.row for h in self.val], dtype=np.int64),
            val_seed=np.array([h.seed for h in self.val], dtype=object),
            val_target=np.array([h.target for h in self.val], dtype=object),
            n_tracks=self.n_tracks,
            allow_pickle=True,
        )
        write_json(p.with_suffix(".stats.json"), self.stats)
        return p


def _order_of(ds: Dataset, row: int) -> np.ndarray:
    """Position-ordered track indices for a playlist.

    CSR sorts column indices, so the original sequence has to come from the
    playlists table; this is why ``track_order`` is carried through the loaders.
    """
    order = ds.playlists.iloc[row].get("track_order")
    if order is None:
        return ds.X.indices[ds.X.indptr[row]:ds.X.indptr[row + 1]]
    return np.asarray(order, dtype=np.int64)


def make_split(ds: Dataset, cfg: Config) -> Split:
    rng = np.random.default_rng(cfg.split.seed)
    lens = np.asarray(ds.playlists.n_tracks.values)
    eligible = np.flatnonzero(lens >= cfg.split.min_len_for_test)

    n_test = min(cfg.split.n_test_playlists, max(1, eligible.size // 3))
    n_val = min(cfg.split.n_val_playlists, max(1, (eligible.size - n_test) // 3))
    picked = rng.choice(eligible, size=n_test + n_val, replace=False)
    test_rows, val_rows = picked[:n_test], picked[n_test:]

    held = set(picked.tolist())
    train_rows = np.array([r for r in range(ds.n_playlists) if r not in held],
                          dtype=np.int64)

    def carve(rows: np.ndarray) -> list[HeldOutPlaylist]:
        out: list[HeldOutPlaylist] = []
        for r in rows:
            order = _order_of(ds, int(r))
            n = order.size
            n_hold = int(round(n * cfg.split.holdout_frac))
            n_hold = min(n_hold, cfg.split.max_holdout)
            n_hold = min(n_hold, n - cfg.split.min_seed)
            if n_hold < 1:
                continue
            seed, target = order[:n - n_hold], order[n - n_hold:]
            # position order can still repeat a track across the boundary if a
            # loader ever stops de-duplicating; enforce disjointness here too.
            target = target[~np.isin(target, seed)]
            if target.size == 0 or seed.size < cfg.split.min_seed:
                continue
            out.append(HeldOutPlaylist(row=int(r), seed=seed, target=target))
        return out

    test, val = carve(test_rows), carve(val_rows)
    X_train = ds.X[train_rows].tocsr()

    # ---- the assertions that make the number trustworthy -----------------
    assert X_train.shape[1] == ds.n_tracks, "track index space must stay global"
    held_arr = np.array(sorted(held))
    assert not np.isin(train_rows, held_arr).any(), "held-out playlist leaked into train"
    for ho in test[:200]:
        assert not np.intersect1d(ho.seed, ho.target).size, "seed/target overlap"

    train_track_counts = np.asarray(X_train.sum(axis=0)).ravel()
    reach = np.array([
        float(np.mean(train_track_counts[ho.target] > 0)) for ho in test
    ])
    seen_ratio = float(np.mean([
        np.mean(train_track_counts[ho.seed] > 0) for ho in test
    ]))

    stats = {
        "protocol": "leave-last-N, strong generalisation (test playlists absent from train)",
        "n_train_playlists": int(train_rows.size),
        "n_test_playlists": len(test),
        "n_val_playlists": len(val),
        "n_tracks": int(ds.n_tracks),
        "train_interactions": int(X_train.nnz),
        "mean_seed_len": float(np.mean([h.seed.size for h in test])) if test else 0.0,
        "mean_target_len": float(np.mean([h.target.size for h in test])) if test else 0.0,
        "reachable_ceiling": float(reach.mean()) if test else 0.0,
        "reachable_ceiling_note": (
            "share of ground-truth tracks that occur at least once in the training "
            "matrix; no collaborative model can exceed this, so Recall@K is reported "
            "against it, not against 1.0"
        ),
        "seed_tracks_seen_in_train": seen_ratio,
        "holdout_frac": cfg.split.holdout_frac,
        "max_holdout": cfg.split.max_holdout,
        "seed": cfg.split.seed,
    }
    LOG.info("split: %d train / %d test / %d val playlists · reachable ceiling %.1f%%",
             train_rows.size, len(test), len(val), 100 * stats["reachable_ceiling"])
    return Split(X_train=X_train, train_rows=train_rows, test=test, val=val,
                 n_tracks=int(ds.n_tracks), stats=stats)
