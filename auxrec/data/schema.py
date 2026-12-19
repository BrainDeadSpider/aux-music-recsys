"""The one in-memory shape everything else agrees on.

``Dataset`` holds:
  * ``X``        CSR playlist x track binary interaction matrix
  * ``tracks``   DataFrame indexed by contiguous ``track_idx``
  * ``playlists``DataFrame indexed by contiguous ``playlist_idx``
  * ``audio``    optional DataFrame of per-track audio features

Everything downstream (splits, models, retrieval) speaks only in integer
indices; URIs and names are looked up at the very edges (CLI / demo).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..utils import ensure_dir, human_int, read_json, write_json

TRACK_COLS = ["track_idx", "track_uri", "track_name", "artist_name",
              "album_name", "n_playlists"]

AUDIO_FEATURES = ["danceability", "energy", "valence", "acousticness",
                  "instrumentalness", "speechiness", "tempo", "loudness"]


@dataclass
class Dataset:
    X: sp.csr_matrix                    # (n_playlists, n_tracks) binary
    tracks: pd.DataFrame
    playlists: pd.DataFrame
    audio: Optional[pd.DataFrame] = None
    meta: dict | None = None

    # ---- shape -----------------------------------------------------------
    @property
    def n_playlists(self) -> int:
        return self.X.shape[0]

    @property
    def n_tracks(self) -> int:
        return self.X.shape[1]

    @property
    def n_interactions(self) -> int:
        return int(self.X.nnz)

    def describe(self) -> str:
        lens = np.diff(self.X.indptr)
        pop = np.asarray(self.X.sum(axis=0)).ravel()
        return (
            f"playlists={human_int(self.n_playlists)}  "
            f"tracks={human_int(self.n_tracks)}  "
            f"interactions={human_int(self.n_interactions)}  "
            f"density={self.n_interactions / (self.n_playlists * self.n_tracks):.2e}\n"
            f"playlist length  mean={lens.mean():.1f}  median={np.median(lens):.0f}  "
            f"p95={np.percentile(lens, 95):.0f}  max={lens.max()}\n"
            f"track frequency  mean={pop.mean():.1f}  median={np.median(pop):.0f}  "
            f"p99={np.percentile(pop, 99):.0f}  max={pop.max()}\n"
            f"head concentration: top 1% of tracks hold "
            f"{100 * np.sort(pop)[::-1][:max(1, self.n_tracks // 100)].sum() / pop.sum():.1f}% "
            f"of all interactions"
        )

    # ---- lookups ---------------------------------------------------------
    def track_label(self, idx: int) -> str:
        r = self.tracks.iloc[int(idx)]
        return f"{r.track_name} — {r.artist_name}"

    def track_labels(self, idxs) -> list[str]:
        return [self.track_label(i) for i in idxs]

    def popularity(self) -> np.ndarray:
        """Interaction count per track over *this* matrix (not the global file)."""
        return np.asarray(self.X.sum(axis=0)).ravel()

    def subset_rows(self, rows: np.ndarray) -> "Dataset":
        """A view of the same catalogue with only some playlists.

        Track indices are deliberately NOT re-mapped: keeping one global track
        index space is what lets train/test matrices be compared safely.
        """
        return Dataset(
            X=self.X[rows].tocsr(),
            tracks=self.tracks,
            playlists=self.playlists.iloc[rows].reset_index(drop=True),
            audio=self.audio,
            meta=self.meta,
        )

    # ---- io --------------------------------------------------------------
    def save(self, out_dir: str | Path) -> Path:
        d = ensure_dir(out_dir)
        sp.save_npz(d / "interactions.npz", self.X.tocsr())
        self.tracks.to_parquet(d / "tracks.parquet", index=False)
        self.playlists.to_parquet(d / "playlists.parquet", index=False)
        if self.audio is not None:
            self.audio.to_parquet(d / "audio.parquet", index=False)
        write_json(d / "dataset_meta.json", self.meta or {})
        return d

    @classmethod
    def load(cls, in_dir: str | Path) -> "Dataset":
        d = Path(in_dir)
        audio_p = d / "audio.parquet"
        return cls(
            X=sp.load_npz(d / "interactions.npz").tocsr(),
            tracks=pd.read_parquet(d / "tracks.parquet"),
            playlists=pd.read_parquet(d / "playlists.parquet"),
            audio=pd.read_parquet(audio_p) if audio_p.exists() else None,
            meta=read_json(d / "dataset_meta.json") if (d / "dataset_meta.json").exists() else {},
        )


def build_csr(rows: list[int], cols: list[int], n_rows: int, n_cols: int) -> sp.csr_matrix:
    """Binary CSR from coordinate lists, de-duplicating repeated (p, t) pairs.

    MPD playlists can legitimately contain the same track twice; a duplicate is
    not extra evidence of preference, so we collapse to binary.
    """
    data = np.ones(len(rows), dtype=np.float32)
    m = sp.coo_matrix((data, (np.asarray(rows), np.asarray(cols))),
                      shape=(n_rows, n_cols), dtype=np.float32).tocsr()
    m.sum_duplicates()
    m.data[:] = 1.0
    return m
