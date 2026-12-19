"""Loader for the real Spotify Million Playlist Dataset (MPD).

The official AIcrowd download closed; the Kaggle mirror ships the same
``mpd.slice.START-END.json`` files, 1000 playlists each.  This module streams
them so that memory stays flat in the number of *slices*, not playlists.

Expected raw layout::

    data/raw/
        mpd.slice.0-999.json
        mpd.slice.1000-1999.json
        ...

Each file:  {"info": {...}, "playlists": [{"pid", "name", "num_tracks",
"tracks": [{"pos", "track_uri", "track_name", "artist_name", "album_name",
"duration_ms"}, ...]}, ...]}
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from ..config import Config
from ..utils import LOG, human_int, timed
from .schema import Dataset, build_csr

SLICE_RE = re.compile(r"mpd\.slice\.(\d+)-(\d+)\.json$")


def find_slices(raw_dir: str | Path) -> list[Path]:
    d = Path(raw_dir)
    if not d.exists():
        return []
    slices = sorted(
        (p for p in d.glob("mpd.slice.*.json") if SLICE_RE.search(p.name)),
        key=lambda p: int(SLICE_RE.search(p.name).group(1)),
    )
    return slices


def iter_playlists(raw_dir: str | Path, limit: int | None = None) -> Iterator[dict]:
    """Yield playlist dicts from slice files in deterministic (pid) order."""
    n = 0
    for path in find_slices(raw_dir):
        with open(path, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        for pl in blob.get("playlists", []):
            yield pl
            n += 1
            if limit is not None and n >= limit:
                return


def load_mpd(cfg: Config) -> Dataset:
    """Two-pass build: count track frequencies, then emit the filtered matrix.

    Two passes rather than one because the ``min_track_count`` filter has to be
    applied against *global* counts; filtering per-slice would silently drop
    tracks that are rare early and common later.
    """
    raw = cfg.raw
    slices = find_slices(raw)
    if not slices:
        raise FileNotFoundError(
            f"No MPD slices found in {raw}.\n"
            "Download the Kaggle mirror (himanshuwagh/spotify-million), unzip, and\n"
            f"put the mpd.slice.*.json files in {raw}/ .  See docs/RUNBOOK.md."
        )
    LOG.info("found %d MPD slice files in %s", len(slices), raw)

    limit = cfg.data.n_playlists

    # ---- pass 1: global track counts ------------------------------------
    counts: Counter[str] = Counter()
    names: dict[str, tuple[str, str, str]] = {}
    kept_pids = 0
    with timed("MPD pass 1/2 (counting tracks)"):
        for pl in iter_playlists(raw, limit=limit):
            tracks = pl.get("tracks", [])
            if not (cfg.data.min_playlist_len <= len(tracks) <= cfg.data.max_playlist_len):
                continue
            kept_pids += 1
            seen = set()
            for t in tracks:
                uri = t["track_uri"]
                if uri in seen:
                    continue
                seen.add(uri)
                counts[uri] += 1
                if uri not in names:
                    names[uri] = (t.get("track_name", ""), t.get("artist_name", ""),
                                  t.get("album_name", ""))

    keep = {uri for uri, c in counts.items() if c >= cfg.data.min_track_count}
    LOG.info("pass 1: %s playlists kept, %s distinct tracks, %s survive min_track_count=%d",
             human_int(kept_pids), human_int(len(counts)), human_int(len(keep)),
             cfg.data.min_track_count)

    uri_to_idx = {uri: i for i, uri in enumerate(sorted(keep))}

    # ---- pass 2: matrix --------------------------------------------------
    rows: list[int] = []
    cols: list[int] = []
    pl_rows: list[dict] = []
    with timed("MPD pass 2/2 (building matrix)"):
        for pl in iter_playlists(raw, limit=limit):
            tracks = pl.get("tracks", [])
            if not (cfg.data.min_playlist_len <= len(tracks) <= cfg.data.max_playlist_len):
                continue
            # preserve position order; dedupe while keeping first occurrence
            idxs: list[int] = []
            seen = set()
            for t in sorted(tracks, key=lambda x: x.get("pos", 0)):
                j = uri_to_idx.get(t["track_uri"])
                if j is None or j in seen:
                    continue
                seen.add(j)
                idxs.append(j)
            if len(idxs) < cfg.data.min_playlist_len:
                continue
            r = len(pl_rows)
            rows.extend([r] * len(idxs))
            cols.extend(idxs)
            pl_rows.append({
                "playlist_idx": r,
                "pid": pl.get("pid", r),
                "name": (pl.get("name") or "").strip(),
                "n_tracks": len(idxs),
                # position-ordered track list: the split needs the ORDER, and
                # CSR sorts column indices, so it cannot be recovered from X.
                "track_order": np.asarray(idxs, dtype=np.int32),
            })

    n_pl, n_tr = len(pl_rows), len(uri_to_idx)
    X = build_csr(rows, cols, n_pl, n_tr)

    tracks_df = pd.DataFrame({
        "track_idx": np.arange(n_tr, dtype=np.int32),
        "track_uri": list(sorted(keep)),
    })
    tracks_df["track_name"] = [names[u][0] for u in tracks_df.track_uri]
    tracks_df["artist_name"] = [names[u][1] for u in tracks_df.track_uri]
    tracks_df["album_name"] = [names[u][2] for u in tracks_df.track_uri]
    tracks_df["n_playlists"] = np.asarray(X.sum(axis=0)).ravel().astype(np.int32)

    playlists_df = pd.DataFrame(pl_rows)

    ds = Dataset(
        X=X, tracks=tracks_df, playlists=playlists_df, audio=None,
        meta={"source": "mpd", "n_slice_files": len(slices),
              "playlist_cap": limit, "min_track_count": cfg.data.min_track_count},
    )
    LOG.info("MPD dataset ready\n%s", ds.describe())
    return ds
