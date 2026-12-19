"""Build one text document per track for lexical retrieval.

A track's document is::

    track name + artist + album + (titles of TRAINING playlists containing it)

The playlist titles are the interesting part: "sad indie rainy day", "gym hype",
"2000s throwback" are free, human-written genre/mood labels, and they are what
makes a query like *"rainy-evening indie"* matchable at all without any genre
taxonomy.

Two constraints, both deliberate:

1. **Training playlists only.**  A held-out playlist's title describes the very
   tracks we are asking the model to predict.  Folding it into the index is a
   textbook leak — subtle, because nothing about it looks like using the target.
2. **Playlist titles are user-authored text.**  They flow from the corpus into
   the retrieval index and, later, into an LLM prompt.  That makes them an
   untrusted input surface; see ``auxrec/llm/guardrails.py``.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..data.schema import Dataset

_TOKEN_RE = re.compile(r"[a-z0-9']+")

_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "feat", "ft", "featuring", "remix", "version", "edit", "mix", "radio",
    "my", "me", "you", "it", "is", "this", "that", "songs", "song",
    "playlist", "music", "vol", "pt", "part",
}


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    toks = _TOKEN_RE.findall((text or "").lower())
    return toks if keep_stop else [t for t in toks if t not in _STOP and len(t) > 1]


def build_track_documents(ds: Dataset, train_rows: np.ndarray,
                          max_titles_per_track: int = 25) -> list[str]:
    """One document string per track index."""
    parts: list[list[str]] = [[] for _ in range(ds.n_tracks)]
    for i, (tn, an, al) in enumerate(zip(ds.tracks.track_name,
                                         ds.tracks.artist_name,
                                         ds.tracks.album_name)):
        # artist repeated: a deliberate 2x field boost, the poor man's BM25F
        parts[i].extend([str(tn), str(an), str(an), str(al)])

    titles = ds.playlists["name"].astype(str).to_numpy()
    counts = defaultdict(int)
    Xtr = ds.X[train_rows].tocsr()
    for r_local, r_global in enumerate(train_rows):
        title = titles[r_global]
        if not title:
            continue
        cols = Xtr.indices[Xtr.indptr[r_local]:Xtr.indptr[r_local + 1]]
        for c in cols:
            if counts[c] < max_titles_per_track:
                parts[c].append(title)
                counts[c] += 1
    return [" ".join(p) for p in parts]


def build_query_text_index(ds: Dataset) -> pd.DataFrame:
    """Lookup used by the intent layer to resolve artist / track name mentions."""
    df = ds.tracks[["track_idx", "track_name", "artist_name"]].copy()
    df["artist_key"] = df.artist_name.astype(str).str.lower().str.strip()
    df["track_key"] = df.track_name.astype(str).str.lower().str.strip()
    return df
