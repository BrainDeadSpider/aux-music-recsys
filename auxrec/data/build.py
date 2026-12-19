"""Build the processed dataset from whichever source the config names."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..utils import LOG, ensure_dir, set_seed, timed
from .schema import AUDIO_FEATURES, Dataset


def build_dataset(cfg: Config, force: bool = False) -> Dataset:
    out = cfg.processed
    if out.exists() and (out / "interactions.npz").exists() and not force:
        LOG.info("loading cached dataset from %s (use --force to rebuild)", out)
        return Dataset.load(out)

    set_seed(cfg.seed)
    if cfg.data.source == "mpd":
        from .mpd import load_mpd
        ds = load_mpd(cfg)
    elif cfg.data.source == "synthetic":
        from .synthetic import make_synthetic
        ds = make_synthetic(cfg)
    else:
        raise ValueError(f"unknown data.source={cfg.data.source!r}; use 'mpd' or 'synthetic'")

    if cfg.data.audio_features_csv:
        ds = attach_audio_features(ds, cfg.data.audio_features_csv)

    with timed(f"writing processed dataset → {out}"):
        ensure_dir(out)
        ds.save(out)
    return ds


def attach_audio_features(ds: Dataset, csv_path: str | Path) -> Dataset:
    """Join a Kaggle 'Spotify tracks + audio features' snapshot onto the catalogue.

    Snapshots differ in schema.  We match on ``track_uri`` when the file has one
    (exact, preferred), otherwise fall back to a normalised (track, artist) key
    and *report the match rate* rather than silently half-joining — an unstated
    30% join rate is exactly the kind of thing that detonates in an interview.
    """
    p = Path(csv_path)
    if not p.exists():
        LOG.warning("audio features file %s not found — skipping enrichment", p)
        return ds

    raw = pd.read_csv(p)
    cols = {c.lower().strip(): c for c in raw.columns}
    have = [f for f in AUDIO_FEATURES if f in cols]
    if not have:
        LOG.warning("no recognisable audio-feature columns in %s — skipping", p)
        return ds

    left = ds.tracks.copy()
    if "track_uri" in cols or "uri" in cols or "id" in cols:
        key = cols.get("track_uri") or cols.get("uri") or cols.get("id")
        raw["_join"] = raw[key].astype(str).str.replace("spotify:track:", "", regex=False)
        left["_join"] = left.track_uri.astype(str).str.replace("spotify:track:", "", regex=False)
    else:
        tn = cols.get("track_name") or cols.get("name") or cols.get("song")
        an = cols.get("artist_name") or cols.get("artists") or cols.get("artist")
        if not (tn and an):
            LOG.warning("cannot find join keys in %s — skipping", p)
            return ds
        norm = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
        raw["_join"] = norm(raw[tn]) + "|" + norm(raw[an])
        left["_join"] = norm(left.track_name) + "|" + norm(left.artist_name)

    sub = raw.drop_duplicates("_join")[["_join"] + [cols[f] for f in have]]
    sub.columns = ["_join"] + have
    merged = left[["track_idx", "_join"]].merge(sub, on="_join", how="left")
    rate = merged[have[0]].notna().mean()
    LOG.info("audio-feature join matched %.1f%% of %d tracks (%d features: %s)",
             100 * rate, len(left), len(have), ", ".join(have))
    if rate < 0.20:
        LOG.warning("join rate under 20%% — treating audio features as unavailable. "
                    "State this honestly rather than shipping a 20%%-covered feature.")
        return ds

    audio = merged[["track_idx"] + have].copy()
    for f in AUDIO_FEATURES:
        if f not in audio.columns:
            audio[f] = np.nan
    audio["_coverage"] = float(rate)
    ds.audio = audio
    ds.meta = {**(ds.meta or {}), "audio_join_rate": float(rate),
               "audio_features": have}
    return ds
